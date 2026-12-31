"""The web app. All of the audio work is in ducking_core."""

import io
import threading
from dataclasses import asdict, replace
from pathlib import Path

import streamlit as st

from ducking_core.contracts import PODCAST_READY
from ducking_core.media import load_audio, output_names, save_mp3, save_wav
from ducking_core.pipeline import PRESETS, clean_pair, report_table, summarize

FORMATS = ["wav", "mp3", "flac", "m4a", "ogg", "aac"]
MAX_MINUTES = 60
FIRST_PRESET = next(iter(PRESETS))

st.set_page_config(
    page_title="Podcast Mic Ducking",
    page_icon=str(Path(__file__).with_name("icon.png")),
)


@st.cache_resource
def processing_lock():
    """Let one recording run at a time, so two long ones do not fill the memory."""
    return threading.Lock()


def as_bytes(save, *args):
    """Return what a save function would have written to a file."""
    buffer = io.BytesIO()
    save(buffer, *args)
    return buffer.getvalue()


def use_preset():
    """Copy the chosen preset into the advanced settings."""
    preset = PRESETS.get(st.session_state.preset)
    if preset is None:  # Custom keeps whatever is there.
        return
    for name, value in asdict(preset).items():
        # The number boxes need whole numbers and decimals kept apart.
        st.session_state[name] = value if isinstance(value, bool) else float(value)
    st.session_state.gain_db = 0.0


def number(column, label, name, low, high, step, help_text):
    """Draw one numeric setting."""
    column.number_input(
        label, float(low), float(high), step=float(step), key=name, help=help_text
    )


def process(file_a, file_b, settings, gain_db):
    """Clean the two uploads and keep the results for the download buttons."""
    bar = st.progress(0, text="Waiting for another recording to finish...")
    with processing_lock():
        bar.progress(3, text="Reading the recordings...")
        rate, audio_a, format_a = load_audio(file_a, file_a.name)
        rate_b, audio_b, format_b = load_audio(file_b, file_b.name)
        if rate != rate_b:
            raise ValueError(
                f"The files use different sample rates ({rate} and {rate_b} Hz). "
                "Export both tracks with the same sample rate."
            )
        if max(len(audio_a), len(audio_b)) > MAX_MINUTES * 60 * rate:
            raise ValueError(f"Each file must be {MAX_MINUTES} minutes or shorter.")

        cleaned = clean_pair(
            audio_a,
            audio_b,
            rate,
            settings,
            (gain_db, gain_db),
            lambda percent, text: bar.progress(percent, text=text),
        )
        del audio_a, audio_b  # An hour of audio takes a lot of memory.
        summary, table = summarize(cleaned), report_table(cleaned)
        good = cleaned.problem is None and cleaned.ducking is not None
        master, stems, cleaned = cleaned.master, cleaned.stems, None

        bar.progress(90, text="Preparing the downloads...")
        name_a, name_b, master_name = output_names(file_a.name, file_b.name)
        downloads = {}
        if master is not None:
            downloads[master_name + ".mp3"] = as_bytes(save_mp3, rate, master)
            downloads[master_name + ".wav"] = as_bytes(save_wav, rate, master, "PCM_24")
        downloads[name_a] = as_bytes(save_wav, rate, stems[0], format_a)
        downloads[name_b] = as_bytes(save_wav, rate, stems[1], format_b)
    bar.empty()
    return {
        "summary": summary,
        "good": good,
        "table": table,
        "downloads": downloads,
    }


st.title("Podcast Mic Ducking")
st.markdown(
    "Two people, two microphones, one room: each microphone also picks up the "
    "other person, which sounds like an echo. This app turns each microphone "
    "down while the other person speaks."
)

left, right = st.columns(2)
file_a = left.file_uploader("Speaker A", FORMATS)
file_b = right.file_uploader("Speaker B", FORMATS)

if "preset" not in st.session_state:
    st.session_state.preset = FIRST_PRESET
    use_preset()
st.selectbox(
    "What do you want?",
    [*PRESETS, "Custom"],
    key="preset",
    on_change=use_preset,
    help="Natural cleanup gives you the two cleaned tracks. Podcast-ready also "
    "balances the voices and makes one finished file. Custom gives you the two "
    "tracks with the advanced settings you choose.",
)

with st.expander("Advanced settings"):
    st.markdown("**Ducking**")
    columns = st.columns(4)
    number(columns[0], "Duck level (dB)", "duck_db", -40, -1, 1,
           "How far the idle microphone is turned down")  # fmt: skip
    number(columns[1], "Fade (ms)", "fade_ms", 10, 1000, 10,
           "How gradually a microphone is turned down and back up")  # fmt: skip
    number(columns[2], "Dominance (dB)", "dominance_db", 0, 20, 0.5,
           "How much louder one microphone must be to count as the speaker's")  # fmt: skip
    number(columns[3], "Speech threshold", "vad_threshold", 0.1, 0.9, 0.05,
           "How sure the app must be that it hears speech")  # fmt: skip

    st.markdown("**Finishing**")
    columns = st.columns(4)
    columns[0].checkbox("Set loudness", key="normalize")
    number(columns[0], "Target (LUFS)", "target_lufs", -30, -10, 1,
           "Podcast platforms ask for -16. Lower numbers are quieter.")  # fmt: skip
    columns[1].checkbox("Limit peaks", key="limit")
    number(columns[1], "Ceiling (dB)", "true_peak_ceiling_db", -12, 0, 0.5,
           "The highest level any peak may reach")  # fmt: skip
    columns[2].checkbox("Compress", key="compress")
    number(columns[2], "Threshold (dB)", "compressor_threshold_db", -60, 0, 1,
           "Sounds above this level are turned down")  # fmt: skip
    number(columns[2], "Ratio", "compressor_ratio", 1, 20, 0.5,
           "How strongly they are turned down")  # fmt: skip
    number(columns[3], "Attack (ms)", "compressor_attack_ms", 1, 200, 1,
           "How quickly the compressor reacts")  # fmt: skip
    number(columns[3], "Release (ms)", "compressor_release_ms", 10, 2000, 10,
           "How quickly the compressor lets go")  # fmt: skip
    number(columns[3], "Extra gain (dB)", "gain_db", -20, 20, 1,
           "Makes both tracks louder or quieter before the other steps")  # fmt: skip

if not (file_a and file_b):
    st.info("Add both recordings to start. They must start and end together.")
elif st.button("Process", type="primary", width="stretch"):
    st.session_state.pop("results", None)
    settings = replace(
        PODCAST_READY,
        **{
            name: st.session_state[name]
            for name in asdict(PODCAST_READY)
            if name != "make_master"
        },
        make_master=st.session_state.preset == "Podcast-ready",
    )
    try:
        st.session_state.results = process(
            file_a, file_b, settings, st.session_state.gain_db
        )
    except (ValueError, RuntimeError) as error:
        # These messages are written for the user. Anything else is a bug, and
        # Streamlit shows it as one.
        st.error(str(error))

if results := st.session_state.get("results"):
    (st.success if results["good"] else st.warning)(results["summary"])
    st.table(results["table"])
    for name, data in results["downloads"].items():
        st.download_button(
            f"Download {name}",
            data,
            file_name=name,
            type="primary" if "_mastered" in name else "secondary",
            on_click="ignore",
            width="stretch",
        )
    st.caption("Listen before you publish: the checks cannot hear a bad edit.")

st.divider()
st.caption(
    "Built by [Mikey Jarrell](https://mikeyjarrell.com). The code is "
    "[on GitHub](https://github.com/MikeyJarrell/ducking). Speech detection by "
    "[Silero VAD](https://github.com/snakers4/silero-vad)."
)
