"""The signal processing: who is speaking, ducking, levels, and the checks.

Every function here takes and returns NumPy arrays of samples between -1 and 1.
Nothing in this file reads a file, writes a file, or knows about an interface.
`pipeline.py` calls these functions in order.

Words used throughout:

- dB (decibels): a ratio of levels. -6 dB is about half the amplitude.
- LUFS: loudness as a listener hears it, averaged over time. Higher is louder.
- Envelope: one gain value per sample. 1.0 leaves a sample alone.
- Speaker A and speaker B: the two microphones.
"""

import math

import numpy as np
from scipy.ndimage import median_filter, minimum_filter1d, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfilt

from .speech import SPEECH_SAMPLE_RATE

# Each cleaned track is one channel at -19 LUFS. Played from both speakers of a
# stereo pair, one channel is 3 LU louder, so this is the usual -16 LUFS.
STEM_TARGET_LUFS = -19.0
STEM_PEAK_CEILING_DB = -3.0
STEM_LOUDNESS_TOLERANCE_LU = 2.0
STEM_LIMITING_MAX_PERCENT = 3.0
MASTER_LOUDNESS_TOLERANCE_LU = 1.0
MASTER_LIMITING_MAX_PERCENT = 1.0
MASTER_SPEAKER_BALANCE_MAX_DB = 3.0

# How much louder one channel measures once it is copied to both channels.
TWO_CHANNEL_LU = 10 * math.log10(2)


# ============================================================
# SMALL HELPERS
# ============================================================


def to_mono(audio):
    """Average the channels of a stereo recording; leave mono alone."""
    if audio.ndim == 2:
        return np.mean(audio, axis=1, dtype=np.float64).astype(np.float32)
    return audio


def to_one_channel(audio):
    """Turn a stereo file of one microphone into one channel.

    Some recorders put the voice on one side only. Averaging would then halve
    the voice, so a side that is over 20 dB quieter than the other is dropped.
    """
    if audio.ndim == 1:
        return audio
    levels = np.array([rms_db(channel) for channel in audio.T])
    return to_mono(audio[:, levels >= np.max(levels) - 20])


def resample(audio, from_rate, to_rate):
    """Change the sample rate."""
    if from_rate == to_rate:
        return audio
    divisor = math.gcd(from_rate, to_rate)
    return resample_poly(
        audio, to_rate // divisor, from_rate // divisor, axis=0
    ).astype(np.float32)


def apply_gain_db(audio, gain_db):
    """Make the whole recording louder or quieter by one fixed amount."""
    return audio if gain_db == 0 else audio * np.float32(10 ** (gain_db / 20.0))


def apply_envelope(audio, envelope):
    """Multiply each sample by its gain, the same for every channel."""
    return audio * (envelope[:, np.newaxis] if audio.ndim == 2 else envelope)


def peak_db(audio):
    """Return the highest sample, in dB below full scale."""
    return float(20 * np.log10(max(np.max(audio), -np.min(audio)) + 1e-12))


def rms_db(audio, mask=None):
    """Return the average level of the masked samples (negative infinity if none)."""
    mono = to_mono(audio)
    if mask is not None:
        mono = mono[mask]
    if len(mono) == 0:
        return float("-inf")
    return float(10 * np.log10(np.mean(np.square(mono, dtype=np.float64)) + 1e-24))


def _in_pieces(audio, sr, overlap, process):
    """Run a function over 30-second pieces of a recording, to save memory.

    Each piece is processed with some audio on either side, so the joins are
    the same as if the whole recording had been processed at once. `process`
    receives a piece and the part of it to keep, and returns the whole piece.
    """
    result = np.empty(audio.shape, dtype=np.float32)
    size = 30 * sr
    for start in range(0, len(audio), size):
        end = min(start + size, len(audio))
        first, last = max(0, start - overlap), min(len(audio), end + overlap)
        kept = slice(start - first, end - first)
        result[start:end] = process(audio[first:last], kept)[kept]
    return result


# ============================================================
# WHO IS SPEAKING, AND THE DUCKING ENVELOPES
# ============================================================


def _speech_frames(regions, frame_count, frame_samples, sr):
    """Mark the 20 ms frames that overlap a stretch of speech."""
    mask = np.zeros(frame_count, dtype=bool)
    scale = sr / SPEECH_SAMPLE_RATE / frame_samples
    for start, end in regions:
        mask[int(start * scale) : math.ceil(end * scale)] = True
    return mask


def _frame_levels(mono, frame_count, frame_samples):
    """Measure the level of each 20 ms frame, averaged with its neighbors."""
    power = np.zeros(frame_count)
    whole = len(mono) // frame_samples
    framed = mono[: whole * frame_samples].reshape(whole, frame_samples)
    power[:whole] = np.einsum("ij,ij->i", framed, framed, dtype=np.float64)
    power[whole:] = np.sum(np.square(mono[whole * frame_samples :], dtype=np.float64))
    power = uniform_filter1d(power / frame_samples, size=3, mode="nearest")
    return np.sqrt(np.maximum(power, 1e-16))


def _estimate_ratio_center(ratio_db, active, dominance_db):
    """Find the midpoint between the two groups of microphone level ratios.

    When A speaks, microphone A is louder by some amount; when B speaks, B is.
    The two microphones rarely have the same sensitivity, so the midpoint
    between those two groups is usually not zero. Returns (0, None) when the
    recording does not have two clear groups.
    """
    values = ratio_db[active & np.isfinite(ratio_db)]
    if len(values) < 40:
        return 0.0, None

    # Trim unusual transients, then fit two one-dimensional clusters.
    low, high = np.percentile(values, [2, 98])
    values = values[(values >= low) & (values <= high)]
    center_low, center_high = np.percentile(values, [25, 75])
    for _ in range(20):
        split = (center_low + center_high) / 2.0
        group_low = values[values <= split]
        group_high = values[values > split]
        if len(group_low) == 0 or len(group_high) == 0:
            return 0.0, None
        new_low = float(np.median(group_low))
        new_high = float(np.median(group_high))
        settled = (
            abs(new_low - center_low) < 0.01 and abs(new_high - center_high) < 0.01
        )
        center_low, center_high = new_low, new_high
        if settled:
            break

    smallest_group = max(20, int(0.05 * len(values)))
    if min(
        len(group_low), len(group_high)
    ) < smallest_group or center_high - center_low < max(8.0, 2 * dominance_db + 2.0):
        return 0.0, None
    return (center_low + center_high) / 2.0, (center_low, center_high)


def build_envelopes(
    mono_a, mono_b, sr, speech_a, speech_b, *, fade_ms, duck_db, dominance_db
):
    """Decide who is speaking and build one gain envelope per microphone.

    Both microphones hear both people, so speech on a microphone does not say
    whose it is. The louder microphone, after correcting for their different
    sensitivity, belongs to the person speaking, and the other one is ducked.
    When neither is clearly louder (overlaps, silence), both stay open.

    Returns (envelope_a, envelope_b, detection).
    """
    length = len(mono_a)
    if length == 0 or length != len(mono_b):
        raise ValueError("The two tracks must have the same length and not be empty.")

    frame_samples = max(round(0.020 * sr), 1)
    frame_count = math.ceil(length / frame_samples)
    speech = _speech_frames(speech_a, frame_count, frame_samples, sr)
    speech |= _speech_frames(speech_b, frame_count, frame_samples, sr)
    level_a = _frame_levels(mono_a, frame_count, frame_samples)
    level_b = _frame_levels(mono_b, frame_count, frame_samples)

    # Positive means A is louder.
    ratio_db = 20 * np.log10(level_a / (level_b + 1e-8))
    center, clusters = _estimate_ratio_center(ratio_db, speech, dominance_db)
    owner = np.zeros(frame_count, dtype=np.int8)
    owner[speech & (ratio_db > center + dominance_db)] = 1
    owner[speech & (ratio_db < center - dominance_db)] = -1
    # Remove switches shorter than 100 ms, which would chop consonants.
    owner = median_filter(owner, size=5, mode="nearest")

    def envelope(ducked_frames):
        gain = np.where(ducked_frames, 10 ** (duck_db / 20.0), 1.0).astype(np.float32)
        gain = np.repeat(gain, frame_samples)[:length]
        # A moving average turns each sudden step into a smooth fade.
        fade_samples = max(int(fade_ms / 1000.0 * sr), 1)
        return uniform_filter1d(gain, fade_samples, mode="nearest")

    detection = {
        "ratio_center_db": float(center),
        "ratio_clusters_db": clusters,
        "a_primary_pct": float(np.mean(owner == 1) * 100),
        "b_primary_pct": float(np.mean(owner == -1) * 100),
        "ambiguous_pct": float(np.mean(owner == 0) * 100),
        "dominance_db": float(dominance_db),
    }
    # Trust the result only if both people were found for at least a second.
    seconds_per_pct = length / sr / 100
    detection["passed"] = clusters is not None and (
        min(detection["a_primary_pct"], detection["b_primary_pct"]) * seconds_per_pct
        >= 1.0
    )
    return envelope(owner == -1), envelope(owner == 1), detection


def is_open(envelope):
    """Mark the samples where a microphone is on, or closer to on than to ducked."""
    return envelope >= (1.0 + np.min(envelope)) / 2


def _level_change_db(before, after, mask, sr):
    """Compare two levels where the mask is true, or None for under a second."""
    if np.sum(mask) < sr:
        return None
    return rms_db(after, mask) - rms_db(before, mask)


def check_ducking(audio_a, audio_b, envelope_a, envelope_b, sr):
    """Confirm that ducking lowers the idle microphone and spares the active one.

    Each microphone must be turned down for at least a second in total, and
    fully on for at least a second. Long fades may never reach the full depth.
    """
    results = {"checks": {}}
    for label, audio, envelope in (
        ("a", audio_a, envelope_a),
        ("b", audio_b, envelope_b),
    ):
        ducked = apply_envelope(audio, envelope)
        attenuation = _level_change_db(audio, ducked, ~is_open(envelope), sr)
        preserved = _level_change_db(audio, ducked, envelope > 0.99, sr)
        results[f"speaker_{label}_attenuation_db"] = attenuation
        results[f"speaker_{label}_preserved_change_db"] = preserved
        results["checks"][f"speaker_{label}_attenuated"] = (
            attenuation is not None and attenuation < 0
        )
        results["checks"][f"speaker_{label}_preserved"] = (
            preserved is not None and abs(preserved) <= 0.25
        )
    results["passed"] = all(results["checks"].values())
    return results


# ============================================================
# TONE AND DYNAMICS
# ============================================================


def remove_rumble(audio, sr, cutoff_hz=65.0):
    """Remove handling noise and hum below the range of the voice."""
    if sr <= cutoff_hz * 2.2:
        return audio
    coefficients = butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfilt(coefficients, audio, axis=0).astype(np.float32)


def apply_compressor(audio, sr, *, threshold_db, ratio, attack_ms, release_ms):
    """Turn down the loud moments more than the quiet ones.

    At a ratio of 2, every 2 dB above the threshold becomes 1 dB.
    """
    window = max(int(attack_ms / 1000.0 * sr), 64)
    release = max(int(release_ms / 1000.0 * sr), 64)

    def compress(piece, _kept):
        power = np.square(to_mono(piece), dtype=np.float64)
        power = uniform_filter1d(power, window, mode="nearest")
        level_db = 10 * np.log10(np.maximum(power, 1e-16))
        reduction_db = np.maximum(level_db - threshold_db, 0) * (1.0 - 1.0 / ratio)
        # Averaging over the release time keeps the level from pumping.
        reduction_db = uniform_filter1d(reduction_db, release, mode="nearest")
        return apply_envelope(piece, (10 ** (-reduction_db / 20.0)).astype(np.float32))

    return _in_pieces(audio, sr, window + release, compress)


def _limiter_gain(audio, sr, ceiling_db, release_ms=15):
    """Return the gain for each sample that keeps the audio below the ceiling."""
    ceiling = 10 ** (ceiling_db / 20.0)
    peak = np.max(np.abs(audio), axis=1) if audio.ndim == 2 else np.abs(audio)
    required = np.where(peak > ceiling, ceiling / (peak + 1e-8), 1.0)

    # Start turning down shortly before each peak, then smooth the change.
    lookahead = max(int(release_ms / 1000.0 * sr) // 2, 8)
    gain = minimum_filter1d(required, lookahead, mode="nearest")
    gain = uniform_filter1d(gain, max(lookahead // 4, 4), mode="nearest")
    # Smoothing must never lift the gain above what a peak needs.
    return np.minimum(gain, required).astype(np.float32)


def apply_limiter(audio, sr, ceiling_db, oversample=1, margin_db=0.0):
    """Keep every sample below the ceiling.

    Returns (audio, a dictionary that says how much was turned down).
    """
    limited = 0
    lowest = 1.0

    def limit(piece, kept):
        nonlocal limited, lowest
        dense = piece
        if oversample > 1:
            dense = resample_poly(piece, oversample, 1, axis=0).astype(np.float32)
        gain = _limiter_gain(dense, sr * oversample, ceiling_db - margin_db)
        dense = apply_envelope(dense, gain)
        gain = gain[kept.start * oversample : kept.stop * oversample]
        limited += int(np.sum(gain < 10 ** (-1.0 / 20.0)))
        lowest = min(lowest, float(np.min(gain)))
        return resample_poly(dense, 1, oversample, axis=0) if oversample > 1 else dense

    result = _in_pieces(audio, sr, max(sr // 4, 1), limit)
    return result, {
        "limited_over_1_pct": 100.0 * limited / max(len(audio) * oversample, 1),
        "max_limiting_db": -20 * math.log10(lowest),
    }


def apply_true_peak_limiter(audio, sr, ceiling_db):
    """Limit the peaks that occur between samples as well as on them.

    The audio is limited at four times its sample rate. The margin leaves room
    for the return to the original rate, which can lift a peak slightly.
    """
    return apply_limiter(audio, sr, ceiling_db, oversample=4, margin_db=1.1)


# ============================================================
# LOUDNESS (ITU-R BS.1770)
# ============================================================


def _k_weighting(sr):
    """Return the standard's two filters, which mimic how the ear weighs pitch."""
    # A shelf that lifts the highs, as the head does.
    k = np.tan(np.pi * 1681.974450955533 / sr)
    q = 0.7071752369554196
    vh = 10 ** (3.999843853973347 / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k**2
    shelf = [
        (vh + vb * k / q + k**2) / a0,
        2 * (k**2 - vh) / a0,
        (vh - vb * k / q + k**2) / a0,
        1.0,
        2 * (k**2 - 1) / a0,
        (1 - k / q + k**2) / a0,
    ]
    # A high-pass at about 38 Hz.
    k = np.tan(np.pi * 38.13547087602444 / sr)
    q = 0.5003270373238773
    a0 = 1 + k / q + k**2
    highpass = [1.0, -2.0, 1.0, 1.0, 2 * (k**2 - 1) / a0, (1 - k / q + k**2) / a0]
    return np.array([shelf, highpass])


def measure_lufs(audio, sr):
    """Measure loudness, leaving out silence as the standard says to.

    The level of each 400 ms block counts only if it is above -70 LUFS and
    within 10 LU of the average.
    """
    channels = audio[:, np.newaxis] if audio.ndim == 1 else audio
    filters = _k_weighting(sr)
    memory = np.zeros((len(filters), 2, channels.shape[1]))
    hop = max(round(0.100 * sr), 1)

    # Add up the energy in each tenth of a second, one minute at a time.
    energies = []
    for start in range(0, len(channels), 600 * hop):
        piece, memory = sosfilt(
            filters, channels[start : start + 600 * hop], axis=0, zi=memory
        )
        power = np.sum(np.square(piece, dtype=np.float64), axis=1)
        energies.append(np.add.reduceat(power, np.arange(0, len(power), hop)))
    energy = np.concatenate(energies) if energies else np.zeros(0)

    if len(audio) < 4 * hop:
        average = float(np.sum(energy)) / max(len(audio), 1)
        return -70.0 if average < 1e-10 else float(-0.691 + 10 * np.log10(average))

    # Each 400 ms block is four of those tenths. A partial last tenth is unused.
    energy = energy[: len(audio) // hop]
    blocks = np.convolve(energy, np.ones(4), mode="valid") / (4 * hop)
    blocks = np.maximum(blocks, 1e-20)
    loudness = -0.691 + 10 * np.log10(blocks)

    audible = blocks[loudness >= -70.0]
    if len(audible) == 0:
        return -70.0
    gate = max(-70.0, -0.691 + 10 * np.log10(np.mean(audible)) - 10.0)
    return float(-0.691 + 10 * np.log10(np.mean(blocks[loudness >= gate])))


def measure_speech_lufs(audio, sr, envelope):
    """Measure loudness only where this microphone is open."""
    speech = to_mono(audio)[is_open(envelope)]
    return measure_lufs(speech, sr) if len(speech) >= 1024 else -70.0


def measure_true_peak_db(audio, piece=480_000):
    """Measure the highest peak, including those between samples."""
    peak = 0.0
    for start in range(0, len(audio), piece):
        dense = resample_poly(audio[start : start + piece], 4, 1, axis=0)
        peak = max(peak, float(np.max(np.abs(dense))))
    return float(20 * np.log10(peak + 1e-12))


def normalize_speech(audio, sr, target_lufs, envelope, ceiling_db=None):
    """Move one track to a loudness target with one fixed gain change.

    With a ceiling, the gain stops where ordinary peaks (all but the highest
    0.1 percent) would reach it, so the limiter handles only rare peaks.
    """
    current = measure_speech_lufs(audio, sr, envelope)
    if current < -60:
        return audio  # There is too little speech to measure.
    gain_db = target_lufs - current
    if ceiling_db is not None:
        speech = np.abs(to_mono(audio)[is_open(envelope)])
        routine_peak = np.percentile(speech, 99.9)
        gain_db = min(gain_db, ceiling_db - 20 * np.log10(routine_peak + 1e-12))
    return apply_gain_db(audio, gain_db)


# ============================================================
# CHECKS ON THE TRACKS, THE MIX, AND THE FINISHED FILE
# ============================================================


def check_stem(source, stem, sr, envelope, limiting, target_lufs=None):
    """Measure one cleaned track and check that it is safe to use."""
    lufs = measure_speech_lufs(stem, sr, envelope)
    return {
        "input_lufs": measure_lufs(to_mono(source), sr),
        "output_lufs": lufs,
        "input_peak_db": peak_db(source),
        "output_peak_db": peak_db(stem),
        "open_pct": float(np.mean(is_open(envelope)) * 100),
        **limiting,
        "checks": {
            "valid samples": bool(np.all(np.isfinite(stem))),
            "same length as the source": len(stem) == len(source),
            "no clipping": peak_db(stem) <= 1e-6,
            "loudness on target": target_lufs is None
            or abs(lufs - target_lufs) <= STEM_LOUDNESS_TOLERANCE_LU,
            "gentle limiting": limiting["limited_over_1_pct"]
            <= STEM_LIMITING_MAX_PERCENT,
        },
    }


def check_mix(stem_a, stem_b, envelope_a, envelope_b, sr):
    """Confirm that adding the tracks together keeps both people audible."""
    mix = to_mono(stem_a) + to_mono(stem_b)
    alone_a = (envelope_a > 0.9) & ~is_open(envelope_b)
    alone_b = (envelope_b > 0.9) & ~is_open(envelope_a)
    results = {"checks": {}, "alone_a": alone_a, "alone_b": alone_b}
    for label, stem, alone in (("a", stem_a, alone_a), ("b", stem_b, alone_b)):
        stem_level = rms_db(stem, alone)
        retained = rms_db(mix, alone) - stem_level if alone.any() else float("-inf")
        results[f"speaker_{label}_seconds"] = float(np.sum(alone) / sr)
        results[f"speaker_{label}_retained_db"] = retained
        results["checks"][f"speaker {label.upper()} present"] = np.sum(alone) >= sr
        results["checks"][f"speaker {label.upper()} audible"] = stem_level > -70
        results["checks"][f"speaker {label.upper()} survives the mix"] = retained >= -6
    results["passed"] = all(results["checks"].values())
    return mix, results


def finish_master(mix, sr, target_lufs, ceiling_db, alone_a=None, alone_b=None):
    """Turn a mix into a finished two-channel file and check it.

    The mix gets one fixed gain change and a peak limiter, and no compression.
    A one-channel mix is copied to both channels at the end, because podcast
    platforms measure the finished stereo file. The two masks, when given, mark
    where each person speaks alone and are used to compare their levels.

    Returns (master, report). The caller decides what to do if a check fails.
    """
    copies = TWO_CHANNEL_LU if mix.ndim == 1 else 0.0
    gain_db = target_lufs - (measure_lufs(mix, sr) + copies)
    master, limiting = apply_true_peak_limiter(
        apply_gain_db(mix, gain_db), sr, ceiling_db
    )
    lufs = measure_lufs(master, sr) + copies
    true_peak = measure_true_peak_db(master)
    report = {
        "integrated_lufs": lufs,
        "true_peak_db": true_peak,
        "fixed_gain_db": float(gain_db),
        **limiting,
        "checks": {
            "valid samples": bool(np.all(np.isfinite(master))),
            "same length as the source": len(master) == len(mix),
            "loudness on target": abs(lufs - target_lufs)
            <= MASTER_LOUDNESS_TOLERANCE_LU,
            "peaks below the ceiling": true_peak <= ceiling_db + 0.05,
            "gentle limiting": limiting["limited_over_1_pct"]
            <= MASTER_LIMITING_MAX_PERCENT,
        },
    }
    if alone_a is not None and alone_b is not None:
        level_a, level_b = rms_db(master, alone_a), rms_db(master, alone_b)
        # Two silent speakers would give an undefined difference.
        both = np.isfinite(level_a) and np.isfinite(level_b)
        balance = abs(level_a - level_b) if both else float("inf")
        report["speaker_balance_db"] = balance
        report["checks"]["speakers balanced"] = (
            min(level_a, level_b) > -50 and balance <= MASTER_SPEAKER_BALANCE_MAX_DB
        )
    report["passed"] = all(report["checks"].values())
    if master.ndim == 1:
        master = np.repeat(master[:, np.newaxis], 2, axis=1)
    return master, report
