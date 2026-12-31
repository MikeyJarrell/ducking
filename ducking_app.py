#!/usr/bin/env python3
"""The desktop app. All of the audio work is in ducking_core."""

import queue
import threading
import tkinter as tk
from dataclasses import asdict, replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ducking_core.contracts import PODCAST_READY
from ducking_core.media import load_audio, output_names, save_mp3, save_wav
from ducking_core.pipeline import PRESETS, clean_pair, report_table, summarize

AUDIO_FILES = "*.wav *.WAV *.flac *.mp3 *.ogg *.m4a *.aac"

# Each row of numeric settings: (label, setting name, unit).
DUCKING_ROW = (
    ("Duck level", "duck_db", "dB"),
    ("Fade", "fade_ms", "ms"),
    ("Dominance", "dominance_db", "dB"),
    ("Speech threshold", "vad_threshold", ""),
)
# Each finishing step: (checkbox label, its setting, its numeric settings).
FINISHING_ROWS = (
    ("Set loudness", "normalize", (("Target", "target_lufs", "LUFS"),)),
    ("Limit peaks", "limit", (("Ceiling", "true_peak_ceiling_db", "dB"),)),
    (
        "Compress",
        "compress",
        (
            ("Threshold", "compressor_threshold_db", "dB"),
            ("Ratio", "compressor_ratio", ": 1"),
            ("Attack", "compressor_attack_ms", "ms"),
            ("Release", "compressor_release_ms", "ms"),
        ),
    ),
)


def run_job(path_a, path_b, folder, settings, gain_db, progress):
    """Clean two files, save the results in the folder, and return the report."""
    progress(3, "Reading the recordings...")
    rate, audio_a, format_a = load_audio(path_a)
    rate_b, audio_b, format_b = load_audio(path_b)
    if rate != rate_b:
        raise ValueError(
            f"The files use different sample rates ({rate} and {rate_b} Hz). "
            "Export both tracks with the same sample rate."
        )
    cleaned = clean_pair(audio_a, audio_b, rate, settings, (gain_db, gain_db), progress)

    progress(90, "Saving...")
    name_a, name_b, master_name = output_names(path_a, path_b)
    save_wav(folder / name_a, rate, cleaned.stems[0], format_a)
    save_wav(folder / name_b, rate, cleaned.stems[1], format_b)
    saved = [name_a, name_b]
    if cleaned.master is not None:
        save_wav(folder / f"{master_name}.wav", rate, cleaned.master, "PCM_24")
        save_mp3(folder / f"{master_name}.mp3", rate, cleaned.master)
        saved = [f"{master_name}.mp3", f"{master_name}.wav", *saved]

    # Turn the report's columns into lines of text.
    columns = [
        [title, *cells] if title else ["", *cells]
        for title, cells in report_table(cleaned).items()
    ]
    lines = ["".join(f"{cell:<24}" for cell in row).rstrip() for row in zip(*columns)]
    return "\n".join(
        [summarize(cleaned), "", *lines, "", f"Saved in {folder}:"]
        + [f"  {name}" for name in saved]
        + ["", "Listen before you publish: the checks cannot hear a bad edit."]
    )


class DuckingApp(tk.Tk):
    """The main window."""

    def __init__(self):
        super().__init__()
        self.title("Podcast Mic Ducking")
        # The work runs in a second thread, which may not touch the window. It
        # puts messages here, and the window reads them ten times a second.
        self.messages = queue.Queue()
        self.numbers = {}
        self.switches = {}

        main = ttk.Frame(self, padding=15)
        main.grid(sticky="nsew")
        self.path_a = self._path_row(main, 0, "Speaker A:", self._choose_file)
        self.path_b = self._path_row(main, 1, "Speaker B:", self._choose_file)
        self.folder = self._path_row(main, 2, "Save in:", self._choose_folder)

        ttk.Label(main, text="Preset:").grid(row=3, column=0, sticky="w", pady=12)
        self.preset = tk.StringVar(value=next(iter(PRESETS)))
        presets = ttk.Combobox(
            main,
            textvariable=self.preset,
            values=(*PRESETS, "Custom"),
            state="readonly",
            width=30,
        )
        presets.grid(row=3, column=1, sticky="w", padx=5)
        presets.bind("<<ComboboxSelected>>", self._use_preset)

        settings = ttk.LabelFrame(main, text="Advanced settings", padding=10)
        settings.grid(row=4, column=0, columnspan=3, sticky="ew")
        self._number_row(settings, 0, 0, DUCKING_ROW)
        for row, (label, name, fields) in enumerate(FINISHING_ROWS, start=1):
            self.switches[name] = tk.BooleanVar()
            ttk.Checkbutton(settings, text=label, variable=self.switches[name]).grid(
                row=row, column=0, sticky="w"
            )
            self._number_row(settings, row, 1, fields)
        ttk.Label(settings, text="Extra gain").grid(row=4, column=0, sticky="w")
        self._number_row(settings, 4, 1, (("Both tracks", "gain_db", "dB"),))

        self.button = ttk.Button(main, text="Process", command=self._start)
        self.button.grid(
            row=5, column=0, columnspan=3, sticky="ew", pady=(12, 6), ipady=5
        )
        self.status = ttk.Label(main, text="Ready")
        self.status.grid(row=6, column=0, columnspan=3, sticky="w")
        self.bar = ttk.Progressbar(main, maximum=100)
        self.bar.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(5, 0))

        self._use_preset()
        # Work out the size of the window before fixing it.
        self.update_idletasks()
        self.resizable(False, False)
        self.lift()
        self.focus_force()

    # --- Building the window ---

    def _path_row(self, parent, row, label, choose):
        """Add a label, a box for a path, and a Browse button."""
        variable = tk.StringVar()
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=variable, width=55).grid(
            row=row, column=1, padx=5, pady=2
        )
        ttk.Button(parent, text="Browse...", command=lambda: choose(variable)).grid(
            row=row, column=2
        )
        return variable

    def _number_row(self, parent, row, column, fields):
        """Add a line of numeric settings."""
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=column, columnspan=2 - column, sticky="w", pady=3)
        for label, name, unit in fields:
            self.numbers[name] = tk.StringVar(value="0")
            ttk.Label(frame, text=label).pack(side="left", padx=(8, 3))
            ttk.Entry(frame, textvariable=self.numbers[name], width=6).pack(side="left")
            ttk.Label(frame, text=unit).pack(side="left", padx=(2, 4))

    def _choose_file(self, variable):
        path = filedialog.askopenfilename(
            title="Choose a recording",
            filetypes=[("Audio files", AUDIO_FILES), ("All files", "*.*")],
        )
        if path:
            variable.set(path)
            if not self.folder.get():
                self.folder.set(str(Path(path).parent))

    def _choose_folder(self, variable):
        path = filedialog.askdirectory(title="Choose where to save")
        if path:
            variable.set(path)

    def _use_preset(self, _event=None):
        """Copy the chosen preset into the advanced settings."""
        preset = PRESETS.get(self.preset.get())
        if preset is None:  # Custom keeps whatever is there.
            return
        for name, value in asdict(preset).items():
            if name in self.switches:
                self.switches[name].set(value)
            elif name in self.numbers:
                self.numbers[name].set(f"{value:g}")
        self.numbers["gain_db"].set("0")

    # --- Processing ---

    def _start(self):
        """Read the window, then start the work in a second thread."""
        try:
            for name, variable in (("A", self.path_a), ("B", self.path_b)):
                if not Path(variable.get()).is_file():
                    raise ValueError(f"Choose a recording for Speaker {name}.")
            folder = Path(self.folder.get() or Path(self.path_a.get()).parent)
            if not folder.is_dir():
                raise ValueError("Choose a folder to save in.")
            numbers = {}
            for name, variable in self.numbers.items():
                try:
                    numbers[name] = float(variable.get())
                except ValueError:
                    raise ValueError(
                        f"“{variable.get()}” in the settings is not a number."
                    ) from None
            gain_db = numbers.pop("gain_db")
            settings = replace(
                PODCAST_READY,
                **numbers,
                **{name: switch.get() for name, switch in self.switches.items()},
                make_master=self.preset.get() == "Podcast-ready",
            )
        except ValueError as error:
            messagebox.showerror("Check the settings", str(error))
            return

        self.button.config(state="disabled")
        job = (Path(self.path_a.get()), Path(self.path_b.get()), folder, settings)
        threading.Thread(target=self._work, args=(*job, gain_db), daemon=True).start()
        self.after(100, self._read_messages)

    def _work(self, *job):
        """Run the job in the second thread and send back the result."""
        try:
            report = run_job(
                *job, lambda percent, text: self.messages.put((percent, text))
            )
            self.messages.put(("done", report))
        except Exception as error:  # Show every failure instead of hanging.
            self.messages.put(("failed", str(error)))

    def _read_messages(self):
        """Show progress, and the report when the work is done."""
        while not self.messages.empty():
            kind, text = self.messages.get()
            if kind in ("done", "failed"):
                self.button.config(state="normal")
                self.bar["value"] = 100 if kind == "done" else 0
                self.status.config(text="Done" if kind == "done" else "Stopped")
                if kind == "done":
                    self._show_report(text)
                else:
                    messagebox.showerror("The recordings were not processed", text)
                return
            self.bar["value"] = kind
            self.status.config(text=text)
        self.after(100, self._read_messages)

    def _show_report(self, report):
        """Open the report in its own window."""
        window = tk.Toplevel(self)
        window.title("Report")
        text = tk.Text(
            window,
            wrap="word",
            font=("Menlo", 12),
            width=98,
            height=20,
            padx=12,
            pady=12,
        )
        text.insert("1.0", report)
        text.config(state="disabled")
        text.pack(fill="both", expand=True)
        ttk.Button(window, text="Close", command=window.destroy).pack(pady=10)
        window.lift()
        window.focus_force()


if __name__ == "__main__":
    DuckingApp().mainloop()
