# Ducking: Status

last-reviewed: 2026-12-30

Finished. Version 2.0.0 is the current version, and no work is planned.

| Part | Status |
|---|---|
| Web app | Live at [mikeyjarrell.com/ducking](https://mikeyjarrell.com/ducking) |
| Mac app | Built with `scripts/make-app.sh` |
| Python package | `ducking-core` 2.0.0, used by Backstory |

## Versions

- **2.0.0, December 2026.** The finished file is a two-channel file at −16 LUFS, the podcast standard, and comes as an MP3 as well as a WAV. Before, it was a one-channel file at −18 LUFS, which played 1 dB too loud on two speakers and which Apple does not accept as a WAV. A program with theme music is now leveled and checked after the music is added, and trimmed recordings start and end with a short fade. These came from producing a Backstory episode in November 2026. M4A and AAC files now work, a failed finished file no longer loses the cleaned tracks in the web app, an hour of audio needs about half as much memory, and PyTorch is gone, which made the Mac app about 60 percent smaller. The loudness meter had been 0.04 LU off the standard and is now exact.
- **1.0.0, July 2026.** The audio code moved into a package that both apps and Backstory share.
