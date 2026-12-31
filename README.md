# Podcast Mic Ducking

When two people record a podcast in one room with a microphone each, each microphone also picks up the other person. Played together, the two tracks sound like an echo. Ducking works out who is speaking at each moment and turns the other microphone down.

It runs on your computer, so recordings stay private. It is free.

## How to Install It

You need [Python 3.12](https://www.python.org/downloads/) or newer. M4A and AAC files also need [FFmpeg](https://ffmpeg.org/).

```bash
git clone https://github.com/MikeyJarrell/ducking.git
cd ducking
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python ducking_app.py
```

On Windows, the fourth line is `.venv\Scripts\activate`.

On a Mac with Python 3.12 from python.org, `scripts/make-app.sh` builds an ordinary app and puts it in the Applications folder.

## How to Use It

1. Choose the two recordings, one for each microphone. They must start and end at the same moment and have the same sample rate. WAV, FLAC, MP3, M4A, AAC, and Ogg files work, and WAV is best.
2. Choose what you want:

   | Preset | What you get | When to use it |
   |---|---|---|
   | Natural cleanup | The two tracks, with each microphone turned down while the other person speaks, and nothing else changed | You or someone else will mix the episode |
   | Podcast-ready | The same two tracks with the voices balanced, and one finished file as an MP3 and a WAV | You want an episode you can publish or add music to |
   | Custom | The two tracks, with the advanced settings you choose | You have a specific problem to fix |

3. Choose a folder to save in, and press Process.
4. Listen before you publish: several changes of speaker, a moment when both people talk, and the loudest and quietest parts. The app checks loudness and peaks, but it cannot hear whether an edit sounds natural.

## What Podcast-Ready Does

1. Finds the speech on both microphones, and compares their levels 50 times a second to decide whose it is. When neither microphone is clearly louder, as when both people talk, both stay on.
2. Turns the idle microphone down by 15 dB, with fades of 150 milliseconds.
3. Removes rumble below 65 Hz.
4. Brings both voices to the same loudness, with gentle 2:1 compression.
5. Mixes the two tracks and sets the loudness with one fixed volume change. The mix is not compressed.

The finished file has two channels at −16 LUFS with peaks below −1 dB, which is what [Apple Podcasts asks for](https://podcasters.apple.com/support/893-audio-requirements). LUFS is a measure of loudness as a listener hears it, and a number closer to zero is louder.

If a check fails, the app says which one and gives you the two cleaned tracks without a finished file. After you add music or make other edits, measure the loudness again.

## When Something Sounds Wrong

Change one setting at a time under Advanced settings, and compare at the same volume.

| What you hear or see | What to change |
|---|---|
| There is still an echo | Lower Duck level by 3 dB |
| The room noise jumps when the speaker changes | Raise Duck level by 3 dB, or lengthen Fade |
| Words are cut off when the speaker changes | Lengthen Fade |
| One person disappears when both talk | Raise Dominance a little |
| A quiet speaker is turned down | Lower Dominance by 0.5 dB, then lower Speech threshold by 0.05 |
| Noise is treated as speech | Raise Speech threshold by 0.05 |
| A voice sounds flat | Raise the compressor’s threshold, or lower its ratio |
| There is hiss behind the voices | Record at a higher level next time. The app raises a quiet recording’s noise along with its voices |
| “Gentle limiting” fails | Lower the loudness target by 1, or repair the loudest moment by hand |
| The app cannot tell the speakers apart | Check that the two files are different microphones, not two copies of one mix |

## What It Does Not Do

Ducking does not line up tracks that started at different times, separate two voices on one track, or remove reverb, hiss, or hum. It does not cut pauses or mistakes.

## Use It From Python

```python
from ducking_core import PODCAST_READY, clean_pair
from ducking_core.media import load_audio, save_mp3

rate, host, _ = load_audio("host.wav")
_, guest, _ = load_audio("guest.wav")
result = clean_pair(host, guest, rate, PODCAST_READY)
if result.problem:
    print(result.problem)
else:
    save_mp3("episode.mp3", rate, result.master)
```

## For Developers

- `ducking_core/` has all of the audio work. `pipeline.py` is the place to start.
- `ducking_app.py` is the window. It has no audio code.
- `python -m unittest` runs the tests, which use made-up audio and take a few seconds.
- `scripts/check_episodes.py FOLDER` runs Podcast-ready on real recordings and measures the results with FFmpeg.

## License

Anyone may use, change, and share this code under the [MIT License](LICENSE), as long as the license and its copyright line stay with it. Speech detection uses [Silero VAD](https://github.com/snakers4/silero-vad), which has the same license. Its model is included, so the app works offline.

Built by [Mikey Jarrell](https://mikeyjarrell.com) for [Backstory](https://podcasts.apple.com/us/podcast/backstory-how-research-papers-in-economics-get-made/id1718302730), a podcast about how economics papers get made.
