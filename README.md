[Español](README.es.md) · **English**

![mac-local-transcribe](assets/banner-en.png)

# mac-local-transcribe

Free, private transcription on your Mac: drop in an audio or video file, get a `.txt` and a `.srt` back.

## What this is

A small script that turns recordings (meetings, interviews, classes, videos) into text and subtitles using Whisper, running on your own Mac. The audio never leaves your computer and you don't need an account or an API key. It works in English, Spanish and the other languages Whisper knows; it detects the language on its own.

## The problem it solves

Transcription services charge per minute and ask you to upload your recordings. Running Whisper locally is free, but the obvious way of doing it gets stuck: on a 16 GB Mac, an hour-long file plus the model doesn't fit in memory, macOS starts swapping to disk, and the run never ends. This script handles that for you.

## How to install it

You need a Mac with Apple Silicon (M1 or newer) and [Homebrew](https://brew.sh).

1. Open Terminal and install ffmpeg and a recent Python:
   ```bash
   brew install ffmpeg python
   ```
2. Download this repo and set it up:
   ```bash
   git clone https://github.com/valalfuzzi/mac-local-transcribe.git
   cd mac-local-transcribe
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```
3. Transcribe your first file (the first run downloads the model once, about 1.6 GB):
   ```bash
   .venv/bin/python transcribe.py ~/Downloads/my-recording.mp4
   ```

**You'll know it worked when** `my-recording.txt` and `my-recording.srt` show up next to your file.

## How to use it

```bash
.venv/bin/python transcribe.py interview.m4a                 # .txt + .srt next to the file
.venv/bin/python transcribe.py *.mp4 --out transcripts       # several files, one output folder
.venv/bin/python transcribe.py talk.mov --language es        # skip language detection
.venv/bin/python transcribe.py demo.mp4 --prompt "Acme, Jo Lin"  # spell names right
.venv/bin/python transcribe.py clip.mov --words              # also clip.words.json, for video editing
```

## See it in action

![Example run in Terminal: a 47-minute file transcribed in 3.4 minutes, then the first lines of the .srt (invented example)](assets/example.png)

*Invented example. The file name, numbers and text are made up.*

```mermaid
flowchart LR
  A[audio or video] --> B[ffmpeg: 16 kHz WAV]
  B --> C[10-minute chunks]
  C --> D[Whisper on your Mac]
  D --> E[timestamps put back together]
  E --> F[.txt + .srt]
```

## Why it's built this way

Three rules, learned by breaking them:

1. **It cuts the audio into 10-minute chunks first.** Fed a 40-minute file whole, a 16 GB Mac ran for over 40 minutes with swap nearly full and never finished. Cut into chunks, the same Mac (an M4) runs about 14x real time: an hour of audio in roughly 4 to 5 minutes.
2. **It loads the model from your disk.** After the first download it points Whisper at the local copy and turns on offline mode (`HF_HUB_OFFLINE=1`). Otherwise it checks HuggingFace on every run and fails without internet.
3. **Word timestamps are off unless you ask.** `--words` is about 14x slower (close to 1x real time). Plain subtitles don't need it; cutting video on exact words does.

And one warning: **don't judge speed from a short test.** A 5-minute clip tells you nothing about a 40-minute file, because the limit is memory, not processing. The script prints the real speed for each whole file.

It's safe because it only reads the files you give it and writes the results next to them (or in `--out`). Nothing is uploaded; the only internet use is the one-time model download.

<details>
<summary>Technical background</summary>

- **Stack:** Python 3.10+, [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) with `mlx-community/whisper-large-v3-turbo`, ffmpeg.
- **How it works:** ffmpeg converts the input to 16 kHz mono PCM, then splits it with the segment muxer (`-c copy`). Each chunk's start time comes from its real length (read with `wave`), so timestamps don't drift. Whisper runs per chunk; segments and words are shifted by that offset and merged. A last chunk under 1 second is skipped, because Whisper invents text for a fraction of a second of near-silence.
- **Model location:** the HuggingFace cache (`HF_HUB_CACHE`, `HF_HOME/hub` or `~/.cache/huggingface/hub`). A snapshot counts only if it has `config.json`, so a half-finished download isn't used. `mlx_whisper` is imported after `HF_HUB_OFFLINE` is set, since huggingface_hub reads it at import.
- **Limitations:** no speaker labels (it doesn't say who said what). A word that falls exactly on a chunk boundary can be split or repeated. Apple Silicon only.
- **Tests:** `python3 -m unittest discover -s tests`. They cover chunking, offsets, merging, SRT and the model lookup with stubs: no model, no ffmpeg, no network.

</details>

## Questions

- Shared as-is: [open an issue](https://github.com/valalfuzzi/mac-local-transcribe/issues) and I'll look when I can.
- MIT license.

## More tools like this

I publish free tools like this one in my newsletter, [Val en Nerd Heart](https://valatnerdheart.substack.com) (in Spanish).

## Who made it

Me, [Valeria Alfuzzi](https://www.valeriaalfuzzi.com), a Notion consultant and AI systems architect at [Nerd Heart](https://nerdheart.net). If you want something like this for your business, or have an idea to make it better, email me at [team@nerdheart.net](mailto:team@nerdheart.net) or visit [valeriaalfuzzi.com](https://www.valeriaalfuzzi.com).
