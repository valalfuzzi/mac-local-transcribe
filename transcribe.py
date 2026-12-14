"""Transcribe any audio or video file on an Apple Silicon Mac, locally.

Uses mlx-whisper with the whisper-large-v3-turbo model. The audio never
leaves your Mac. You get a .txt and a .srt next to each other, and with
--words a word-level JSON (for cutting video on word boundaries).

Three rules are built in, because skipping any of them makes the tool
slow or stuck:

1. The audio is cut into ~10-minute chunks with ffmpeg before
   transcribing. A long file plus the model doesn't fit in 16 GB of
   memory: macOS starts swapping to disk and the run never finishes.
   Chunked, an M4 runs about 14x real time.
2. After the first download, the model is loaded from its local folder
   with HF_HUB_OFFLINE=1, so it doesn't call HuggingFace on every run
   (and works with no internet).
3. Word timestamps are off unless you pass --words. They are about 14x
   slower.

Usage:
    python transcribe.py interview.mp4
    python transcribe.py lecture.m4a --out transcripts --language en
    python transcribe.py clip.mov --words
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

MODEL_REPO = "mlx-community/whisper-large-v3-turbo"
CHUNK_MINUTES = 10
# A last chunk shorter than this is skipped: Whisper invents text for a
# fraction of a second of near-silence.
MIN_CHUNK_S = 1.0


# ---------------------------------------------------------------- model

def hf_cache_dir() -> Path:
    """Where huggingface_hub keeps downloaded models."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def find_snapshot(repo: str = MODEL_REPO, cache: Path | None = None) -> Path | None:
    """The local copy of the model, if a complete one is already downloaded."""
    cache = cache or hf_cache_dir()
    folder = cache / ("models--" + repo.replace("/", "--")) / "snapshots"
    complete = [Path(p) for p in glob.glob(str(folder / "*"))
                if (Path(p) / "config.json").exists()]
    if not complete:
        return None
    return max(complete, key=lambda p: p.stat().st_mtime)


def model_source(repo: str = MODEL_REPO, cache: Path | None = None) -> str:
    """Local snapshot path (and offline mode) if we have it, else the repo name.

    HF_HUB_OFFLINE has to be set before huggingface_hub is imported, which
    is why mlx_whisper is imported later, inside transcribe_chunk.
    """
    snap = find_snapshot(repo, cache)
    if snap is None:
        return repo  # first run: let mlx-whisper download it once
    os.environ["HF_HUB_OFFLINE"] = "1"
    return str(snap)


# ---------------------------------------------------------------- audio

def extract_audio(src: Path, wav: Path, run=subprocess.run) -> None:
    """Any audio/video file -> 16 kHz mono WAV, the format Whisper uses."""
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)


def split_audio(wav: Path, outdir: Path, chunk_s: int = CHUNK_MINUTES * 60,
                run=subprocess.run) -> list[Path]:
    """Cut the WAV into chunk_s-second pieces. Returns them in order."""
    outdir.mkdir(parents=True, exist_ok=True)
    for old in outdir.glob("chunk_*.wav"):
        old.unlink()
    run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-f", "segment",
         "-segment_time", str(chunk_s), "-c", "copy",
         str(outdir / "chunk_%03d.wav")], check=True)
    return sorted(outdir.glob("chunk_*.wav"))


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def chunk_offsets(chunks: list[Path]) -> list[float]:
    """Start time of each chunk in the full file, from the real chunk lengths."""
    offsets, total = [], 0.0
    for c in chunks:
        offsets.append(total)
        total += wav_duration(c)
    return offsets


# ---------------------------------------------------------------- results

def merge(results: list[dict], offsets: list[float]) -> dict:
    """Join per-chunk Whisper results into one, shifting every timestamp."""
    segments, texts = [], []
    for res, off in zip(results, offsets):
        for s in res.get("segments", []):
            s = dict(s, start=s["start"] + off, end=s["end"] + off)
            if s.get("words"):
                s["words"] = [dict(w, start=w["start"] + off, end=w["end"] + off)
                              for w in s["words"]]
            segments.append(s)
        text = (res.get("text") or "").strip()
        if text:
            texts.append(text)
    return {"text": " ".join(texts), "segments": segments}


def srt_time(seconds: float) -> str:
    ms = int(round(max(seconds, 0.0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(segments: list[dict]) -> str:
    blocks = []
    for s in segments:
        text = (s.get("text") or "").strip()
        if not text:
            continue
        blocks.append(f"{len(blocks) + 1}\n{srt_time(s['start'])} --> "
                      f"{srt_time(s['end'])}\n{text}\n")
    return "\n".join(blocks)


def to_words(segments: list[dict]) -> list[dict]:
    words = []
    for s in segments:
        for w in s.get("words") or []:
            text = (w.get("word") or "").strip()
            if text:
                words.append({"text": text, "start": round(w["start"], 3),
                              "end": round(w["end"], 3)})
    return words


# ---------------------------------------------------------------- run

def transcribe_chunk(path: Path, model: str, words: bool,
                     language: str | None, prompt: str | None) -> dict:
    import mlx_whisper  # imported here so HF_HUB_OFFLINE is already set

    opts = {"path_or_hf_repo": model, "word_timestamps": words,
            "verbose": None, "initial_prompt": prompt}
    if language:
        opts["language"] = language
    return mlx_whisper.transcribe(str(path), **opts)


def transcribe_file(src: Path, outdir: Path, words: bool = False,
                    language: str | None = None, prompt: str | None = None,
                    chunk_s: int = CHUNK_MINUTES * 60, run=subprocess.run,
                    transcriber=transcribe_chunk, log=print) -> dict:
    """Transcribe one file and write <name>.txt, <name>.srt (and .words.json)."""
    src = Path(src).expanduser().resolve()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    model = model_source()
    started = time.time()

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        extract_audio(src, wav, run=run)
        audio_s = wav_duration(wav)
        chunks = split_audio(wav, Path(tmp) / "chunks", chunk_s, run=run)
        offsets = chunk_offsets(chunks)
        results, kept = [], []
        for i, (c, off) in enumerate(zip(chunks, offsets), 1):
            if len(chunks) > 1 and wav_duration(c) < MIN_CHUNK_S:
                log(f"  chunk {i}/{len(chunks)}  skipped (under {MIN_CHUNK_S:.0f}s)")
                continue
            t = time.time()
            results.append(transcriber(c, model, words, language, prompt))
            kept.append(off)
            log(f"  chunk {i}/{len(chunks)}  {time.time() - t:.0f}s")

    merged = merge(results, kept)
    elapsed = time.time() - started
    out = {"txt": outdir / f"{src.stem}.txt", "srt": outdir / f"{src.stem}.srt"}
    out["txt"].write_text(merged["text"] + "\n", encoding="utf-8")
    out["srt"].write_text(to_srt(merged["segments"]), encoding="utf-8")
    if words:
        out["words"] = outdir / f"{src.stem}.words.json"
        out["words"].write_text(json.dumps(to_words(merged["segments"]),
                                           indent=1, ensure_ascii=False),
                                encoding="utf-8")
    return {"files": out, "audio_s": audio_s, "elapsed_s": elapsed,
            "chunks": len(chunks)}


def check_machine() -> str | None:
    """A reason this Mac can't run the tool, or None if it's fine."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return "mlx-whisper needs a Mac with Apple Silicon (M1 or newer)."
    if not shutil.which("ffmpeg"):
        return "ffmpeg is missing. Install it with: brew install ffmpeg"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Private transcription on your Mac.")
    ap.add_argument("files", nargs="+", help="audio or video files")
    ap.add_argument("--out", default=None, help="output folder (default: next to each file)")
    ap.add_argument("--words", action="store_true",
                    help="also write word-level timestamps (about 14x slower)")
    ap.add_argument("--language", default=None, help="e.g. en, es (default: auto-detect)")
    ap.add_argument("--prompt", default=None,
                    help="names and terms to spell right, e.g. \"Acme, Jo Lin\"")
    ap.add_argument("--chunk-minutes", type=float, default=CHUNK_MINUTES)
    args = ap.parse_args(argv)

    problem = check_machine()
    if problem:
        print(problem, file=sys.stderr)
        return 1

    for f in args.files:
        src = Path(f).expanduser()
        if not src.is_file():
            print(f"Not found: {src}", file=sys.stderr)
            return 1
        print(f"{src.name}")
        if find_snapshot() is None:
            print("  first run: downloading the model once (~1.6 GB)")
        res = transcribe_file(src, Path(args.out) if args.out else src.parent,
                              words=args.words, language=args.language,
                              prompt=args.prompt,
                              chunk_s=max(1, round(args.chunk_minutes * 60)))
        speed = res["audio_s"] / res["elapsed_s"] if res["elapsed_s"] else 0
        print(f"  {res['audio_s'] / 60:.1f} min of audio in "
              f"{res['elapsed_s'] / 60:.1f} min ({speed:.1f}x real time)")
        for path in res["files"].values():
            print(f"  -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
