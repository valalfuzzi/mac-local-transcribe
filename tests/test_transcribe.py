"""Tests for the chunking, merging and SRT logic.

No model, no network, no ffmpeg: ffmpeg and Whisper are replaced by stubs
that write tiny silent WAV files and return made-up results.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import transcribe as t  # noqa: E402

RATE = 16000


def write_wav(path, seconds):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"\x00\x00" * int(seconds * RATE))


class FakeFfmpeg:
    """Stands in for subprocess.run(["ffmpeg", ...])."""

    def __init__(self, total_s, chunk_lengths):
        self.total_s = total_s
        self.chunk_lengths = chunk_lengths
        self.calls = []

    def __call__(self, cmd, check=True):
        self.calls.append(cmd)
        if "segment" in cmd:
            pattern = cmd[-1]
            for i, secs in enumerate(self.chunk_lengths):
                write_wav(pattern % i, secs)
        else:
            write_wav(cmd[-1], self.total_s)


class TimeFormat(unittest.TestCase):
    def test_srt_time(self):
        self.assertEqual(t.srt_time(0), "00:00:00,000")
        self.assertEqual(t.srt_time(3661.5), "01:01:01,500")
        self.assertEqual(t.srt_time(59.9996), "00:01:00,000")
        self.assertEqual(t.srt_time(-1), "00:00:00,000")


class Srt(unittest.TestCase):
    def test_numbers_blocks_and_skips_empty_text(self):
        segs = [{"start": 0, "end": 1.2, "text": " Hello there."},
                {"start": 1.2, "end": 2, "text": "  "},
                {"start": 2, "end": 3.25, "text": "Second line."}]
        self.assertEqual(t.to_srt(segs),
                         "1\n00:00:00,000 --> 00:00:01,200\nHello there.\n\n"
                         "2\n00:00:02,000 --> 00:00:03,250\nSecond line.\n")

    def test_empty(self):
        self.assertEqual(t.to_srt([]), "")


class Merge(unittest.TestCase):
    def test_shifts_segments_and_words_by_chunk_offset(self):
        r1 = {"text": " One. ", "segments": [
            {"start": 0.0, "end": 1.0, "text": "One.",
             "words": [{"word": " One.", "start": 0.1, "end": 0.9}]}]}
        r2 = {"text": "Two.", "segments": [
            {"start": 0.5, "end": 2.0, "text": "Two.",
             "words": [{"word": " Two.", "start": 0.5, "end": 1.5}]}]}
        out = t.merge([r1, r2], [0.0, 600.0])
        self.assertEqual(out["text"], "One. Two.")
        self.assertEqual(out["segments"][1]["start"], 600.5)
        self.assertEqual(out["segments"][1]["words"][0]["end"], 601.5)
        # the input is not modified
        self.assertEqual(r2["segments"][0]["start"], 0.5)

    def test_skips_silent_chunks_in_text(self):
        out = t.merge([{"text": "A", "segments": []}, {"text": " ", "segments": []}],
                      [0, 600])
        self.assertEqual(out["text"], "A")

    def test_words_json(self):
        segs = [{"words": [{"word": " hi", "start": 1.23456, "end": 1.5},
                           {"word": " ", "start": 1.5, "end": 1.6}]},
                {"text": "no words"}]
        self.assertEqual(t.to_words(segs), [{"text": "hi", "start": 1.235, "end": 1.5}])


class Chunking(unittest.TestCase):
    def test_split_asks_ffmpeg_for_ten_minute_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeFfmpeg(0, [1, 1, 0.5])
            chunks = t.split_audio(Path(tmp) / "a.wav", Path(tmp) / "c", run=fake)
            self.assertEqual([c.name for c in chunks],
                             ["chunk_000.wav", "chunk_001.wav", "chunk_002.wav"])
            cmd = fake.calls[0]
            self.assertEqual(cmd[cmd.index("-segment_time") + 1], "600")

    def test_split_removes_old_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "c"
            out.mkdir()
            write_wav(out / "chunk_009.wav", 0.1)
            chunks = t.split_audio(Path(tmp) / "a.wav", out, run=FakeFfmpeg(0, [1]))
            self.assertEqual([c.name for c in chunks], ["chunk_000.wav"])

    def test_offsets_come_from_real_chunk_lengths(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, secs in enumerate([2.0, 1.5, 0.25]):
                p = Path(tmp) / f"chunk_{i:03d}.wav"
                write_wav(p, secs)
                paths.append(p)
            self.assertEqual(t.chunk_offsets(paths), [0.0, 2.0, 3.5])


class Model(unittest.TestCase):
    def make_cache(self, tmp, complete=True):
        snap = Path(tmp) / "models--mlx-community--whisper-large-v3-turbo" / "snapshots" / "abc123"
        snap.mkdir(parents=True)
        if complete:
            (snap / "config.json").write_text("{}")
        return snap

    def test_no_snapshot_uses_repo_name_and_stays_online(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HF_HUB_OFFLINE", None)
            self.assertEqual(t.model_source(cache=Path(tmp)), t.MODEL_REPO)
            self.assertNotIn("HF_HUB_OFFLINE", os.environ)

    def test_half_download_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make_cache(tmp, complete=False)
            self.assertIsNone(t.find_snapshot(cache=Path(tmp)))

    def test_snapshot_means_local_path_and_offline(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear=False):
            snap = self.make_cache(tmp)
            self.assertEqual(t.model_source(cache=Path(tmp)), str(snap))
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

    def test_cache_dir_respects_env(self):
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": "/x/hub"}):
            self.assertEqual(t.hf_cache_dir(), Path("/x/hub"))
        with mock.patch.dict(os.environ, {"HF_HOME": "/y"}):
            os.environ.pop("HF_HUB_CACHE", None)
            self.assertEqual(t.hf_cache_dir(), Path("/y/hub"))


class EndToEnd(unittest.TestCase):
    """Whole file flow with fake ffmpeg and a fake transcriber (invented text)."""

    def run_flow(self, words):
        seen = []

        def fake_whisper(path, model, want_words, language, prompt):
            seen.append((Path(path).name, want_words, language, prompt))
            i = len(seen)
            return {"text": f"Part {i}.", "segments": [
                {"start": 0.25, "end": 0.75, "text": f"Part {i}.",
                 "words": [{"word": f" Part{i}", "start": 0.25, "end": 0.75}]}]}

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        src = Path(tmp) / "example meeting.mp4"
        src.write_bytes(b"not really a video")
        with mock.patch.object(t, "model_source", return_value="model"):
            res = t.transcribe_file(src, Path(tmp) / "out", words=words,
                                    language="en", prompt="Acme",
                                    run=FakeFfmpeg(3.5, [1.0, 1.0, 1.5]),
                                    transcriber=fake_whisper, log=lambda *_: None)
        return res, seen

    def test_writes_txt_and_srt_with_shifted_times(self):
        res, seen = self.run_flow(words=False)
        files = res["files"]
        self.assertEqual(set(files), {"txt", "srt"})
        self.assertEqual(files["txt"].read_text(), "Part 1. Part 2. Part 3.\n")
        srt = files["srt"].read_text()
        self.assertIn("3\n00:00:02,250 --> 00:00:02,750\nPart 3.", srt)
        self.assertEqual(res["chunks"], 3)
        self.assertAlmostEqual(res["audio_s"], 3.5)
        self.assertEqual(seen[0], ("chunk_000.wav", False, "en", "Acme"))

    def test_tiny_last_chunk_is_skipped(self):
        seen = []

        def fake_whisper(path, *rest):
            seen.append(Path(path).name)
            return {"text": "Hi.", "segments": [{"start": 0, "end": 1, "text": "Hi."}]}

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        src = Path(tmp) / "clip.wav"
        src.write_bytes(b"x")
        with mock.patch.object(t, "model_source", return_value="model"):
            res = t.transcribe_file(src, Path(tmp), run=FakeFfmpeg(2.3, [1.0, 1.0, 0.3]),
                                    transcriber=fake_whisper, log=lambda *_: None)
        self.assertEqual(seen, ["chunk_000.wav", "chunk_001.wav"])
        self.assertIn("00:00:01,000 --> 00:00:02,000", res["files"]["srt"].read_text())

    def test_words_flag_writes_word_json(self):
        res, seen = self.run_flow(words=True)
        self.assertTrue(seen[0][1])
        words = json.loads(res["files"]["words"].read_text())
        self.assertEqual(words[1], {"text": "Part2", "start": 1.25, "end": 1.75})


class Cli(unittest.TestCase):
    def test_stops_with_a_clear_message_on_wrong_machine(self):
        with mock.patch.object(t, "check_machine", return_value="needs Apple Silicon"), \
                mock.patch("sys.stderr"):
            self.assertEqual(t.main(["a.mp4"]), 1)

    def test_missing_file(self):
        with mock.patch.object(t, "check_machine", return_value=None), \
                mock.patch("sys.stderr"):
            self.assertEqual(t.main(["/no/such/file.mp4"]), 1)


if __name__ == "__main__":
    unittest.main()
