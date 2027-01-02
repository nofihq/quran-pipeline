"""A machine failure is told apart from a bad clip, and an interrupted render leaves no video behind."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/v2"))
import engine as E  # noqa: E402
import render as R  # noqa: E402


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.clip = self.dir / "clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=108x192:r=30:d=2",
                        "-f", "lavfi", "-i", "sine=d=2", "-shortest", str(self.clip)], check=True)


class FaultTest(Case):
    def job(self, path, **patches):
        out = self.dir / "job"
        with patch.object(E, "_phone_run", **patches):
            result = E.run(path, out)
        self.assertEqual(json.loads((out / "job.json").read_text())["fault"], result["job"]["fault"])
        return result["job"]

    def test_a_broken_gpu_is_not_the_clips_fault(self):
        job = self.job(self.clip, side_effect=RuntimeError("CUDA error: unknown error"))
        self.assertEqual(job["status"], "hold")
        self.assertIn("CUDA error", job["fault"])

    def test_a_clip_with_no_quran_is_no_fault(self):
        job = self.job(self.clip, return_value=({"status": "not_recited", "words": []}, None, 0.04))
        self.assertEqual((job["status"], job["fault"]), ("hold", None))

    def test_a_damaged_file_is_no_fault(self):
        self.clip.write_bytes(b"not a video")
        self.assertIsNone(self.job(self.clip)["fault"])

    def test_a_full_disk_is_a_fault(self):
        with patch.object(E.shutil, "copyfile", side_effect=OSError(28, "No space left on device")):
            self.assertIn("No space left", self.job(self.clip)["fault"])

    def test_a_fault_of_the_second_reading_is_kept(self):
        out = self.dir / "job"
        job = lambda fault: {"quality": {"issues": ["x"], "notes": []}, "alignment": {"words": [1]}, "_bundle": ("", {}),
                             "job": {"status": "hold", "sha256": "a", "fault": fault}}
        with patch.object(E, "_job", side_effect=[job(None), job("main model (RuntimeError): CUDA")]), \
                patch.object(E.PH, "model_name", return_value="muaalem"):
            self.assertIn("CUDA", E.run("x", out, "phone")["job"]["fault"])
        self.assertIn("CUDA", json.loads((out / "job.json").read_text())["fault"])

    def test_only_the_final_verdict_is_written(self):
        job = lambda status: {"quality": {"issues": ["x"], "notes": []}, "alignment": {"words": [1]}, "_bundle": ("", {}),
                              "job": {"status": status, "sha256": status, "fault": None}}      # replaced in between
        with patch.object(E, "_job", side_effect=[job("hold"), job("pass")]), \
                patch.object(E.PH, "model_name", return_value="muaalem"):
            self.assertEqual(E.run("x", self.dir / "job", "phone")["job"]["status"], "hold")
        self.assertEqual(json.loads((self.dir / "job/job.json").read_text())["status"], "hold")

    def test_any_crash_is_a_fault(self):
        for e in (ImportError("torch"), KeyError("x")):
            with patch.object(E.A, "decode", side_effect=e):
                self.assertIn(type(e).__name__, self.job(self.clip)["fault"])

    def test_a_killed_decoder_is_a_fault(self):
        for code, fault in ((-9, True), (1, False)):
            with patch.object(E.A, "decode", side_effect=subprocess.CalledProcessError(code, "ffmpeg")):
                self.assertEqual(bool(self.job(self.clip)["fault"]), fault)

    def test_results_that_cannot_be_saved(self):
        with patch.object(E, "_phone_run", return_value=({"status": "not_recited", "words": []}, None, 0.04)), \
                patch.object(E, "_write_bundle", side_effect=OSError(28, "No space left on device")):
            self.assertIn("No space left", E.run(self.clip, self.dir / "job")["job"]["fault"])

    def test_copies_left_by_killed_workers(self):
        with patch.object(E.tempfile, "gettempdir", return_value=str(self.dir)):
            for name, age in (("qp-engine-abcd1234", 2), ("qp-render-abcd_234", 2), ("qp-engine-abcd1235", 0), ("qp-render-backup", 2)):
                (self.dir / name).mkdir()
                E.os.utime(self.dir / name, (E.time.time() - age * 86400,) * 2)
            E._sweep()
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["clip.mp4", "qp-engine-abcd1235", "qp-render-backup"])

    def limited(self, body):
        """run_limited with `body(try number)` in place of evaluation; returns (job, tries)."""
        out, tries = self.dir / "job", self.dir / "tries"
        tries.write_text("")

        def evaluate(path, view, pin):
            with tries.open("a") as f:
                f.write("x")
            job = body(len(tries.read_text()))["job"]
            return {"job": dict(job, engine="v2"), "alignment": {}, "quality": {}, "_bundle": ("", {})}
        with patch.object(E, "_evaluate", evaluate), patch.object(E, "TIME_LIMIT", 1), patch.object(E, "TRY_WAITS", (0, 0)):
            job = E.run_limited(self.clip, out)["job"]
        return job, len(tries.read_text())

    def test_a_frozen_job_is_ended(self):
        def freeze(n):
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
            decoder = subprocess.Popen(["sleep", "60"])
            (self.dir / "decoder").write_text(str(decoder.pid))
            time.sleep(60)
        start = time.time()
        job, tries = self.limited(freeze)
        self.assertLess(time.time() - start, 20)
        self.assertEqual((job["status"], tries), ("hold", 3))
        self.assertIn("no result after", job["fault"])
        self.assertEqual(json.loads((self.dir / "job/job.json").read_text())["fault"], job["fault"])
        time.sleep(0.2)
        decoder = Path("/proc") / (self.dir / "decoder").read_text() / "stat"
        self.assertTrue(not decoder.exists() or decoder.read_text().split()[2] == "Z")

    def test_partial_worker_results_never_publish(self):
        out = self.dir / "job"
        def partial(parent, response, *args):
            os.setsid()
            response.write_text('{"job":{"status":"pass"')
            if response.name == "result-0.json":
                time.sleep(30)
        with patch.object(E, "_child", partial), patch.object(E, "TIME_LIMIT", .25), patch.object(E, "TRY_WAITS", (0,)):
            start = time.monotonic()
            job = E.run_limited(self.clip, out)["job"]
        self.assertLess(time.monotonic() - start, 5)
        self.assertIn("JSONDecodeError", job["fault"])
        self.assertEqual(json.loads((out / "job.json").read_text())["status"], "hold")

    def test_retry_uses_the_original_snapshot(self):
        digest = E._sha256(self.clip)
        def swap(*args):
            if self.clip.stat().st_size:
                self.clip.write_bytes(b"")
                os._exit(1)
            return {"status": "not_recited", "words": []}, None, .04
        with patch.object(E, "_phone_run", swap), patch.object(E, "TRY_WAITS", (0,)):
            job = E.run_limited(self.clip, None)["job"]
        self.assertEqual((job["fault"], job["sha256"]), (None, digest))

    def test_a_killed_job_is_tried_again(self):
        good = {"job": {"status": "pass", "fault": None}}
        job, tries = self.limited(lambda n: good if n == 2 else os.kill(os.getpid(), signal.SIGKILL))
        self.assertEqual((job["status"], tries), ("pass", 2))

    def test_a_hold_of_the_clip_is_not_tried_again(self):
        self.assertEqual(self.limited(lambda n: {"job": {"status": "hold", "fault": None}})[1], 1)

    def test_a_lasting_fault_is_kept(self):
        job, tries = self.limited(lambda n: {"job": {"status": "hold", "fault": "CUDA error"}})
        self.assertEqual((job["fault"], tries), ("CUDA error", 3))

    def test_an_old_approval_ends_when_the_job_starts(self):
        job = self.dir / "job"
        job.mkdir()
        for name in ("subtitles.ass", "job.json"):
            (job / name).write_text('{"status": "pass", "engine": "v2"}')
        with patch.object(E, "_phone_run", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            E.run(self.clip, job)
        self.assertFalse((job / "job.json").exists())

    def test_only_a_job_folder_is_replaced(self):
        with self.assertRaises(ValueError):
            E.run(self.clip, self.dir)                  # the video's own folder
        other = self.dir / "other"
        other.mkdir()
        (other / "notes.txt").write_text("mine")
        (other / "subtitles.ass").write_text("not enough to prove ownership")
        (other / "job.json").write_text('{"engine":"v2"}')
        with self.assertRaises(ValueError):
            E.run(self.clip, other)
        self.assertTrue((other / "notes.txt").exists() and self.clip.exists())

    def test_overlapping_generations_are_rejected(self):
        out = self.dir / "job"
        with E.exclusive(out), self.assertRaises(BlockingIOError):
            E.run(self.clip, out)
        with E.exclusive(out), self.assertRaises(BlockingIOError):
            R.render(out, out / "render.mp4")

    def test_generation_after_a_killed_render(self):
        out = self.dir / "job"
        out.mkdir()
        (out / "job.json").write_text('{"engine":"v2","status":"pass"}')
        for name in (".render.part-999999999-1.mp4", ".render.json.999999999"):
            (out / name).touch()
        self.assertIsNone(self.job(self.clip, return_value=({"status": "not_recited", "words": []}, None, .04))["fault"])
        self.assertEqual(len(list(out.iterdir())), 5)

    def test_sound_a_day_after_the_picture(self):
        with patch.object(E.A, "audio_offset", return_value=86400.0):
            job = self.job(self.clip)
        self.assertEqual((job["status"], job["fault"]), ("hold", None))


class RenderTest(Case):
    def setUp(self):
        super().setUp()
        self.out = self.dir / "job" / "render.mp4"
        (self.dir / "job").mkdir()
        self.approve("0:00:01.00")

    def approve(self, end):
        card = R.P.Card("1:1", 0, 0, [], "بِسْمِ", "In the name", False, end=R._ass_seconds(end))
        ass = R.P.to_ass([card])
        (self.dir / "job/subtitles.ass").write_text(ass)
        (self.dir / "job/job.json").write_text(json.dumps({
            "status": "pass", "input": str(self.clip), "sha256": E._sha256(self.clip),
            "subtitlesSha256": E.hashlib.sha256(ass.encode()).hexdigest()}))

    def files(self):
        return sorted(p.name for p in self.out.parent.iterdir())

    def test_a_good_render_gets_the_name(self):
        for name in (".render.part-999999999-1.mp4", ".render.part-backup.mp4"):
            (self.out.parent / name).write_bytes(b"left by a killed render, and someone's own file")
        self.assertEqual(R.render(self.out.parent, self.out, preview=True)["status"], "pass")
        self.assertEqual(self.files(), [".render.part-backup.mp4", "job.json", "render.json", "render.mp4", "subtitles.ass"])

    def test_the_picture_rises_from_black_and_sinks_to_black(self):
        import video_edges as V
        n = V.total_frames(1.01)
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=white:s=16x16:r=30:d=1.01",
                                       "-filter_complex", V.picture(1.01, (16, 16), "[0:v]", "[v]", live=False),
                                       "-map", "[v]", "-pix_fmt", "gray", "-f", "rawvideo", "-"])
        levels = list(raw[::256])
        self.assertEqual((len(levels), levels[0], levels[-1]), (n, 0, 0))
        top = levels.index(max(levels))
        self.assertGreater(levels[top], 240)
        self.assertTrue(all(b >= a - 1 for a, b in zip(levels[:top], levels[1:top + 1])))
        self.assertTrue(all(b <= a + 1 for a, b in zip(levels[top:], levels[top + 1:])))
        self.assertEqual((V.START, V.RISE / V.FPS, V.END, V.FALL / V.FPS), (0.2, 0.5, 2.2, 1.9))
        self.assertGreater(levels[15], 240)
        self.assertLess(max(abs(b - a) for a, b in zip(levels, levels[1:16])), 29)
        self.assertLess(max(abs(b - a) for a, b in zip(levels[15:], levels[16:])), 12)

    def test_titles_move_with_the_sound_and_never_fade_during_it(self):
        import video_edges as V
        row = r"Dialogue: 1,0:00:0{},0:00:0{},Arabic,,0,0,916,,{{\fade(255,0,255,0,200,{},{})}}x"
        out = V.shift_titles("\n".join([row.format("0.00", "4.20", 4000, 4200), row.format("4.00", "8.00", 3750, 4000)]))
        first, last = out.splitlines()
        self.assertIn("0:00:00.00,0:00:04.40", first)            # whole at 0.20, when the sound starts
        self.assertIn(r"\fade(255,0,255,0,200,4200,4400)", first)
        self.assertIn("0:00:04.20,0:00:08.70", last)             # whole until 8.20, when the sound ends
        self.assertIn(r"\fade(255,0,255,0,200,4000,4500)", last)

    def test_a_picture_that_ends_early_holds_its_last_frame(self):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=108x192:r=30:d=1.8",
                        "-f", "lavfi", "-i", "sine=d=2", str(self.clip)], check=True)
        self.approve("0:00:02.00")
        report = R.render(self.out.parent, self.out, preview=True)
        self.assertEqual(report["problems"], [])

    def test_an_interrupted_render_leaves_nothing(self):
        (self.out.parent / "render.json").write_text('{"status": "pass"}')
        real = subprocess.run

        def hang(cmd, **kw):
            if cmd[0] == "ffmpeg" and cmd[-1] != "-":
                Path(cmd[-1]).write_bytes(b"half a video")
                raise subprocess.TimeoutExpired(cmd, kw["timeout"])
            return real(cmd, **kw)
        with patch.object(R.subprocess, "run", side_effect=hang), self.assertRaises(subprocess.TimeoutExpired):
            R.render(self.out.parent, self.out)
        self.assertEqual(self.files(), ["job.json", "subtitles.ass"])

    def test_a_failed_check_is_not_published(self):
        bad = {"status": "fail", "problems": ["no audio stream"]}
        with patch.object(R, "_encode", side_effect=lambda s, a, out, p: out.write_bytes(b"x") and bad):
            self.assertEqual(R.render(self.out.parent, self.out)["status"], "fail")
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
