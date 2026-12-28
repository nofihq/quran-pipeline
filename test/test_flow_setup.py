"""Settings from two files, accounts listed by hand, stock backgrounds and the setup script.
The stock sites are played by recorded-shape answers here; no key or network is used."""
from __future__ import annotations

import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "flow"), str(ROOT / "scripts")]

import compose  # noqa: E402
import db  # noqa: E402
import intake  # noqa: E402
import run  # noqa: E402
import setup  # noqa: E402
import sort  # noqa: E402
import stock  # noqa: E402

PEXELS = {"videos": [
    {"id": 11, "url": "https://www.pexels.com/video/11/", "duration": 14, "user": {"name": "Ana #1 @x\nLee"},
     "video_files": [
         {"file_type": "video/mp4", "width": 2160, "height": 3840, "link": "https://videos.pexels.com/11-4k.mp4"},
         {"file_type": "video/mp4", "width": 1080, "height": 1920, "link": "https://videos.pexels.com/11-hd.mp4"},
         {"file_type": "video/mp4", "width": 540, "height": 960, "link": "https://videos.pexels.com/11-sd.mp4"},
         {"file_type": "application/x-mpegURL", "width": None, "height": None, "link": "https://videos.pexels.com/11.m3u8"}]},
    {"id": 12, "url": "https://www.pexels.com/video/12/", "duration": 2, "user": {"name": "Short"},
     "video_files": [{"file_type": "video/mp4", "width": 1080, "height": 1920, "link": "https://videos.pexels.com/12.mp4"}]},
    {"id": 13, "url": "https://www.pexels.com/video/13/", "duration": 20, "user": {"name": "Elsewhere"},
     "video_files": [{"file_type": "video/mp4", "width": 1080, "height": 1920, "link": "https://example.com/13.mp4"}]}]}
PIXABAY = {"hits": [
    {"id": 21, "pageURL": "https://pixabay.com/videos/id-21/", "duration": 12, "user": "wide",
     "videos": {"large": {"url": "", "width": 0, "height": 0},
                "medium": {"url": "https://cdn.pixabay.com/21.mp4", "width": 1920, "height": 1080}}},
    {"id": 22, "pageURL": "https://pixabay.com/videos/id-22/", "duration": 12, "user": "tall",
     "videos": {"medium": {"url": "https://cdn.pixabay.com/22.mp4", "width": 1080, "height": 1920}}}]}


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def patch(self, target, name, value):
        p = mock.patch.object(target, name, value)
        p.start()
        self.addCleanup(p.stop)


class Settings(Folder):
    def test_own_settings_change_only_what_they_name(self):
        self.patch(db, "LOCAL", self.dir / "flow.local.json")
        base = json.loads(db.CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(db.config(), base)
        db.LOCAL.write_text(json.dumps({"timezone": "Asia/Riyadh", "publish": {"platforms": ["youtube"]}}))
        got = db.config()
        self.assertEqual((got["timezone"], got["publish"]["platforms"]), ("Asia/Riyadh", ["youtube"]))
        self.assertEqual(got["publish"]["slots"], base["publish"]["slots"])
        db.LOCAL.write_text("{")
        with self.assertRaisesRegex(ValueError, "flow.local.json is not valid JSON"):
            db.config()

    def test_shipped_defaults_are_neutral_and_off(self):
        base = json.loads(db.CONFIG.read_text(encoding="utf-8"))
        self.assertEqual((base["tiktok_self"], base["timezone"]), ("", "UTC"))
        self.assertFalse(any((base["publish"]["enabled"], base["comments"]["enabled"], base["stock"]["pexels"],
                              base["stock"]["pixabay"])))
        shipped = json.loads((ROOT / "config" / "tracked_accounts.json").read_text(encoding="utf-8"))
        self.assertFalse(any(shipped.values()))

    def test_accounts_listed_by_hand_work_without_a_tiktok_name(self):
        self.patch(db, "LOCAL", self.dir / "flow.local.json")
        self.patch(intake, "ROOT", self.dir)
        db.LOCAL.write_text(json.dumps({"tiktok_self": ""}))
        con = db.connect(self.dir / "f.sqlite3")
        with mock.patch.object(intake, "sync_following") as sync:
            with self.assertRaisesRegex(RuntimeError, "no accounts to follow"):
                run.step_follow(con)
            (self.dir / "config").mkdir()
            (self.dir / "config" / "tracked_accounts.local.json").write_text(json.dumps(
                {"tiktok": [{"account": "one", "flow": True}, {"account": "two"}]}))
            run.step_follow(con)
            self.assertEqual([r[0] for r in con.execute("SELECT handle FROM accounts")], ["one"])
            sync.assert_not_called()
            db.LOCAL.write_text(json.dumps({"tiktok_self": "me"}))
            run.step_follow(con)
            sync.assert_called_once()


class Stock(Folder):
    def setUp(self):
        super().setUp()
        self.con = db.connect(self.dir / "f.sqlite3")
        self.patch(stock, "CACHE", self.dir / "cache")
        self.patch(intake, "DOWNLOADS", self.dir / "downloads")
        self.cfg = json.loads(db.CONFIG.read_text(encoding="utf-8"))
        self.patch(db, "config", lambda: self.cfg)
        self.patch(stock.reciter, "_env", lambda: {"PEXELS_API_KEY": "k-pex", "PIXABAY_API_KEY": "k-pix"})
        self.asked = []

    def web(self, request, timeout):
        self.asked.append(request)
        return io.BytesIO(json.dumps(PEXELS if "pexels" in request.full_url else PIXABAY).encode())

    def items(self):
        return [dict(r) for r in self.con.execute("SELECT * FROM items ORDER BY item_id")]

    def test_off_asks_nothing(self):
        with mock.patch("urllib.request.urlopen", self.web):
            self.assertEqual(stock.step(self.con), 0)
        self.assertEqual((self.asked, self.items(), self.con.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]),
                         ([], [], 0))

    def test_each_site_works_alone(self):
        for site, item, link in (("pexels", "pexels:11", "https://videos.pexels.com/11-hd.mp4"),
                                 ("pixabay", "pixabay:22", "https://cdn.pixabay.com/22.mp4")):
            self.asked.clear()
            self.cfg["stock"].update(pexels=site == "pexels", pixabay=site == "pixabay")
            with mock.patch("urllib.request.urlopen", self.web):
                self.assertEqual(stock.step(self.con, now=True), 1)
            self.assertTrue(all(site in r.full_url for r in self.asked))
            got = [i for i in self.items() if i["platform"] == site]
            self.assertEqual([(i["item_id"], i["media"], i["handle"], i["state"]) for i in got],
                             [(item, link, f"stock:{site}", "listed")])
        self.assertEqual({r["handle"]: r["active"] for r in self.con.execute("SELECT handle, active FROM accounts")},
                         {"stock:pexels": 0, "stock:pixabay": 1})

    def test_once_a_day_from_the_kept_answer_and_never_past_the_limit(self):
        self.cfg["stock"]["pexels"] = True
        with mock.patch("urllib.request.urlopen", self.web):
            stock.step(self.con)
            first = len(self.asked)
            stock.step(self.con)                     # the same day: not looked at again
            self.assertEqual(len(self.asked), first)
            stock.step(self.con, now=True)           # by hand: only pages not read today are asked for
            urls = [r.full_url for r in self.asked]
            self.assertEqual(len(urls), len(set(urls)))
            self.cfg["stock"]["keep_unused"] = 1     # one clip is already waiting
            with mock.patch.object(stock, "search") as search:
                self.assertEqual(stock.step(self.con, now=True), 0)
                search.assert_not_called()
            self.con.execute("DELETE FROM items")
            self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,judged,bytes,created_at) VALUES('b','i','stock:pexels','p',9,'{}',2,1,0)")
            with mock.patch.object(stock, "search", return_value=[]) as search:       # a clip that cannot be used is no stock
                stock.step(self.con, now=True)
                search.assert_called()

    def test_failures_are_logged_without_the_key(self):
        self.cfg["stock"]["pixabay"] = True
        def refuse(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many", {}, None)
        with mock.patch("urllib.request.urlopen", refuse):
            self.assertEqual(stock.step(self.con), 0)
        log = " ".join(r[0] for r in self.con.execute("SELECT message FROM events"))
        self.assertIn("request limit", log)
        self.assertNotIn("k-pix", log)
        with mock.patch.object(stock.reciter, "_env", dict):
            stock.step(self.con, now=True)
        self.assertIn("PIXABAY_API_KEY is not in .env",
                      " ".join(r[0] for r in self.con.execute("SELECT message FROM events")))

    def test_a_clip_becomes_a_silent_credited_background(self):
        self.cfg["stock"]["pexels"] = True
        with mock.patch("urllib.request.urlopen", self.web):
            stock.step(self.con)
        source = self.dir / "source.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "mandelbrot=s=270x480:r=30", "-f", "lavfi",
                        "-i", "sine", "-t", "7", "-c:v", "libx264", "-preset", "ultrafast", str(source)], check=True)
        item = self.items()[0]
        with mock.patch("urllib.request.urlopen", lambda r, timeout: source.open("rb")):
            path = intake.download(self.con, item)
        for name in ("WORK", "BACKGROUNDS"):
            self.patch(sort, name, self.dir / name)
        with mock.patch.object(sort.engine_call, "run") as engine:
            self.assertEqual(sort.sort_item(self.con, item, path)["kind"], "background")
            engine.assert_not_called()
        bg = self.con.execute("SELECT * FROM backgrounds").fetchone()
        self.assertEqual(bg["handle"], "stock:pexels")
        self.assertEqual(stock.credits(self.con, [bg["bg_id"], "own"]), "Background video: Ana 1 x Lee on Pexels")
        self.assertEqual(stock.credits(self.con, ["own"]), "")
        # It is offered to a recitation only while its site is on.
        self.con.execute("UPDATE backgrounds SET judged=1, vibe=?", (json.dumps({"embedding": [1.0, 0.0]}),))
        self.con.execute("INSERT INTO items(item_id,platform,handle,url,state,created_at,updated_at) "
                         "VALUES('tiktok:1','tiktok','r','u','sorted',0,0)")
        audio = {"audio_id": "a", "item_id": "tiktok:1", "own_picture": None, "own_judged": 0, "uses": 0,
                 "duration": 2.0, "vibe": None, "reciter": None}
        plan = lambda: compose.plan_picture(self.con, audio, self.cfg, mock.Mock(uniform=lambda a, b: 0))  # noqa: E731
        self.assertEqual(plan()["ids"], [bg["bg_id"]])
        self.cfg["stock"]["pexels"] = False
        stock.step(self.con)
        self.assertIsNone(plan())

    def test_captions_name_the_maker_only_when_there_is_one(self):
        audio = {"surah": 1, "ayah_from": 1, "ayah_to": 7, "reciter": None}
        plain, credited = compose.caption(audio), compose.caption(audio, "Background video: A on Pexels")
        self.assertEqual(credited.replace("Background video: A on Pexels\n\n", ""), plain)
        self.assertEqual(credited.split("\n")[0], plain.split("\n")[0])


class Rules(Folder):
    """docs/rules.md: the defaults keep the flow's own choices; a setting changes one rule."""

    def setUp(self):
        super().setUp()
        self.con = db.connect(self.dir / "f.sqlite3")
        self.cfg = json.loads(db.CONFIG.read_text(encoding="utf-8"))
        self.patch(db, "config", lambda: self.cfg)

    def test_defaults(self):
        c = self.cfg
        self.assertEqual((c["sorting"]["refuse_text_on_screen"], c["sorting"]["use_own_picture"],
                          c["library"]["skip_repeats"], c["reciter"]["by_voice"], c["publish"]["give_up_days"]),
                         (True, True, True, True, 14))

    def test_text_on_screen_is_refused_unless_allowed(self):
        clean, texted, unread = (mock.Mock(frames=f, has_text=t) for f, t in ((5, False), (5, True), (0, False)))
        self.assertEqual([sort._usable(x, self.cfg) for x in (clean, texted, unread, None)], [True, False, False, False])
        self.cfg["sorting"]["refuse_text_on_screen"] = False
        self.assertEqual([sort._usable(x, self.cfg) for x in (clean, texted, unread, None)], [True, True, False, False])

    def test_a_cover_with_text_follows_the_same_setting(self):
        import judge
        self.con.execute("INSERT INTO accounts(platform,handle,source,role,added_at) VALUES('tiktok','b','config','background',0)")
        with mock.patch.object(judge.intake, "fetch_covers", return_value={"u": Path("x")}), \
                mock.patch.object(judge, "_read"), mock.patch.object(judge.screen, "caption_on", return_value=True):
            for refuse, state in ((True, "skipped"), (False, "listed")):
                self.cfg["sorting"]["refuse_text_on_screen"] = refuse
                self.con.execute("INSERT OR REPLACE INTO items(item_id,platform,handle,url,state,created_at,updated_at) "
                                 "VALUES('tiktok:1','tiktok','b','u','listed',0,0)")
                judge.prescreen(self.con)
                self.assertEqual(self.con.execute("SELECT state FROM items").fetchone()[0], state)

    def test_repeats_are_skipped_unless_allowed(self):
        import repost
        for n in ("1", "2"):
            self.con.execute("INSERT INTO audio(audio_id,item_id,path,job_dir,duration,verses,surah,ayah_from,ayah_to,"
                             "reciter,bytes,created_at) VALUES(?,?,'p','j',9,'[\"1:1\"]',1,1,1,'R',1,?)", (n, n, int(n)))
        self.assertEqual(repost.tag_repeats(self.con), 1)
        self.cfg["library"]["skip_repeats"] = False
        self.assertEqual(repost.tag_repeats(self.con), 0)
        self.assertEqual(self.con.execute("SELECT COUNT(repeat_of) FROM audio").fetchone()[0], 0)

    def test_a_known_recording_skips_the_engine_unless_allowed(self):
        item = {"item_id": "tiktok:2", "url": "u"}
        self.con.execute("INSERT INTO items(item_id,platform,handle,url,state,created_at,updated_at) "
                         "VALUES('tiktok:2','tiktok','r','u','listed',0,0)")
        self.patch(sort, "WORK", self.dir / "work")
        with mock.patch.object(sort.media, "probe", return_value={"audio": True, "video": None, "duration": 9}), \
                mock.patch.object(sort.media, "library_audio"), mock.patch.object(sort.media, "sha256", return_value="x"), \
                mock.patch.object(sort.repost, "fingerprint"), mock.patch.object(sort.repost, "remember"), \
                mock.patch.object(sort.repost, "find", return_value=("tiktok:1", "recitation")), \
                mock.patch.object(sort, "_keep_audio", return_value=(["a"], [])), \
                mock.patch.object(sort.engine_call, "run", return_value={"status": "pass"}) as engine:
            sort.sort_item(self.con, item, self.dir / "x.mp4")
            engine.assert_not_called()
            self.cfg["library"]["skip_repeats"] = False
            sort.sort_item(self.con, item, self.dir / "x.mp4")
            engine.assert_called_once()

    def small_library(self, looks: dict, *backgrounds) -> tuple[str, list] | None:
        """(recitation, backgrounds) of the next video. A look is a direction in degrees; a
        background is (look, days since it was used)."""
        vibe = lambda deg: json.dumps({"embedding": [math.cos(math.radians(deg)), math.sin(math.radians(deg))]})  # noqa: E731
        for t in ("audio", "backgrounds", "items", "accounts"):
            self.con.execute(f"DELETE FROM {t}")
        self.con.execute("INSERT INTO accounts(platform,handle,source,role,added_at) VALUES('tiktok','r','config','recitation',0)")
        for n, (key, deg) in enumerate(looks.items()):
            self.con.execute("INSERT INTO items(item_id,platform,handle,url,state,created_at,updated_at) "
                             "VALUES(?,'tiktok','r','u','sorted',0,0)", (key,))
            self.con.execute("INSERT INTO audio(audio_id,item_id,path,job_dir,duration,verses,surah,ayah_from,ayah_to,bytes,"
                             "created_at,vibe) VALUES(?,?,'p','j',9,?,1,1,1,1,?,?)",
                             (key, key, json.dumps([f"{n + 1}:1"]), n, None if deg is None else vibe(deg)))
        clip = self.dir / "clip.mp4"
        clip.write_bytes(b"x")
        for n, (deg, rested) in enumerate(backgrounds):
            self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,bytes,created_at,judged,vibe,width,"
                             "height,last_used_at) VALUES(?,'x','r',?,60,'{}',1,1,1,?,1080,1920,?)",
                             (n, str(clip), vibe(deg), None if rested is None else time.time() - rested * 86400))
        with mock.patch.object(compose, "playable", side_effect=lambda path, seconds, title: seconds), \
                mock.patch.object(compose, "_make", side_effect=lambda con, audio, plan: (audio["audio_id"], plan["ids"])):
            return compose.make_one(self.con)

    def test_a_small_new_library_still_makes_videos(self):
        self.assertIsNone(self.small_library({"a": 0}))                                   # no background yet
        self.assertEqual(self.small_library({"a": None}, (0, None)), ("a", ["0"]))          # no look known yet
        self.assertEqual(self.small_library({"a": 0}, (80, None)), ("a", ["0"]))            # nothing fits

    def test_backgrounds_are_loosened_one_step_at_a_time(self):
        good, loose, poor = 10, 52, 80              # degrees from the recitation's look: 0.98, 0.62, 0.17
        self.assertEqual(self.small_library({"fits": 0, "newer": 90}, (good, None)), ("fits", ["0"]))
        self.assertEqual(self.small_library({"a": 0}, (good, 5), (loose, None)), ("a", ["1"]))
        self.assertEqual(self.small_library({"a": 0}, (loose, 5), (poor, None)), ("a", ["0"]))
        self.assertEqual(self.small_library({"a": 0}, (good, 3), (poor, 5)), ("a", ["1"]))
        self.assertIsNone(self.small_library({"a": 0}, (good, 3)))

    def test_a_short_rest_of_ones_own_is_never_made_longer(self):
        self.assertIsNone(self.small_library({"a": 0}, (80, 3)))
        self.cfg["library"]["background_cooldown_days"] = 2
        self.assertEqual(self.small_library({"a": 0}, (80, 3)), ("a", ["0"]))

    def test_names_by_voice_can_be_turned_off(self):
        with mock.patch("voice.fingerprint_missing"), mock.patch("voice.matcher") as matcher:
            self.cfg["reciter"]["by_voice"] = False
            run._name_reciters(self.con)
            matcher.assert_not_called()
            self.cfg["reciter"]["by_voice"] = True
            run._name_reciters(self.con)
            matcher.assert_called_once()

    def test_days_before_a_missing_platform_is_given_up(self):
        import gc_flow
        self.patch(db, "DATA", self.dir / "data")
        self.patch(db, "ROOT", self.dir)
        for days, state in ((3, "expired"), (30, "ready")):
            self.cfg["publish"]["give_up_days"] = days
            self.con.execute("INSERT OR REPLACE INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,"
                             "bytes,created_at) VALUES('R','A','[]',?,1,'','ready',1,?)",
                             (str(self.dir / "v.mp4"), time.time() - 10 * 86400))
            self.con.execute("INSERT OR REPLACE INTO posts(render_id,platform,state,posted_at) VALUES('R','tiktok','posted',?)",
                             (time.time() - 10 * 86400,))
            gc_flow.collect(self.con)
            self.assertEqual(self.con.execute("SELECT state FROM renders").fetchone()[0], state)


class Setup(Folder):
    def test_a_download_is_kept_only_with_the_right_checksum(self):
        data = b"model" * 1000
        want = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        served = self.dir / "served.bin"
        served.write_bytes(data)
        dst = self.dir / "m" / "model.bin"
        self.assertIsNone(setup.download(served.as_uri(), dst, want))
        self.assertEqual(dst.read_bytes(), data)
        dst.unlink()
        served.write_bytes(b"x" * len(data))
        self.assertIn("checksum is wrong", setup.download(served.as_uri(), dst, want))
        self.assertEqual(list(dst.parent.iterdir()), [])

    def test_a_run_without_the_models_sorts_nothing_and_says_why(self):
        con = db.connect(self.dir / "f.sqlite3")
        steps = {n: mock.DEFAULT for n in ("step_follow", "step_poll", "step_stock", "step_prescreen", "step_work",
                                           "step_judge", "step_reciters", "step_compose")}
        with mock.patch.multiple(run, models_missing=lambda: ["a/b"], **steps) as done, \
                mock.patch("posting.step_publish") as publish, mock.patch("gc_flow.collect"), mock.patch("traceback.print_exc"):
            run.tick(con)
        done["step_work"].assert_not_called()
        publish.assert_called_once()
        self.assertIn("scripts/setup.py", con.execute("SELECT message FROM events WHERE step='work'").fetchone()[0])

    def test_every_pinned_file_has_a_size_and_a_checksum(self):
        for model in [*setup.MANIFEST["models"], setup.MANIFEST["huggingface_cache"]]:
            for name, f in model["files"].items():
                self.assertTrue(f["bytes"] > 0 and len(f["sha256"]) == 64, name)


if __name__ == "__main__":
    unittest.main()
