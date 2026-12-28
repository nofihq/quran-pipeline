"""Posting through the services: nothing twice, nothing stuck for good, the user told only when needed."""
import contextlib
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "flow"))
import buffer_api  # noqa: E402
import db  # noqa: E402
import gc_flow  # noqa: E402
import media  # noqa: E402
import posting  # noqa: E402
import remote  # noqa: E402
import youtube_api  # noqa: E402

PLATFORMS = ["tiktok", "instagram", "youtube"]
COVER = posting.cover
PROBE = media.probe


class Service:
    """A stand-in for both services: what was given to it, and what is public."""

    def __init__(self, clock):
        self.clock, self.posts, self.fail, self.calls = clock, {}, lambda platform: None, 0

    def publish(self, platform, video, caption, at, cover_ms, sending, **options):
        self.calls += 1
        how = self.fail(platform)
        if how in ("offline", "limit"):
            raise remote.NotNow(how)
        if how == "key":
            raise remote.NeedsUser("the key is gone")
        if how == "refused":
            raise remote.Refused("this video is not wanted")
        sending(f"upload-{self.calls}")
        if how == "lost before":
            raise requests.ConnectionError("cut off")
        if how == "power":
            raise KeyboardInterrupt
        post_id = f"id-{self.calls}"
        self.posts[post_id] = {"platform": platform, "caption": caption, "at": at.timestamp() if at else self.clock(), "made": self.clock()}
        if how == "lost after":
            raise requests.ReadTimeout("no answer")
        if how == "power after":
            raise KeyboardInterrupt
        return post_id

    def blocked(self, ids):
        return []

    def state(self, post_id):
        p = self.posts.get(post_id)
        return ("gone", "") if not p else ("posted", "https://x/" + post_id) if p["at"] <= self.clock() else ("scheduled", "")

    def find(self, *asked):
        upload = asked[1] if asked[0] in PLATFORMS else asked[0]             # YouTube is asked with the upload and its size
        return upload.replace("upload", "id") if upload.replace("upload", "id") in self.posts else None


class Posting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.con = db.connect(self.dir / "t.sqlite3")
        self.addCleanup(self.con.close)
        self.cfg = json.loads(json.dumps(db.config()))
        self.cfg["timezone"] = "America/New_York"
        self.cfg["publish"].update(enabled=True, platforms=PLATFORMS, schedule_days=7, slots={
            "tiktok": ["15:00", "20:00"], "instagram": ["12:00", "18:00"], "youtube": ["16:00", "19:00"]})
        self.now = datetime(2026, 12, 19, 12, 5, tzinfo=posting.ZoneInfo("America/New_York")).timestamp()
        self.service = Service(lambda: self.now)
        self.made = 0

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.fromtimestamp(self.now, tz)
        for p in (mock.patch.object(db, "config", return_value=self.cfg), mock.patch("time.time", side_effect=lambda: self.now),
                  mock.patch.object(posting, "datetime", Clock), mock.patch.object(posting, "cover", return_value=5000),
                  mock.patch.object(posting, "awake"), mock.patch.object(posting, "online", return_value=True),
                  mock.patch.object(media, "probe", return_value={"video": (1080, 1920)}),
                  mock.patch.object(posting, "_api", return_value=self.service),
                  mock.patch.object(db, "DATA", self.dir / "flow"), mock.patch.object(db, "ROOT", self.dir), mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)

    def ready(self, n=1):
        for _ in range(n):
            self.made += 1
            key = f"v{self.made}"
            path = self.dir / f"{key}.mp4"
            path.write_bytes(b"original")
            self.con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at,sha256) VALUES(?,?,'[]',?,30,?,'ready',8,?,?)",
                             (key, key, str(path), f"caption {key}", self.now + self.made / 1000, media.sha256(path)))

    def run_until(self, seconds, step=1800):
        end = self.now + seconds
        while self.now < end:
            try:
                posting.step_publish(self.con)
            except KeyboardInterrupt:
                pass                                       # the power went; the next run starts from the database
            self.now += step

    def rows(self, where="1"):
        return [dict(r) for r in self.con.execute(f"SELECT * FROM posts WHERE {where} ORDER BY slot_at")]

    def twice(self):
        seen = [(p["platform"], p["caption"]) for p in self.service.posts.values()]
        return len(seen) - len(set(seen))

    def test_youtube_gets_a_landscape_video_upright(self):
        """YouTube makes no Short of a landscape file, so its feed would never show it."""
        self.ready()
        path = Path(self.con.execute("SELECT path FROM renders").fetchone()[0])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=white:s=1920x1080:d=1:r=30", "-f", "lavfi", "-i", "sine=d=1",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)
        self.con.execute("UPDATE renders SET bytes=?, sha256=?", (path.stat().st_size, media.sha256(path)))
        sent, probe = {}, PROBE

        def publish(platform, video, *a, **k):
            grey = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-frames:v", "1", "-vf", "format=gray", "-f", "rawvideo", "-"],
                                  capture_output=True, check=True).stdout
            sent[platform] = probe(video), video.stat().st_size, grey
            return Service.publish(self.service, platform, video, *a, **k)
        with mock.patch.object(media, "probe", side_effect=probe), mock.patch.object(self.service, "publish", side_effect=publish):
            posting.step_publish(self.con)
        self.assertEqual({p: s[0]["video"] for p, s in sent.items()}, {"tiktok": (1920, 1080), "instagram": (1920, 1080), "youtube": (1080, 1920)})
        self.assertTrue(sent["youtube"][0]["audio"])
        rows = [sent["youtube"][2][y * 1080 + 540] for y in (100, 960, 1820)]
        self.assertTrue(rows[0] < 20 and rows[1] > 200 and rows[2] < 20, rows)
        self.assertEqual(self.rows("platform='youtube'")[0]["sent_bytes"], sent["youtube"][1])
        self.assertEqual(list((self.dir / "flow" / "work").iterdir()), [])

    def test_a_blocked_youtube_video_gives_its_time_to_another(self):
        self.ready(3)
        posting.step_publish(self.con)
        first = self.rows(f"platform='youtube' AND state='scheduled' AND slot_at>{self.now}")[0]
        self.ready(1)
        with mock.patch.object(self.service, "blocked", side_effect=lambda ids: [i for i in ids if i == first["remote_id"]]):
            posting.step_publish(self.con)
        now = {r["render_id"]: (r["state"], r["slot_at"]) for r in self.rows("platform='youtube'")}
        self.assertEqual((now[first["render_id"]][0], now["v4"]), ("claimed", ("scheduled", first["slot_at"])))
        self.run_until(3 * 86400)
        states = {r["render_id"]: r["state"] for r in self.rows("platform='youtube'")}
        self.assertEqual(states, {k: "claimed" if k == first["render_id"] else "posted" for k in ("v1", "v2", "v3", "v4")})
        self.assertEqual({r["state"] for r in self.rows("platform='tiktok'")}, {"posted"})
        self.assertNotIn("youtube", posting.trouble(self.con))

    def test_a_claim_right_after_the_posting_time_is_noticed_and_the_sound_not_sent_again(self):
        self.cfg["publish"]["platforms"] = ["youtube", "tiktok"]
        self.ready(2)
        posting.step_publish(self.con)
        due = self.rows(f"platform='youtube' AND state='scheduled' AND slot_at>{self.now}")[0]
        self.now = due["slot_at"] + 900                                       # its time has passed: YouTube calls it public
        self.ready(1)
        self.con.execute("UPDATE renders SET backgrounds='[\"b\"]', duration=80, audio_id=(SELECT audio_id FROM renders WHERE render_id=?) WHERE render_id='v3'", (due["render_id"],))
        self.con.execute("INSERT INTO audio(audio_id,item_id,part,path,job_dir,duration,verses,surah,ayah_from,ayah_to,bytes,created_at,repeat_of) VALUES(?,'i',0,'p','j',80,'[]',1,1,1,1,0,NULL)", (due["render_id"],))
        self.ready(1)
        with mock.patch.object(self.service, "blocked", side_effect=lambda ids: [i for i in ids if i == due["remote_id"]]):
            posting.step_publish(self.con)
        state = {r["render_id"]: r["state"] for r in self.rows("platform='youtube'")}
        self.assertEqual((state[due["render_id"]], state["v3"], state["v4"]), ("claimed", "claimed", "scheduled"))
        self.assertIn(due["render_id"], {r["render_id"] for r in self.rows("platform='tiktok'")})
        # one that only YouTube is done with does not wait for the others for ever
        self.con.execute("DELETE FROM posts WHERE platform='tiktok'")
        self.con.execute("UPDATE renders SET state='ready'")
        self.con.execute("UPDATE posts SET state='claimed'")
        self.cfg["buffer_ready_posts"] = 1
        gc_flow.collect(self.con)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM renders WHERE state='ready'").fetchone()[0], 2)

    def test_blocked_videos_do_not_use_up_a_posting_time_for_ever(self):
        self.cfg["publish"].update(platforms=["youtube"], schedule_days=1)
        self.ready(12)
        self.con.execute("UPDATE renders SET duration=80 WHERE render_id NOT IN ('v9','v10')")
        posting.step_publish(self.con)
        slot = self.rows(f"state='scheduled' AND slot_at>{self.now}")[0]["slot_at"]
        self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at) VALUES('old','youtube','scheduled',?)", (slot + 9e6,))      # from before the API: no id
        with mock.patch.object(self.service, "blocked", side_effect=list):
            for _ in range(12):
                posting.step_publish(self.con)
        tried = [r["render_id"] for r in self.con.execute("SELECT render_id FROM posts WHERE slot_at=? ORDER BY clicked_at, rowid", (slot,))]
        self.assertEqual(len(tried), 3)
        self.assertEqual(tried[1], "v10")                                       # v9 made up for the time just missed: these two are short

    def test_only_a_real_block_rules_out_the_verses_around_it(self):
        self.cfg["publish"]["platforms"] = ["youtube"]
        self.ready(3)
        self.con.execute("UPDATE renders SET duration=80")
        for n, verses in enumerate((["1:1", "1:2", "1:3", "1:4"], ["1:3", "1:4", "1:5", "1:6"], ["1:5", "1:6", "1:7"]), 1):
            self.con.execute("INSERT INTO audio(audio_id,item_id,part,path,job_dir,duration,verses,reciter,surah,ayah_from,ayah_to,bytes,created_at) "
                             "VALUES(?,?,0,'p','j',80,?,'One Reciter',1,1,7,1,0)", (f"v{n}", f"i{n}", json.dumps(verses)))
        self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,remote_id) VALUES('v1','youtube','claimed',1,'gone')")
        posting.step_publish(self.con)
        self.assertEqual({r["render_id"]: r["state"] for r in self.rows()}, {"v1": "claimed", "v2": "claimed", "v3": "scheduled"})

    def test_a_closed_posting_time_does_not_close_the_one_before(self):
        self.cfg["publish"].update(platforms=["youtube"], schedule_days=1)
        self.ready(9)
        posting.step_publish(self.con)
        a, b = self.rows(f"state='scheduled' AND slot_at>{self.now}")[:2]                      # 16:00 and 19:00
        for r in ("x", "y"):
            self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at) VALUES(?,'youtube','claimed',?)", (r, b["slot_at"]))
        self.now = a["slot_at"] + 300
        with mock.patch.object(self.service, "blocked", side_effect=lambda ids: [i for i in ids if i in (a["remote_id"], b["remote_id"])]):
            posting.step_publish(self.con)
        self.assertEqual(len(self.rows(f"state='scheduled' AND slot_at={a['slot_at']}")), 1)
        self.assertEqual(len(self.rows(f"state<>'claimed' AND slot_at={b['slot_at']}")), 0)

    def test_a_claim_on_a_public_video_is_remembered(self):
        self.cfg["publish"]["platforms"] = ["youtube"]
        self.ready(2)
        self.run_until(2 * 86400)
        self.assertEqual({r["state"] for r in self.rows()}, {"posted"})
        first = self.rows()[0]
        self.ready(2)                                                          # both copies of the first one's recording, one of under a minute
        self.con.execute("UPDATE renders SET duration=80 WHERE render_id='v3'")
        self.con.execute("INSERT INTO audio(audio_id,item_id,part,path,job_dir,duration,verses,surah,ayah_from,ayah_to,bytes,created_at,repeat_of) VALUES(?,'i',1,'p','j',80,'[]',1,1,1,1,0,NULL)", (first["render_id"],))
        self.con.execute("INSERT INTO audio(audio_id,item_id,part,path,job_dir,duration,verses,surah,ayah_from,ayah_to,bytes,created_at,repeat_of) VALUES(?,'i',2,'p','j',30,'[]',1,1,1,1,0,?)", ("v4", first["render_id"]))
        self.con.execute("INSERT INTO audio(audio_id,item_id,part,path,job_dir,duration,verses,surah,ayah_from,ayah_to,bytes,created_at,repeat_of) VALUES('v3','i',0,'p','j',30,'[]',1,1,1,1,0,?)", (first["render_id"],))
        with mock.patch.object(self.service, "blocked", side_effect=lambda ids: [i for i in ids if i == first["remote_id"]]):
            posting.step_publish(self.con)
        self.assertEqual({r["render_id"]: r["state"] for r in self.rows()}, {"v1": "claimed", "v2": "posted", "v3": "claimed", "v4": "scheduled"})

    def test_a_video_that_cannot_be_made_upright_does_not_hold_up_youtube(self):
        self.ready(3)
        wide = lambda path: {"video": (1920, 1080) if path.name == "v1.mp4" else (1080, 1920)}  # noqa: E731
        with mock.patch.object(media, "probe", side_effect=wide), mock.patch.object(media, "upright", side_effect=RuntimeError("no space")):
            self.run_until(86400)
        self.assertEqual({r["render_id"]: r["state"] for r in self.rows("platform='youtube'")}, {"v1": "failed", "v2": "posted", "v3": "posted"})

    def test_the_coming_days_are_filled_and_become_public_by_themselves(self):
        self.ready(20)
        self.run_until(86400)
        self.assertTrue(all(sum(r["platform"] == p for r in self.rows("state<>'failed'")) >= 14 for p in PLATFORMS))
        times = [(r["platform"], r["slot_at"]) for r in self.rows()]
        self.assertEqual(len(times), len(set(times)))
        self.now += 8 * 86400                              # the computer was off for a week
        posting.step_publish(self.con)
        self.assertEqual({r["state"] for r in self.rows(f"slot_at<{self.now - 86400}")}, {"posted"})
        self.assertEqual(self.twice(), 0)

    def test_no_more_waiting_posts_than_the_free_plan_holds(self):
        self.ready(30)
        self.service.QUEUE = 10
        self.run_until(6 * 3600)
        self.assertEqual(len(self.rows(f"platform='tiktok' AND state='scheduled' AND slot_at>{self.now}")), 10)

    def test_a_missed_time_is_made_up_once_and_not_when_the_next_is_near(self):
        self.cfg["publish"].update(platforms=["tiktok"], schedule_days=0, slots={"tiktok": ["12:30", "20:00"]})
        self.ready(9)
        at = lambda day, hour, minute=0: datetime(2026, 12, day, hour, minute, tzinfo=posting.ZoneInfo("America/New_York")).timestamp()  # noqa: E731
        for day, hour, minute, made in ((19, 18, 30, 0), (20, 9, 0, 1), (20, 10, 0, 0), (20, 13, 0, 1), (27, 7, 0, 1), (27, 8, 0, 0)):
            self.now, before = at(day, hour, minute), self.service.calls
            posting.step_publish(self.con)
            self.assertEqual(self.service.calls - before, made, (day, hour))

    def test_an_answer_that_never_came_is_looked_up_and_never_sent_twice(self):
        for how, times in (("lost after", 1), ("power after", 1), ("lost before", 2), ("power", 2)):
            with self.subTest(how):
                self.con.execute("DELETE FROM posts")
                self.con.execute("DELETE FROM renders")
                self.con.execute("DELETE FROM events")
                self.service.posts.clear()
                self.service.calls = 0
                self.cfg["publish"].update(platforms=["instagram"], schedule_days=1)
                self.ready()
                self.service.fail = lambda platform, how=how: how if self.service.calls == 1 else None
                self.run_until(4 * 3600)
                self.assertEqual((self.service.calls, len(self.service.posts), self.rows()[0]["state"] in ("scheduled", "posted")), (times, 1, True))

    def test_one_platform_in_trouble_never_holds_up_the_others(self):
        self.service.fail = lambda platform: "limit" if platform == "youtube" else None
        for _ in range(6):
            self.ready(posting.videos_wanted(self.con, self.cfg))
            self.run_until(86400)
        self.assertGreaterEqual(len(self.rows("platform='tiktok' AND state='posted'")), 11)
        self.assertIn("youtube", posting.trouble(self.con))

    def test_a_limit_never_stops_a_platform_for_good_and_costs_no_video(self):
        self.ready(3)
        self.cfg["publish"]["platforms"] = ["youtube"]
        self.service.fail = lambda platform: "limit"
        self.run_until(5 * 86400)
        self.assertLess(self.service.calls, 30)            # it waits longer each time
        self.assertEqual({r["attempts"] for r in self.rows()}, {0})
        self.assertIn("youtube", posting.trouble(self.con))
        self.service.fail = lambda platform: None
        self.run_until(6.5 * 3600)
        self.assertEqual(len(self.rows("state IN ('scheduled','posted')")), 3)
        self.assertEqual(posting.trouble(self.con), {})

    def test_a_refused_video_goes_last_and_blocks_nothing(self):
        self.cfg["publish"]["platforms"] = ["tiktok"]
        self.ready(5)
        with mock.patch.object(self.service, "publish", side_effect=lambda platform, video, caption, *a, **k: (_ for _ in ()).throw(remote.Refused("no"))
                               if caption == "caption v1" else Service.publish(self.service, platform, video, caption, *a, **k)):
            self.run_until(86400)
        self.assertEqual(len(self.rows("state IN ('scheduled','posted')")), 4)
        self.assertGreaterEqual(self.rows("render_id='v1'")[0]["attempts"], 3)

    def test_the_user_is_told_at_once_about_a_key_and_only_once_a_day(self):
        self.ready(2)
        self.service.fail = lambda platform: "key"
        self.run_until(2 * 86400)
        self.assertEqual(set(posting.trouble(self.con)), {"buffer", "youtube"})
        with mock.patch.object(posting, "popups", False):
            for _ in range(3):
                posting.remind(self.con)
                self.now += 3600
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM events WHERE step='remind'").fetchone()[0], 2)
        self.service.fail = lambda platform: None
        posting.looked_at(self.con, "buffer")
        self.assertEqual(set(posting.trouble(self.con)), {"youtube"})
        posting.step_publish(self.con)
        self.assertTrue(self.rows("platform='tiktok' AND state='scheduled'"))

    def test_short_trouble_and_no_internet_are_nobodys_business(self):
        self.ready(2)
        self.service.fail = lambda platform: "offline"
        self.run_until(86400)
        self.assertEqual(posting.trouble(self.con), {})
        posting.online.return_value = False
        before = self.service.calls
        self.run_until(7 * 86400)
        self.assertEqual((posting.trouble(self.con), self.service.calls), ({}, before))

    def test_a_post_that_failed_or_was_removed_there_is_not_sent_again(self):
        self.cfg["publish"].update(platforms=["tiktok"], schedule_days=1)
        self.ready()
        posting.step_publish(self.con)
        for state, wanted in (("failed", "unsure"), ("gone", "unsure")):
            self.con.execute("UPDATE posts SET state='scheduled'")
            self.now += 86400
            with mock.patch.object(self.service, "state", return_value=(state, "why")):
                posting.step_publish(self.con)
            self.assertEqual((self.rows()[0]["state"], self.service.calls), (wanted, 1))

    def test_a_video_that_never_becomes_public_is_noticed(self):
        self.cfg["publish"].update(platforms=["youtube"], schedule_days=1)
        self.ready()
        with mock.patch.object(self.service, "state", return_value=("scheduled", "")):
            self.run_until(5 * 86400)
            self.assertIn("not public", posting.trouble(self.con)["youtube"])
            self.run_until(3 * 86400)                      # not asked about for ever
        self.assertEqual(self.rows()[0]["state"], "unsure")

    def test_two_days_without_a_new_video_are_noticed(self):
        self.run_until(1.5 * 86400)
        self.assertEqual(posting.trouble(self.con), {})
        self.run_until(86400)
        posting.looked_at(self.con, "youtube")             # another matter
        self.assertEqual(set(posting.trouble(self.con)), {"videos"})
        posting.looked_at(self.con, "videos")
        self.assertEqual(posting.trouble(self.con), {})

    def test_refused_videos_take_turns_and_do_not_count_as_stock(self):
        self.cfg["publish"]["platforms"] = ["tiktok"]
        self.ready(self.cfg["buffer_ready_posts"])
        self.service.fail = lambda platform: "refused"
        self.run_until(20 * 86400)
        tries = [r["attempts"] for r in self.rows()]
        self.assertLessEqual(max(tries) - min(tries), 1)
        self.assertGreater(posting.videos_wanted(self.con, self.cfg), 0)

    def test_refused_videos_never_fill_the_store_for_good(self):
        self.cfg["publish"]["platforms"] = ["tiktok"]
        self.service.fail = lambda platform: "refused"
        for _ in range(60):
            self.ready(posting.videos_wanted(self.con, self.cfg))
            self.run_until(86400)
            gc_flow.collect(self.con)
        self.service.fail = lambda platform: None
        for _ in range(3):
            self.ready(posting.videos_wanted(self.con, self.cfg))
            self.run_until(86400)
        self.assertGreaterEqual(len(self.rows("state IN ('scheduled','posted')")), 6)

    def test_uploads_found_again_count_as_having_worked(self):
        self.cfg["publish"]["platforms"] = ["youtube"]
        self.service.fail = lambda platform: "lost after"
        for _ in range(5):
            self.ready(3)
            self.run_until(86400)
        self.assertEqual((posting.trouble(self.con), self.twice()), ({}, 0))

    def test_a_service_that_never_answers_about_a_video_is_not_asked_for_ever(self):
        self.cfg["publish"].update(platforms=["tiktok"], schedule_days=1)
        self.ready()
        with mock.patch.object(self.service, "state", side_effect=RuntimeError("cannot say")):
            self.run_until(10 * 86400)
        self.assertEqual(self.rows()[0]["state"], "unsure")

    def test_a_notification_that_could_not_be_shown_is_tried_again(self):
        for code, left in ((1, 0), (0, 1)):
            db.log(self.con, "remind", "buffer")
            with mock.patch.object(subprocess, "run", return_value=mock.Mock(returncode=code, stdout="")):
                self.assertFalse(posting.notice(self.con, "buffer", "why"))
            self.assertEqual(self.con.execute("SELECT COUNT(*) FROM events WHERE step='remind'").fetchone()[0], left)

    def test_an_upload_nobody_can_tell_about_is_never_sent_again(self):
        self.cfg["publish"]["platforms"] = ["youtube"]
        self.ready()
        self.service.fail = lambda platform: "power after"
        with mock.patch.object(self.service, "find", side_effect=RuntimeError("cannot say")):
            self.run_until(9 * 86400)
        self.assertEqual((self.service.calls, self.rows()[0]["state"]), (1, "unsure"))

    def test_an_uploads_address_never_reaches_the_log(self):
        self.ready()
        made = []
        for e in (requests.ConnectionError("url: /upload?upload_id=SECRET"), RuntimeError("PUT /upload?x=1&upload_id=SECRET no"),
                  remote.Refused("at https://up.load/?id=SECRET, sorry")):
            self.con.execute("DELETE FROM events")
            with mock.patch.object(self.service, "publish", side_effect=e):
                made += posting.step_publish(self.con)
        self.assertIn("sorry", json.dumps(made))
        self.assertNotIn("SECRET", json.dumps([made, self.rows(), [tuple(r) for r in self.con.execute("SELECT * FROM events")]]))

    def test_damaged_missing_and_unreadable_files_are_passed_over(self):
        self.ready(4)
        (self.dir / "v1.mp4").write_bytes(b"modified")
        (self.dir / "v2.mp4").unlink()
        real = media.sha256
        with mock.patch.object(media, "sha256", side_effect=lambda p: (_ for _ in ()).throw(PermissionError()) if p.name == "v3.mp4" else real(p)):
            self.assertEqual(posting._next_video(self.con, "tiktok", datetime.fromtimestamp(self.now))["render_id"], "v4")

    def test_posting_off_does_nothing(self):
        self.ready()
        self.cfg["publish"]["enabled"] = False
        self.assertEqual((posting.step_publish(self.con), self.service.calls, posting.trouble(self.con)), ([], 0, {}))

    def test_half_a_year_of_every_kind_of_trouble(self):
        for seed in range(3):
            with self.subTest(seed):
                self.con.execute("DELETE FROM posts")
                self.con.execute("DELETE FROM renders")
                self.con.execute("DELETE FROM events")
                self.service.posts.clear()
                chance, start = random.Random(seed), self.now
                self.service.fail = lambda platform: chance.choice(["offline", "limit", "refused", "lost before", "lost after", "power", "power after"]) \
                    if chance.random() < 0.25 else None
                while self.now < start + 180 * 86400:
                    self.ready(posting.videos_wanted(self.con, self.cfg))
                    self.run_until(6 * 3600, 3600)
                    gc_flow.collect(self.con)
                    if chance.random() < 0.02:
                        self.now += chance.uniform(0.2, 6) * 86400           # the computer is off
                    self.assertLessEqual(self.con.execute("SELECT COUNT(*) FROM renders WHERE state='ready'").fetchone()[0], 4 * self.cfg["buffer_ready_posts"])
                self.assertEqual(self.twice(), 0)
                self.assertEqual(self.rows(f"state='pending' AND clicked_at<{self.now - 86400}"), [])
                for p in PLATFORMS:
                    n = len(self.rows(f"platform='{p}' AND state='posted'"))
                    self.assertGreater(n, 300, p)                            # of 360 posting times
                    times = [r["slot_at"] for r in self.rows(f"platform='{p}' AND state='posted'")]
                    self.assertEqual(len(times), len(set(times)), p)
                    times = sorted(x["at"] for x in self.service.posts.values() if x["platform"] == p)
                    self.assertGreaterEqual(min(b - a for a, b in zip(times, times[1:])), 1800, p)

    def test_a_video_without_a_record_is_removed_later(self):
        folder = db.DATA / "ready"
        folder.mkdir(parents=True)
        for name, age in (("lost.mp4", 90000), ("new.mp4", 10)):
            (folder / name).write_bytes(b"x")
            os.utime(folder / name, (self.now - age,) * 2)
        gc_flow.collect(self.con)
        self.assertEqual([p.name for p in folder.iterdir()], ["new.mp4"])

    def test_a_video_one_platform_never_took_expires(self):
        self.ready(2)
        self.con.execute("UPDATE renders SET created_at=1")
        self.con.execute("INSERT INTO posts(render_id,platform,state,posted_at) VALUES('v1','tiktok','posted',1)")
        gc_flow.collect(self.con)
        states = dict(self.con.execute("SELECT render_id,state FROM renders").fetchall())
        self.assertEqual((states["v1"], states["v2"]), ("expired", "ready"))
        self.assertFalse((self.dir / "v1.mp4").exists())
        self.assertTrue((self.dir / "v2.mp4").exists())

    def test_the_moving_picture_never_repeats_a_frame(self):
        import video_edges
        n = video_edges.total_frames(8)
        graph = video_edges.picture(8, (64, 64), "[0:v]", "[v]")
        raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=30:d=20,format=yuv420p,geq=lum='mod(N,2)*200':cb=128:cr=128",
                              "-filter_complex", graph, "-map", "[v]", "-r", "30", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                             capture_output=True).stdout
        level = np.frombuffer(raw, np.uint8).reshape(-1, 64 * 64).mean(1)
        self.assertEqual(len(level), n)
        self.assertTrue((np.abs(np.diff(level[60:n - 70])) > 50).all())

    def test_only_old_used_backgrounds_go_and_enough_are_kept(self):
        self.cfg["library"].update(background_keep_days=60, background_keep_at_least=3)
        now = self.now
        for key, uses, days in (("old", 1, 90), ("ready", 1, 90), ("unused", 0, 90), ("new", 1, 5), ("old2", 1, 80), ("old3", 2, 70)):
            path = self.dir / key
            path.write_bytes(b"x")
            self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,uses,bytes,created_at) "
                             "VALUES(?,?,'h',?,9,'{}',?,1,?)", (key, key, str(path), uses, now - days * 86400))
        self.con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at) "
                         "VALUES('r','a','[\"ready\"]','x',1,'','ready',1,1)")
        gc_flow.collect(self.con)
        self.assertEqual({r[0] for r in self.con.execute("SELECT bg_id FROM backgrounds")}, {"ready", "unused", "new"})
        self.assertFalse((self.dir / "old").exists())

    def test_the_cover_is_a_clear_scene_not_a_bright_cross_fade(self):
        video = self.dir / "v.mp4"
        media.run(["-f", "lavfi", "-i", "color=c=0x505050:s=320x320:d=5,format=yuv420p", "-f", "lavfi", "-i",
                   "testsrc=s=320x320:d=5,format=yuv420p,eq=brightness=-0.3", "-filter_complex", "concat=n=2", str(video)])
        self.assertGreater(COVER(video, 10), 5000)


class Answer:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self.body, self.headers, self.text = status, body, headers or {}, json.dumps(body)

    def json(self):
        if self.body is None:
            raise ValueError("no JSON")
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class Services(unittest.TestCase):
    """The two services' own answers, as their documentation gives them."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.video = Path(self.tmp.name) / "v.mp4"
        self.video.write_bytes(b"12345678")
        p = mock.patch.object(remote, "KEYS", Path(self.tmp.name) / "keys.json")
        p.start()
        self.addCleanup(p.stop)
        remote.save("buffer", {"key": "k", "org": "o", "accounts": {"tiktok": {"id": "s1", "name": "me"}}})
        remote.save("youtube", {"client_id": "i", "client_secret": "s", "refresh_token": "r", "accounts": {"youtube": {"id": "UC1", "name": "T"}}})
        self.sent = []
        self.at = datetime(2026, 12, 28, 15, 0, tzinfo=timezone(timedelta(hours=-5)))

    def account(self, **more):
        return {"id": "c1", "name": "me", "service": "tiktok", "serviceId": "s1", "type": "business", "isDisconnected": False, "isLocked": False, "isQueuePaused": False, **more}

    def buffer(self, made, account=None, upload=None, at=True):
        def post(url, **k):
            if url == buffer_api.UPLOADS:
                return upload or Answer(201, {"id": "a1", "status": "ready"})
            if "createPost" in k["json"]["query"]:
                self.asked = k["json"]["variables"]["input"]
                if isinstance(made, Exception):
                    raise made
                return made
            return Answer(body={"data": {"channels": [account or self.account()]}})
        with mock.patch.object(requests, "post", side_effect=post):
            return buffer_api.publish("tiktok", self.video, "words", self.at if at else None, 4000, self.sent.append)

    def test_keys_are_for_this_user_only(self):
        self.assertEqual(remote.KEYS.stat().st_mode & 0o777, 0o600)
        self.assertEqual(remote.keys("buffer")["key"], "k")
        with self.assertRaises(remote.NeedsUser):
            remote.keys("other")

    def test_buffer_gets_the_time_the_cover_and_the_right_account(self):
        ok = Answer(body={"data": {"createPost": {"__typename": "PostActionSuccess", "post": {"id": "p1"}}}})
        self.assertEqual(self.buffer(ok), "p1")
        self.assertEqual((self.asked["mode"], self.asked["dueAt"], self.asked["channelId"], self.asked["schedulingType"]),
                         ("customScheduled", "2026-12-28T20:00:00.000Z", "c1", "automatic"))
        self.assertEqual(self.asked["assets"], [{"video": {"id": "a1", "metadata": {"thumbnailOffset": 4000}}}])
        self.buffer(ok, at=False)
        self.assertEqual((self.asked["mode"], "dueAt" in self.asked), ("shareNow", False))
        for wrong in ({"serviceId": "s2"}, {"isDisconnected": True}, {"isQueuePaused": True}, {"isLocked": True}):
            self.sent.clear()
            with self.assertRaises(remote.NeedsUser):
                self.buffer(ok, self.account(**wrong))
            self.assertEqual(self.sent, [])

    def test_what_buffers_answers_mean(self):
        said = lambda kind: Answer(body={"data": {"createPost": {"__typename": kind, "message": "m"}}})  # noqa: E731
        for answer, kind in ((said("LimitReachedError"), remote.NotNow), (said("InvalidInputError"), remote.Refused),
                             (said("UnauthorizedError"), remote.NeedsUser), (Answer(401), remote.NeedsUser), (Answer(429), remote.NotNow)):
            with self.assertRaises(kind):
                self.buffer(answer)
        for unclear in (said("UnexpectedError"), Answer(502), Answer(200), requests.ReadTimeout(), Answer(body={"errors": [{"message": "x"}]})):
            self.sent.clear()
            with self.assertRaises(Exception) as e:
                self.buffer(unclear)
            self.assertNotIsInstance(e.exception, (remote.NotNow, remote.Refused, remote.NeedsUser))      # it may be out
            self.assertEqual(self.sent, ["a1"])
        for status, kind in ((403, remote.NeedsUser), (422, remote.Refused), (429, remote.NotNow), (500, remote.NotNow)):
            self.sent.clear()
            with self.assertRaises(kind):
                self.buffer(None, upload=Answer(status, {}))
            self.assertEqual(self.sent, [])

    def test_a_lost_buffer_post_is_found_by_its_file_whatever_its_words(self):
        def look(*posts, more=False):
            nodes = [{"node": {"id": i, "text": text, "assets": [{"id": a}]}} for i, text, a in posts]
            answers = [Answer(body={"data": {"channels": [self.account()]}}), Answer(body={"data": {"posts": {"edges": nodes, "pageInfo": {"hasNextPage": more}}}})]
            with mock.patch.object(requests, "post", side_effect=answers):
                return buffer_api.find("tiktok", "a1", "same words", 1e9, {"known"})
        self.assertEqual(look(("p1", "edited by hand", "a1")), "p1")
        self.assertIsNone(look(("known", "same words", "a0")))                 # another video with these words
        for unclear in ({"posts": [("p2", "same words", "a9")]}, {"posts": [], "more": True}):
            with self.assertRaises(RuntimeError):
                look(*unclear["posts"], more=unclear.get("more", False))

    def test_connecting_keeps_the_key_and_refuses_what_is_ambiguous(self):
        orgs = Answer(body={"data": {"account": {"organizations": [{"id": "o"}]}}})
        ask = lambda *found: [orgs, Answer(body={"data": {"channels": list(found)}})]  # noqa: E731
        with mock.patch.object(requests, "post", side_effect=ask(self.account(name="new"))):
            buffer_api.connect("")
        self.assertEqual((remote.keys("buffer")["key"], remote.keys("buffer")["accounts"]), ("k", {"tiktok": {"id": "s1", "name": "new"}}))
        for found in ((self.account(), self.account(serviceId="s2")), (), (self.account(serviceId="s2"),)):
            with mock.patch.object(requests, "post", side_effect=ask(*found)), self.assertRaises(remote.NeedsUser):
                buffer_api.connect("k2")
        self.assertEqual(remote.keys("buffer")["key"], "k")

    def test_what_became_of_a_buffer_post(self):
        for post, wanted in (({"status": "sent", "externalLink": "u", "error": None}, "posted"), ({"status": "scheduled"}, "scheduled"),
                             ({"status": "sending"}, "scheduled"), ({"status": "error", "error": {"message": "m"}}, "failed"), ({"status": "draft"}, "gone"), (None, "gone")):
            with mock.patch.object(requests, "post", return_value=Answer(body={"data": {"post": post}})):
                self.assertEqual(buffer_api.state("p1")[0], wanted)
        missing = Answer(body={"errors": [{"message": "no", "extensions": {"code": "NOT_FOUND"}}]})
        with mock.patch.object(requests, "post", return_value=missing):
            self.assertEqual(buffer_api.state("p1")[0], "gone")

    def youtube(self, start, end=None, at=True):
        def post(url, **k):
            if url == youtube_api.TOKEN:
                return Answer(body={"access_token": "t"})
            self.asked = k["json"]
            return start
        with mock.patch.object(requests, "post", side_effect=post), mock.patch.object(requests, "put", **(
                {"side_effect": end} if isinstance(end, Exception) else {"return_value": end})):
            return youtube_api.publish("youtube", self.video, "Ya-Sin | <X>\n\n#quran", self.at if at else None, 0, self.sent.append)

    def test_youtube_is_scheduled_private_and_goes_public_by_itself(self):
        there = Answer(headers={"Location": "https://upload/1"})
        self.assertEqual(self.youtube(there, Answer(body={"id": "vid"})), "vid")
        self.assertEqual(self.asked["status"], {"privacyStatus": "private", "publishAt": "2026-12-28T20:00:00Z", "selfDeclaredMadeForKids": False})
        self.assertEqual((self.asked["snippet"]["title"], self.asked["snippet"]["description"]), ("Ya-Sin | X", "#quran"))
        self.assertEqual(self.sent, ["https://upload/1"])
        self.youtube(there, Answer(body={"id": "vid"}), at=False)
        self.assertEqual(self.asked["status"]["privacyStatus"], "public")

    def test_what_youtubes_answers_mean(self):
        said = lambda status, why: Answer(status, {"error": {"message": "m", "errors": [{"reason": why}]}})  # noqa: E731
        for answer, kind in ((said(400, "uploadLimitExceeded"), remote.NotNow), (said(403, "quotaExceeded"), remote.NotNow), (said(503, "backendError"), remote.NotNow),
                             (said(403, "forbidden"), remote.NeedsUser), (said(401, "authError"), remote.NeedsUser), (said(400, "invalidTitle"), remote.Refused)):
            with self.assertRaises(kind):
                self.youtube(answer)
        self.assertEqual(self.sent, [])
        for unclear in (requests.ReadTimeout(), Answer(503, {})):
            with self.assertRaises(Exception) as e:
                self.youtube(Answer(headers={"Location": "u"}), unclear)
            self.assertNotIsInstance(e.exception, (remote.NotNow, remote.Refused, remote.NeedsUser))

    def test_what_became_of_a_youtube_video(self):
        claim = lambda n, how="blocked": {"id": n, "contentDetails": {"regionRestriction": {how: ["US"] * (240 if n == "all" else 2)}}}  # noqa: E731
        with mock.patch.object(youtube_api, "_token", return_value="t"), mock.patch.object(requests, "get", return_value=Answer(body={"items": [
                claim("all"), claim("two"), claim("few", "allowed"), {"id": "free", "contentDetails": {}}]})):
            self.assertEqual(youtube_api.blocked(["all", "two", "few", "free"]), ["all", "few"])
        for status, wanted in (({"privacyStatus": "public", "uploadStatus": "processed"}, "posted"), ({"privacyStatus": "public", "uploadStatus": "uploaded"}, "scheduled"), ({"privacyStatus": "private"}, "scheduled"),
                               ({"privacyStatus": "private", "uploadStatus": "rejected", "rejectionReason": "duplicate"}, "failed")):
            with mock.patch.object(youtube_api, "_token", return_value="t"), mock.patch.object(requests, "get", return_value=Answer(body={"items": [{"status": status}]})):
                self.assertEqual(youtube_api.state("vid")[0], wanted)
        for missing in (Answer(body={"items": []}), Answer(404)):
            with mock.patch.object(youtube_api, "_token", return_value="t"), mock.patch.object(requests, "get", return_value=missing):
                self.assertEqual(youtube_api.state("vid")[0], "gone")
        for answer, wanted in ((Answer(200, {"id": "vid"}), "vid"), (Answer(308), None)):
            with mock.patch.object(youtube_api, "_token", return_value="t"), mock.patch.object(requests, "put", return_value=answer):
                self.assertEqual(youtube_api.find("u", 8), wanted)
        with mock.patch.object(youtube_api, "_token", return_value="t"), mock.patch.object(requests, "put", side_effect=[Answer(s) for s in (404, 408, 400, 503)]):
            for _ in range(4):
                with self.assertRaises(RuntimeError):
                    youtube_api.find("u", 8)

    def test_google_sign_in_takes_only_its_own_answer_and_the_same_channel(self):
        def allow(page):                                   # what the browser does once the user has allowed it
            q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(page).query))
            def visit():  # noqa: E306
                for state in ("forged", q["state"]):
                    with contextlib.suppress(OSError):
                        urllib.request.urlopen(f"{q['redirect_uri']}/?code=c-{state == q['state']}&state={state}", timeout=5).close()
            threading.Thread(target=visit, daemon=True).start()
        def connect(channel, scope=youtube_api.SCOPES):  # noqa: E306
            token = Answer(body={"refresh_token": "new", "access_token": "t", "scope": scope})
            found = Answer(body={"items": [{"id": channel, "snippet": {"title": "T"}}]})
            with mock.patch("webbrowser.open", side_effect=allow), mock.patch("builtins.print"), mock.patch.object(requests, "get", return_value=found), \
                    mock.patch.object(requests, "post", return_value=token) as post:
                youtube_api.connect()
            return post.call_args.kwargs["data"]["code"]
        for wrong in (("UC2",), ("UC1", "one scope only")):
            with self.assertRaises(remote.NeedsUser):
                connect(*wrong)
        self.assertEqual(remote.keys("youtube")["refresh_token"], "r")
        self.assertEqual(connect("UC1"), "c-True")
        self.assertEqual(remote.keys("youtube")["refresh_token"], "new")

    def test_an_ended_google_access_is_the_users_business(self):
        with mock.patch.object(requests, "post", return_value=Answer(400, {"error": "invalid_grant"})), self.assertRaises(remote.NeedsUser):
            youtube_api._token()


if __name__ == "__main__":
    unittest.main()
