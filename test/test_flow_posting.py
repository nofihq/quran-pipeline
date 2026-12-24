"""Posting to three platforms: claims, covers and one platform never blocking another."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "flow"))
import browser  # noqa: E402
import db  # noqa: E402
import gc_flow  # noqa: E402
import media  # noqa: E402
import post_instagram  # noqa: E402
import post_tiktok  # noqa: E402
import post_youtube  # noqa: E402
import posting  # noqa: E402
import run  # noqa: E402

PLATFORMS = ["tiktok", "instagram", "youtube"]


class Posting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.con = db.connect(Path(self.tmp.name) / "t.sqlite3")
        self.addCleanup(self.con.close)
        self.cfg = json.loads(json.dumps(db.config()))
        self.cfg["publish"].update(enabled=True, platforms=PLATFORMS, slots={p: ["12:30"] for p in PLATFORMS}, schedule_days=0)
        now = datetime(2026, 12, 19, 12, 45, tzinfo=run.ZoneInfo(self.cfg["timezone"]))
        for p in (mock.patch.object(db, "config", return_value=self.cfg),
                  mock.patch.object(run, "datetime", wraps=datetime),
                  mock.patch.object(posting, "cover", return_value=Path("cover.jpg"))):
            started = p.start()
            self.addCleanup(p.stop)
            if p.attribute == "datetime":
                started.now.return_value = now

    def ready(self, key, created=0):
        path = Path(self.tmp.name) / f"{key}.mp4"
        path.write_bytes(b"original")
        self.con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at,done_at,sha256) VALUES(?,?,'[]',?,30,'c','ready',8,?,NULL,?)",
                         (key, key, str(path), created, media.sha256(path)))

    def publish(self, tiktok="posted", instagram="posted", youtube="posted"):
        def answer(value):
            return dict(side_effect=value) if isinstance(value, (list, Exception)) or callable(value) else dict(return_value={"state": value})
        with mock.patch.object(post_tiktok, "post", **answer(tiktok)) as t, \
                mock.patch.object(post_instagram, "post", **answer(instagram)) as i, \
                mock.patch.object(post_youtube, "post", **answer(youtube)) as y:
            run.step_publish(self.con)
        return t, i, y

    def states(self):
        return {(r[0], r[1]): r[2] for r in self.con.execute("SELECT render_id,platform,state FROM posts")}

    def test_videos_only_go_to_the_account_they_went_to_first(self):
        page = mock.MagicMock()
        with mock.patch.object(posting, "ACCOUNTS", Path(self.tmp.name) / "accounts.json"):
            for platform, url, html in (("youtube", "https://studio.youtube.com/channel/UC{}/videos/upload", ""),
                                        ("tiktok", "", '&quot;uniqueId&quot;:&quot;{}&quot;'),
                                        ("tiktok", "", '"webapp.app-context":{{"user":{{"uniqueId":"{}"}}}},"x":{{"uniqueId":"mine"}}'),
                                        ("instagram", "", '"xdt_viewer":{{"user":{{"id":"1","username":"{}"')):
                self.cfg["tiktok_self"] = "mine"
                for who, right in (("mine", True), ("mine", True), ("other", False)):
                    page.url, page.content.return_value = url.format(who), html.format(who)
                    if right:
                        posting.own_account(page, platform)
                    else:
                        self.assertRaises(posting.Challenge, posting.own_account, page, platform)
            page.content.return_value = '"webapp.app-context":{"user":{}},"webapp.user-detail":{"user":{"uniqueId":"other"}}'
            posting.own_account(page, "tiktok")                         # that is whose page it is, not who is signed in
            self.assertEqual(posting.signed_in_as(page, "tiktok"), set())
            page.url = "https://www.youtube.com/upload"
            posting.own_account(page, "youtube")                        # a list may be read there
            self.assertRaisesRegex(RuntimeError, "which account", posting.own_account, page, "youtube", must=True)      # but nothing is uploaded
            page.content.return_value = '"uniqueId":"mine","uniqueId":"other"'
            self.assertRaisesRegex(RuntimeError, "which account", posting.own_account, page, "tiktok", must=True)

    def test_a_video_without_a_record_is_removed_later(self):
        self.ready("a")
        folder = Path(self.tmp.name) / "ready"
        folder.mkdir()
        import os
        for name, age in (("lost.mp4", 90000), ("new.mp4", 10)):
            (folder / name).write_bytes(b"x")
            os.utime(folder / name, (gc_flow.time.time() - age,) * 2)
        with mock.patch.object(db, "DATA", Path(self.tmp.name)):
            gc_flow.collect(self.con)
        self.assertEqual([p.name for p in folder.iterdir()], ["new.mp4"])

    def test_every_platform_gets_the_video_with_a_cover_then_it_is_finished(self):
        self.ready("a")
        for post in self.publish():
            self.assertEqual(post.call_args.kwargs["cover"], Path("cover.jpg"))
            self.assertFalse(post.call_args.kwargs["dry_run"])
        self.assertEqual(self.con.execute("SELECT state FROM renders").fetchone()[0], "posted")

    def test_a_claimed_video_gives_its_slot_to_the_next(self):
        self.ready("a", 1)
        self.ready("b", 2)
        self.publish(youtube=[{"state": "claimed"}, {"state": "posted"}])
        got = self.states()
        self.assertEqual((got["a", "youtube"], got["b", "youtube"]), ("claimed", "posted"))
        self.assertEqual(self.con.execute("SELECT state FROM renders WHERE render_id='a'").fetchone()[0], "posted")

    def test_claims_in_a_row_stop_after_three_uploads_per_slot(self):
        for n in range(6):
            self.ready(f"r{n}", n)
        self.assertEqual(self.publish(youtube="claimed")[2].call_count, 3)
        self.assertEqual(self.publish(youtube="claimed")[2].call_count, 0)

    def test_a_failed_replacement_does_not_reopen_the_slot_for_three_more(self):
        for n in range(8):
            self.ready(f"r{n}", n)
        self.assertEqual(self.publish(youtube=[{"state": "claimed"}, {"state": "claimed"}, OSError("x")])[2].call_count, 3)
        self.assertEqual(self.publish(youtube="claimed")[2].call_count, 1)
        self.assertEqual(self.publish(youtube="claimed")[2].call_count, 0)

    def cut_off(self, before, at=None):
        """Power lost while TikTok was posting `cut`."""
        self.ready("cut", 1)
        self.con.execute("INSERT INTO posts(render_id,platform,state,listed_before,slot_at,clicked_at) VALUES('cut','tiktok','pending',?,1,?)",
                         (before, at or time.time()))

    def with_list(self, count):
        with mock.patch.object(browser, "session"), mock.patch.object(posting, "own_account"), \
                mock.patch.object(posting, "online", return_value=True), mock.patch.object(posting, "listed", return_value=7), \
                mock.patch.object(posting, "found", side_effect=[count] if count is not None else RuntimeError("unreadable")):
            return self.publish()[0].call_count

    def test_a_post_cut_off_before_the_final_click_is_made_again(self):
        self.cut_off(None)
        self.assertEqual(self.with_list(""), 1)
        self.assertEqual(self.states()["cut", "tiktok"], "posted")

    def test_a_post_cut_off_after_the_final_click_is_settled_by_the_accounts_list(self):
        self.cut_off(7)
        for count in (None, ""):                            # unreadable, or not there yet: wait, keep the file, post nothing
            self.assertEqual(self.with_list(count), 0)
            self.assertEqual(self.states()["cut", "tiktok"], "needs_user")
        with mock.patch.object(db, "DATA", Path(self.tmp.name)), mock.patch.object(db, "ROOT", Path(self.tmp.name)):
            gc_flow.collect(self.con)
        self.assertTrue((Path(self.tmp.name) / "cut.mp4").exists())
        self.assertEqual(self.with_list("posted"), 0)
        self.assertEqual(self.states()["cut", "tiktok"], "posted")

    def ahead(self, when, tiktok={"state": "scheduled"}, found="", **cfg):  # noqa: B006
        """One run at `when` (day, hour) with only TikTok and scheduling on. Returns the calls of its publisher."""
        self.cfg["publish"].update({"platforms": ["tiktok"], "slots": {"tiktok": ["12:30", "18:30"]}, "schedule_days": 2, **cfg})
        now = datetime(2026, 12, *when, 45, tzinfo=run.ZoneInfo(self.cfg["timezone"]))
        run.datetime.now.return_value = now
        answer = {"side_effect": tiktok} if isinstance(tiktok, (list, Exception)) else {"return_value": tiktok}
        with mock.patch.object(run.time, "time", return_value=now.timestamp()), mock.patch.object(browser, "session"), \
                mock.patch.object(posting, "own_account"), mock.patch.object(posting, "online", return_value=True), \
                mock.patch.object(posting, "found", **{"side_effect" if callable(found) else "return_value": found}), \
                mock.patch.object(posting, "listed", return_value=0), mock.patch.object(post_tiktok, "post", **answer) as post:
            run.step_publish(self.con)
        return post.call_args_list

    def slots(self, state="scheduled"):
        tz = run.ZoneInfo(self.cfg["timezone"])
        return [f"{datetime.fromtimestamp(r[0], tz):%d %H:%M}" for r in
                self.con.execute("SELECT slot_at FROM posts WHERE state=? ORDER BY slot_at", (state,))]

    def test_the_coming_days_are_filled_one_video_per_run_and_a_few_a_day(self):
        for n in range(9):
            self.ready(f"v{n}", n)
        self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,posted_at) SELECT 'v0','tiktok','posted',?,?", (
            2 * (datetime(2026, 12, 19, 12, 31, tzinfo=run.ZoneInfo(self.cfg["timezone"])).timestamp(),)))
        for _ in range(6):
            calls = self.ahead((19, 12))
            self.assertLessEqual(len(calls), 1)
        self.assertEqual(self.slots(), ["19 18:30", "20 12:30", "20 18:30", "21 12:30"])
        self.con.execute("UPDATE posts SET clicked_at=? WHERE state='scheduled'", (datetime(2026, 12, 19, 17, tzinfo=run.ZoneInfo(self.cfg["timezone"])).timestamp(),))
        self.assertEqual(self.ahead((19, 18), found="posted", schedule_per_day=4), [])                 # the slot is taken, the day is full
        self.assertEqual(self.slots("posted"), ["19 12:31"])                                          # looked at a quarter of an hour later
        self.assertEqual(len(self.ahead((19, 19), found="posted", schedule_per_day=5)), 1)
        self.assertEqual((self.slots("posted"), self.slots()), (["19 12:31", "19 18:30"], ["20 12:30", "20 18:30", "21 12:30", "21 18:30"]))

    def test_a_broken_scheduler_leaves_the_slot_to_a_normal_post(self):
        self.ready("a")
        self.assertEqual(len(self.ahead((19, 10), RuntimeError("the page changed"))), 1)
        self.assertEqual([("at" in c.kwargs) for c in self.ahead((19, 12), {"state": "posted"})], [False])
        self.assertEqual(self.states()["a", "tiktok"], "posted")

    def test_a_failed_schedule_rests_and_never_stops_the_platform(self):
        for n in range(3):
            self.ready(f"v{n}", n)
        self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,posted_at) VALUES('v0','tiktok','posted',?,1)",
                         (datetime(2026, 12, 19, 12, 30, tzinfo=run.ZoneInfo(self.cfg["timezone"])).timestamp(),))
        for _ in range(run.GIVE_UP_AFTER + 1):
            self.assertLessEqual(len(self.ahead((19, 12), RuntimeError("x"))), 1)
            self.con.execute("UPDATE events SET at=at-7200 WHERE step LIKE 'schedule-failed%'")
        self.con.execute("UPDATE events SET at=at+7200 WHERE step LIKE 'schedule-failed%'")
        self.assertEqual(self.ahead((19, 13), RuntimeError("x")), [])                       # three in a row: a rest
        self.assertEqual(self.states()["v1", "tiktok"], "failed")

    def test_a_daily_upload_limit_rests_at_once_and_is_no_problem_for_days(self):
        import posting
        for n in range(3):
            self.ready(f"v{n}", n)
        limit = posting.Limit("YouTube's daily upload limit is reached")
        self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,posted_at) VALUES('v0','tiktok','posted',?,1)",
                         (datetime(2026, 12, 18, 18, 30, tzinfo=run.ZoneInfo(self.cfg["timezone"])).timestamp(),))
        self.assertEqual([len(self.ahead((19, hour), limit)) for hour in (9, 10, 11)], [1, 0, 0])      # the days ahead can wait
        self.assertEqual(["at" in c.kwargs for c in self.ahead((19, 12), limit)], [False])            # a slot that is due cannot
        for _ in range(run.GIVE_UP_AFTER + 1):
            self.ahead((19, 12), limit)
        self.assertNotIn("needs_user", self.states().values())
        self.con.execute("UPDATE posts SET slot_at=slot_at+7*86400, posted_at=NULL WHERE render_id='v0'")
        self.ahead((26, 12), limit)                                                         # off for a week, then a new limit
        self.assertNotIn("needs_user", self.states().values())
        for day in (27, 28):
            self.ahead((day, 12), limit)
        self.assertIn("needs_user", self.states().values())
        self.assertEqual(self.con.execute("SELECT step FROM events ORDER BY at DESC").fetchone()[0], "limit-tiktok")     # still resting

    def test_a_limit_with_uploads_in_between_is_never_a_problem(self):
        import posting
        self.ready("a")
        at = lambda day: datetime(2026, 12, day, 12, 45, tzinfo=run.ZoneInfo(self.cfg["timezone"])).timestamp()  # noqa: E731
        for day in (17, 18):
            self.con.execute("INSERT INTO events VALUES(?,'limit-tiktok','warn','x')", (at(day),))
        self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,clicked_at) VALUES('b','tiktok','unsure',?,?)", (at(17), at(17) + 60))
        self.ahead((19, 12), posting.Limit("limit"))
        self.assertEqual(self.states()["a", "tiktok"], "failed")

    def test_a_schedule_cut_off_after_the_click_is_settled_by_the_sites_list(self):
        for state, want in (("scheduled", "scheduled"), ("", "needs_user")):
            self.con.execute("DELETE FROM posts")
            self.ready("a") if want == "scheduled" else None
            at = datetime(2026, 12, 20, 18, 30, tzinfo=run.ZoneInfo(self.cfg["timezone"])).timestamp()
            self.con.execute("UPDATE renders SET state='ready'")
            self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,listed_before,clicked_at) VALUES('a','tiktok','pending',?,3,?)",
                             (at, at - 86400 + 60))
            self.assertEqual(self.ahead((19, 18), found=state), [])
            self.assertEqual(self.states()["a", "tiktok"], want)

    def test_scheduled_videos_that_never_went_public_stop_the_platform_only_together(self):
        base = datetime(2026, 12, 16, 12, 30, tzinfo=run.ZoneInfo(self.cfg["timezone"])).timestamp()
        for public, paused in (({"v2"}, False), (set(), True)):
            self.con.execute("DELETE FROM posts")
            self.con.execute("DELETE FROM renders")
            for n in range(3):
                self.ready(f"v{n}", n)
                self.con.execute("UPDATE renders SET caption=render_id")
                self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,clicked_at) VALUES(?,'tiktok','scheduled',?,1)", (f"v{n}", base + n * 86400))
            self.ahead((19, 12), found=lambda page, platform, caption, at, url: "posted" if caption in public else "")
            self.assertEqual({k[0]: v for k, v in self.states().items()}, {f"v{n}": "posted" if f"v{n}" in public else "unsure" for n in range(3)})
            self.assertEqual(posting.paused(self.con, "tiktok"), paused)

    def test_a_normal_post_is_not_sent_after_sleeping_through_its_slot(self):
        self.ready("a")
        def slept(video, caption, **options):
            with mock.patch.object(run.time, "time", return_value=time.time() + 6 * 3600):
                posting.sending(0)
            self.fail("sent")
        self.publish(tiktok=slept)
        self.assertEqual(self.states()["a", "tiktok"], "failed")

    def test_a_notification_opens_the_site_and_only_real_runs_show_one(self):
        with mock.patch.object(posting.subprocess, "run") as ran:
            posting.pause(self.con, "tiktok", "asked for a CAPTCHA")
            ran.assert_not_called()                                                        # tests and tools
            with mock.patch.object(posting, "popups", True):
                posting.tell(self.con, "tiktok", "asked for a CAPTCHA")
            self.assertEqual(ran.call_args.args[0][-3:], ["notice", "tiktok", "asked for a CAPTCHA"])
            for answer, clicked in (("default\n", True), ("open\n", True), ("", False)):
                ran.return_value.stdout = answer
                self.assertEqual(posting.notice("tiktok", "x"), clicked)
        with mock.patch.object(posting, "tell") as again:
            run.remind(self.con)
            again.assert_not_called()                                                      # not again the same day
        for key, at in (("never-sent", None), ("maybe-up", time.time()), ("looked-at", time.time() - 90000)):
            self.ready(key)
            self.con.execute("INSERT INTO posts(render_id,platform,state,clicked_at) VALUES(?,'tiktok','needs_user',?)", (key, at))
        run.reopened(self.con, "tiktok")
        self.assertFalse(posting.paused(self.con, "tiktok"))
        self.assertEqual(self.states(), {("never-sent", "tiktok"): "failed", ("maybe-up", "tiktok"): "needs_user", ("looked-at", "tiktok"): "needs_user"})

    def test_nobody_is_reminded_of_what_the_flow_settles_itself(self):
        self.ready("a")
        self.con.execute("INSERT INTO posts(render_id,platform,state,clicked_at,error) VALUES('a','tiktok','needs_user',?,'cut off')", (time.time() - 3600,))
        with mock.patch.object(posting, "tell") as tell:
            run.remind(self.con)
            self.con.execute("UPDATE posts SET clicked_at=?", (time.time() - 3 * 86400,))
            run.remind(self.con)                                       # a week off, and no internet yet
            tell.assert_not_called()
            for _ in range(3):
                db.log(self.con, run.UNSETTLED + "tiktok", "x", "warn")
            db.log(self.con, "remind", "instagram")                    # another platform's notice is no reason to wait
            run.remind(self.con)
            tell.assert_called_once_with(self.con, "tiktok", "cut off")

    def test_the_third_unclear_post_goes_on_once_the_user_has_looked(self):
        self.cut_off(7, time.time() - 3 * 86400)
        for n in range(2):
            self.con.execute("INSERT INTO posts(render_id,platform,state,posted_at) VALUES(?,'tiktok','unsure',?)", (f"u{n}", time.time() - (5 + n) * 86400))
        for _ in range(3):
            self.assertEqual(self.with_list(""), 0)
        self.assertEqual(run.needs_user(self.con), {"tiktok": "interrupted after the final click"})
        run.reopened(self.con, "tiktok")
        self.assertEqual(run.needs_user(self.con), {})
        self.with_list("")
        self.assertEqual(self.states()["cut", "tiktok"], "unsure")

    def test_scheduled_videos_missing_one_after_another_stop_the_platform(self):
        base = datetime(2026, 12, 16, 12, 30, tzinfo=run.ZoneInfo(self.cfg["timezone"])).timestamp()
        for n in range(3):
            self.ready(f"v{n}", n)
            self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,clicked_at) VALUES(?,'tiktok','scheduled',?,1)", (f"v{n}", base + n * 86400))
            self.assertFalse(posting.paused(self.con, "tiktok"))
            self.ahead((16 + n, 19), schedule_days=0)
        self.assertTrue(posting.paused(self.con, "tiktok"))

    def test_one_unreadable_video_does_not_hide_that_the_others_are_missing(self):
        base = datetime(2026, 12, 16, 12, 30, tzinfo=run.ZoneInfo(self.cfg["timezone"])).timestamp()
        for n in range(5):                                             # v4 is days ahead and was already given up
            self.ready(f"v{n}", n)
            self.con.execute("UPDATE renders SET caption=render_id")
            self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,clicked_at) VALUES(?,'tiktok',?,?,1)",
                             (f"v{n}", "unsure" if n == 4 else "scheduled", base + n * 86400))
        def look(page, platform, caption, at, url):
            if caption == "v0":
                raise RuntimeError("did not load")
            return ""
        self.ahead((18, 19), found=look, schedule_days=0)
        self.assertFalse(posting.paused(self.con, "tiktok"))           # two missing; the coming one does not count
        self.ahead((19, 19), found=look, schedule_days=0)
        self.assertTrue(posting.paused(self.con, "tiktok"))
        self.assertEqual({k[0]: v for k, v in self.states().items()}, {"v0": "scheduled", **{f"v{n}": "unsure" for n in range(1, 5)}})

    def test_a_video_not_known_yet_is_not_skipped_in_the_count(self):
        base = datetime(2026, 12, 15, 12, 30, tzinfo=run.ZoneInfo(self.cfg["timezone"])).timestamp()
        for n in range(4):
            self.ready(f"v{n}", n)
            self.con.execute("UPDATE renders SET caption=render_id")
            self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,clicked_at) VALUES(?,'tiktok','scheduled',?,1)", (f"v{n}", base + n * 86400))
        def look(page, platform, caption, at, url):
            if caption == "v2":
                raise RuntimeError("did not load")
            return ""
        self.ahead((18, 19), found=look, schedule_days=0)
        self.assertFalse(posting.paused(self.con, "tiktok"))
        self.ahead((18, 20), found=lambda page, platform, caption, at, url: "posted", schedule_days=0)
        self.assertFalse(posting.paused(self.con, "tiktok"))
        self.assertEqual(self.states()["v2", "tiktok"], "posted")

    def test_a_video_in_one_tab_counts_though_the_other_did_not_load(self):
        page, row = mock.MagicMock(), mock.MagicMock()
        row.evaluate.return_value, row.inner_text.return_value = "youtu.be/AbCdEfGhIjK", "Public"
        accounts = Path(self.tmp.name) / "accounts.json"
        accounts.write_text('{"youtube": "UCx"}')
        page.locator.return_value.inner_text.return_value = "Loading"
        with mock.patch.object(posting, "ACCOUNTS", accounts), mock.patch.object(posting, "_open"):
            page.locator.return_value.all.side_effect = [[], [row]]
            self.assertEqual(posting._youtube_row(page, "https://youtu.be/AbCdEfGhIjK"), "Public")
        with mock.patch.object(posting, "ACCOUNTS", accounts), mock.patch.object(posting, "_open", side_effect=[OSError("timeout"), None]):
            page.locator.return_value.all.side_effect = [[row]]
            self.assertEqual(posting._youtube_row(page, "https://youtu.be/AbCdEfGhIjK"), "Public")
        with mock.patch.object(posting, "ACCOUNTS", accounts), mock.patch.object(posting, "_open"):
            page.locator.return_value.all.side_effect = [[], []]
            self.assertRaisesRegex(RuntimeError, "did not load", posting._youtube_row, page, "https://youtu.be/AbCdEfGhIjK")

    def test_a_busy_chrome_is_no_look_at_the_list(self):
        self.cut_off(7, time.time() - 3 * 86400)
        with mock.patch.object(browser, "session", side_effect=TimeoutError("busy")) as opened, mock.patch.object(posting, "online", return_value=True):
            for _ in range(4):
                run._settle_unseen(self.con, "tiktok")
        self.assertEqual(opened.call_count, 4)
        self.assertEqual(run.needs_user(self.con), {})

    def test_a_late_post_keeps_the_next_one_away(self):
        self.ready("a")
        self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,posted_at) VALUES('b','tiktok','posted',?,?)", (time.time() - 9000, time.time() - 1200))
        with self.assertRaisesRegex(RuntimeError, "half an hour"):
            with mock.patch.object(posting, "awake"), mock.patch.object(posting, "cover"), \
                    mock.patch.object(post_tiktok, "post", side_effect=lambda *a, **k: posting.sending(0)):
                got = run._post(self.con, "tiktok", dict(self.con.execute("SELECT * FROM renders").fetchone()), datetime.now().astimezone(), False)
                raise RuntimeError(got["error"])
        self.assertIsNone(posting.right_time)

    def test_tiktoks_second_question_is_not_answered_too_late(self):
        page = mock.MagicMock()
        window = page.locator.return_value.last
        window.inner_text.return_value = "Your video is still being checked. Continue?"
        button = window.get_by_role.return_value
        button.count.return_value = 1
        with mock.patch.object(posting, "right_time", side_effect=RuntimeError("late")):
            self.assertRaises(RuntimeError, post_tiktok._still_checking, page, "Post now")
        button.click.assert_not_called()
        self.assertTrue(post_tiktok._still_checking(page, "Post now"))
        button.click.assert_called_once()

    def test_a_normal_post_keeps_away_from_a_scheduled_one(self):
        self.ready("a")
        self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at) VALUES('b','tiktok','scheduled',?)", (time.time() + 60,))
        self.publish(tiktok=lambda video, caption, **options: posting.sending(0) or {"state": "posted"})
        self.assertEqual(self.states()["a", "tiktok"], "failed")

    def test_a_backlog_nobody_can_confirm_is_cleared(self):
        for n in range(2 * self.cfg["buffer_ready_posts"] + 3):
            self.ready(f"v{n:02}", n)
            self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,posted_at) VALUES(?,'instagram','unsure',?,?)", (f"v{n:02}", *[time.time()] * 2))
        with mock.patch.object(db, "DATA", Path(self.tmp.name)), mock.patch.object(db, "ROOT", Path(self.tmp.name)):
            gc_flow.collect(self.con)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM renders WHERE state='ready'").fetchone()[0], 2 * self.cfg["buffer_ready_posts"])

    def test_a_time_that_passed_while_asleep_is_not_sent(self):
        self.assertRaises(RuntimeError, posting.sending, 0, None, posting.clock(time.time() + 600))
        with mock.patch.object(posting, "sent", False):
            posting.sending(0, None, posting.clock(time.time() + 3600))

    def test_what_the_sites_say_of_a_scheduled_video(self):
        at, caption = datetime(2027, 1, 2, 15, 0).astimezone(), "Surah Ya-Sin 36:1-7 | X\n\n#quran"
        page, row = mock.MagicMock(), "Surah Ya-Sin 36:1-7 | X #quran"
        def found(platform, text, now=(2026, 12, 30), alts=()):
            page.locator.return_value.inner_text.return_value = text
            page.locator.return_value.evaluate_all.return_value = list(alts)
            with mock.patch.object(posting, "_open"), mock.patch.object(posting, "_youtube_row", return_value=text), \
                    mock.patch.object(posting, "ACCOUNTS", Path(self.tmp.name) / "acc.json"), mock.patch.object(posting, "datetime", wraps=datetime) as d:
                posting.ACCOUNTS.write_text('{"instagram": "me"}')
                d.now.return_value = datetime(*now, 15, 5)
                return posting.found(page, platform, caption, at, "u")
        self.assertEqual(found("tiktok", f"Posts 1\n{row}\nJan 2, 3:00 PM (GMT-5) New York"), "scheduled")
        self.assertEqual(found("tiktok", f"Posts 1\n{row}\nJan 2, 2027, 3:00 PM (GMT-5) New York"), "scheduled")
        self.assertEqual(found("tiktok", f"Posts 1\n{row}\nJan 2, 8:00 PM (GMT-5) New York"), "")
        self.assertEqual(found("tiktok", f"Posts 1\n{row}\nJan 2, 3:00 PM (GMT+1) Paris"), "")
        self.assertEqual(found("tiktok", f"Posts 1\n{row}\nJan 2, 3:00 PM (GMT-5:30) Elsewhere"), "")
        for zone, minutes in (("(GMT-5", -300), ("(GMT-05:00", -300), ("(GMT+5:30", 330), ("-0330", -210), ("(GMT-3:30", -210), ("(GMT", 0), ("+0000", 0), ("(GMT+10", 600)):
            self.assertEqual(posting._offset(zone), minutes, zone)
        self.assertEqual(found("tiktok", f"Posts 2\n{row}\nJan 2, 3:01 PM\nEveryone", (2027, 1, 2)), "posted")
        self.assertEqual(found("tiktok", f"Posts 2\n{row}\nNov 2, 3:01 PM\nEveryone", (2027, 1, 2)), "")      # an older one of the same words
        self.assertRaises(RuntimeError, found, "tiktok", "Something went wrong")
        self.assertEqual(found("instagram", f"Weekly Schedule content Sat 2 {row} 3:00 PM"), "scheduled")
        self.assertEqual(found("instagram", "Weekly Schedule content Sat 2"), "")
        self.assertRaises(RuntimeError, found, "instagram", "Sorry, this page isn't available.")
        self.assertEqual(found("instagram", "2 posts\n85 followers", (2027, 1, 2), [caption]), "posted")
        self.assertEqual(found("instagram", "2 posts\n85 followers", (2027, 1, 2), ["other"]), "")
        for text, want in (("1:00\nScheduled\nJan 2, 2027\nScheduled", "scheduled"), ("Public\nJan 2, 2027\nPublished", "posted"), ("Draft", ""), ("", "")):
            self.assertEqual(found("youtube", text), want)

    def test_a_video_never_listed_is_left_out_after_a_day_and_not_sent_twice(self):
        self.cut_off(7, 1)
        self.ready("next", 2)
        with mock.patch.object(browser, "session"), mock.patch.object(posting, "own_account"), \
                mock.patch.object(posting, "online", return_value=True), mock.patch.object(posting, "found", return_value=""):
            self.assertEqual(self.publish()[0].call_args.args[0].name, "next.mp4")
            self.assertEqual(self.states()["cut", "tiktok"], "unsure")
            # a third one in a row means the list no longer tells: the user looks
            self.con.execute("UPDATE posts SET state='unsure' WHERE platform='tiktok'")
            self.ready("third", 3)
            self.con.execute("INSERT INTO posts(render_id,platform,state,listed_before,clicked_at) VALUES('third','tiktok','pending',7,1)")
            self.publish()
        self.assertEqual(self.states()["third", "tiktok"], "needs_user")

    def test_a_post_that_slept_into_the_next_slot_uses_that_one_up(self):
        self.ready("slept")
        self.ready("next", 1)
        now = run.datetime.now.return_value.timestamp()
        self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,posted_at) VALUES('slept','tiktok','posted',?,?)", (now - 2 * 86400, now))
        self.assertEqual(self.with_list("posted"), 0)

    def test_the_final_click_is_on_record_before_it_is_made(self):
        self.ready("a")

        def clicked(*a, **k):
            posting.sending(41, "https://youtube.com/shorts/AbCdEfGhIjK")
            raise KeyboardInterrupt                         # the power goes here
        with mock.patch.object(posting, "online", return_value=True), mock.patch.object(post_tiktok, "post", side_effect=clicked), \
                self.assertRaises(KeyboardInterrupt):
            run.step_publish(self.con, only=["tiktok"])
        self.assertEqual(tuple(self.con.execute("SELECT state, listed_before, remote_url FROM posts").fetchone()),
                         ("pending", 41, "https://youtube.com/shorts/AbCdEfGhIjK"))

    def test_claims_on_youtube_do_not_cost_the_others_a_video(self):
        """Ninety days, two slots a day, every tenth YouTube upload claimed: TikTok and Instagram get every video."""
        self.cfg["publish"]["slots"] = {p: ["12:30", "18:30"] for p in PLATFORMS}
        uploads, made = [0], [0]

        def youtube(*a, **k):
            uploads[0] += 1
            return {"state": "claimed" if uploads[0] % 10 == 0 else "posted"}
        with mock.patch.object(db, "DATA", Path(self.tmp.name) / "flow"), mock.patch.object(db, "ROOT", Path(self.tmp.name)), \
                mock.patch.object(posting, "online", return_value=True), mock.patch("time.time") as clock, \
                mock.patch.object(post_tiktok, "post", return_value={"state": "posted"}), \
                mock.patch.object(post_instagram, "post", return_value={"state": "posted"}), \
                mock.patch.object(post_youtube, "post", side_effect=youtube):
            for n in range(180):
                now = datetime(2027, 1, 1, 12 + 6 * (n % 2), 45, tzinfo=run.ZoneInfo(self.cfg["timezone"])) + run.timedelta(days=n // 2)
                run.datetime.now.return_value, clock.return_value = now, now.timestamp()
                for _ in range(run.videos_wanted(self.con, self.cfg)):
                    made[0] += 1
                    self.ready(f"v{made[0]:04}", now.timestamp() + made[0] / 1000)
                run.step_publish(self.con)
                gc_flow.collect(self.con)
        for p in ("tiktok", "instagram"):
            self.assertEqual(self.con.execute("SELECT COUNT(*) FROM posts WHERE platform=? AND state='posted'", (p,)).fetchone()[0], 180)
            self.assertEqual(self.con.execute("SELECT COUNT(*) FROM renders WHERE state<>'ready' AND render_id NOT IN "
                                              "(SELECT render_id FROM posts WHERE platform=?)", (p,)).fetchone()[0], 0)
        self.assertGreater(self.con.execute("SELECT COUNT(*) FROM posts WHERE platform='youtube' AND state='posted'").fetchone()[0], 160)

    def test_one_platform_waiting_does_not_stop_the_others(self):
        self.ready("a")
        self.publish(instagram=posting.NeedsUser("verify"))
        self.assertEqual(self.states(), {("a", "tiktok"): "posted", ("a", "instagram"): "needs_user",
                                         ("a", "youtube"): "posted"})
        # a full buffer counts what the emptiest platform has left, with a ceiling
        buffer = self.cfg["buffer_ready_posts"]
        self.assertEqual(run.videos_wanted(self.con, self.cfg), buffer)
        for n in range(4 * buffer):
            self.ready(f"x{n}")
        self.assertEqual(run.videos_wanted(self.con, self.cfg), 0)

    def test_a_video_one_platform_never_took_expires(self):
        self.ready("old", 1)
        self.ready("unposted", 1)
        self.con.execute("INSERT INTO posts(render_id,platform,state,posted_at) VALUES('old','tiktok','posted',1)")
        with mock.patch.object(db, "DATA", Path(self.tmp.name)), mock.patch.object(db, "ROOT", Path(self.tmp.name)):
            gc_flow.collect(self.con)
        states = dict(self.con.execute("SELECT render_id,state FROM renders").fetchall())
        self.assertEqual((states["old"], states["unposted"]), ("expired", "ready"))
        self.assertFalse((Path(self.tmp.name) / "old.mp4").exists())
        self.assertTrue((Path(self.tmp.name) / "unposted.mp4").exists())

    def test_a_video_only_kept_private_is_never_dropped(self):
        for n in range(20):
            self.ready(f"v{n}", n)
            self.con.execute("INSERT INTO posts(render_id,platform,state) VALUES(?,'youtube','claimed')", (f"v{n}",))
        with mock.patch.object(db, "DATA", Path(self.tmp.name)), mock.patch.object(db, "ROOT", Path(self.tmp.name)):
            gc_flow.collect(self.con)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM renders WHERE state='ready'").fetchone()[0], 20)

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
        now = gc_flow.time.time()
        for key, uses, days in (("old", 1, 90), ("ready", 1, 90), ("unused", 0, 90), ("new", 1, 5), ("old2", 1, 80), ("old3", 2, 70)):
            path = Path(self.tmp.name) / key
            path.write_bytes(b"x")
            self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,uses,bytes,created_at) "
                             "VALUES(?,?,'h',?,9,'{}',?,1,?)", (key, key, str(path), uses, now - days * 86400))
        self.con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at) "
                         "VALUES('r','a','[\"ready\"]','x',1,'','ready',1,1)")
        with mock.patch.object(db, "DATA", Path(self.tmp.name)), mock.patch.object(db, "ROOT", Path(self.tmp.name)):
            gc_flow.collect(self.con)
        self.assertEqual({r[0] for r in self.con.execute("SELECT bg_id FROM backgrounds")}, {"ready", "unused", "new"})
        self.assertFalse((Path(self.tmp.name) / "old").exists())


class YouTubeChecks(unittest.TestCase):
    def test_a_caption_the_page_mangles_is_typed_again_or_not_posted(self):
        page, editor = mock.MagicMock(), mock.MagicMock()
        text = "Surah X 1:1 | A\n\n#quran #\u0642\u0631\u0627\u0646"
        editor.inner_text.side_effect = ["Surah X 1:1 | A\n", text.replace("#quran", "\u200e#quran\u200b") + " "]
        posting.write(page, editor, text, escape=True)
        self.assertEqual(editor.inner_text.call_count, 2)
        editor.inner_text.side_effect = ["Surah X 1:1 | A"] * 3
        self.assertRaises(RuntimeError, posting.write, page, editor, text)

    def test_the_cover_is_a_clear_scene_not_a_bright_cross_fade(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        video, out = Path(tmp.name) / "v.mp4", Path(tmp.name) / "c.jpg"
        media.run(["-f", "lavfi", "-i", "color=c=0x505050:s=320x320:d=5,format=yuv420p", "-f", "lavfi", "-i",
                   "testsrc=s=320x320:d=5,format=yuv420p,eq=brightness=-0.3", "-filter_complex", "concat=n=2", str(video)])
        posting.cover(video, out, 10)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-vf", "format=gray", "-f", "rawvideo", "-"],
                             capture_output=True).stdout
        self.assertGreater(np.frombuffer(raw, np.uint8).std(), 20)

    def browser(self, module, page):
        ctx = mock.MagicMock()
        ctx.__enter__.return_value.new_page.return_value = page
        for p in (mock.patch.object(module.browser, "session", return_value=ctx), mock.patch.object(module.browser, "shot", return_value="s"),
                  mock.patch.object(module, "guard"), mock.patch.object(post_tiktok, "write"), mock.patch.object(post_tiktok, "_dismiss")):
            p.start()
            self.addCleanup(p.stop)

    def test_new_words_from_youtubes_check_are_not_a_claim(self):
        page = mock.MagicMock()
        page.locator.return_value.first.inner_text.return_value = "Checks complete. Something new."
        page.locator.return_value.inner_text.return_value = "T"
        page.locator.return_value.evaluate_all.return_value = ["https://youtube.com/shorts/AbCdEfGhIjK"]
        self.browser(post_youtube, page)
        with mock.patch.object(posting, "sent", False), self.assertRaises(posting.NeedsUser):
            post_youtube.post(Path("v.mp4"), "T\nT", dry_run=False, skip_claimed=True)
        self.assertNotIn("PUBLIC", str([c for c in page.mock_calls if "click" in str(c)]))

    def test_a_missing_audience_setting_stops_a_tiktok_post(self):
        page = mock.MagicMock()
        page.locator.return_value.first.count.return_value = 0
        self.assertRaises(RuntimeError, post_tiktok._set_visibility, page, "everyone")

    def test_only_a_plain_all_clear_counts_as_clear(self):
        self.assertIsNone(post_youtube.verdict("Upload complete ... Processing will begin shortly"))
        self.assertEqual(post_youtube.verdict("Checks complete. No issues found."), "clear")
        self.assertEqual(post_youtube.verdict("Checks complete. Claimed content found."), "claimed")
        self.assertEqual(post_youtube.verdict("Checks complete. Something new."), "unknown")
        for text in ("Copyright claim found.", "Copyright-protected content found.", "Copyrighted content found.", "Claimed content found."):
            self.assertEqual(post_youtube.verdict("Checks complete. " + text), "claimed", text)
        for text in ("Copyright check failed.", "Couldn't check for copyright claims.", "Copyright check unavailable.",
                     "Copyright claim check is unavailable.", "No copyright-protected content found."):
            self.assertEqual(post_youtube.verdict("Checks complete. " + text), "unknown", text)


if __name__ == "__main__":
    unittest.main()
