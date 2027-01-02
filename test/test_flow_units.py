"""Unit checks for the unattended flow (scripts/flow). Run with:

  .venv-flow/bin/python -B -m unittest discover -s test -p 'test_flow_*.py'
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "flow"))

import db  # noqa: E402
import reciter  # noqa: E402
import run  # noqa: E402
import sort  # noqa: E402


class MainPassage(unittest.TestCase):
    def test_named_after_the_surah_with_most_words(self):
        card = lambda key, a, b: dict(verseKey=key, firstWord=a, lastWord=b)
        self.assertEqual(sort.main_passage([card("96:19", 3, 4), card("97:1", 0, 4), card("97:2", 0, 4)]), (97, 1, 2))
        self.assertEqual(sort.main_passage([card("1:7", 0, 8), card("19:1", 0, 0), card("19:2", 0, 8)]), (19, 1, 2))
        self.assertEqual(sort.main_passage([card("formula:takbir", 0, 1), card("2:255", 0, 5)]), (2, 255, 255))


class ReciterText(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.learned = mock.patch.object(reciter, "LEARNED", Path(self.tmp.name) / "learned.json")
        self.learned.start()
        reciter.catalog.cache_clear()

    def tearDown(self):
        self.learned.stop()
        reciter.catalog.cache_clear()
        self.tmp.cleanup()

    def test_catalog_name_in_caption(self):
        self.assertEqual(reciter.from_caption("Surah Maryam 19:77-88 | Yasser Al-Dosari #quran", ["19:77"])[0],
                         "Yasser Al-Dosari")

    def test_arabic_name_with_diacritics(self):
        self.assertEqual(reciter.find_names("تلاوة الشيخ سُعُودُ الشُّرَيْم"), {"Saud Al Shuraim"})

    def test_a_title_case_field_that_is_no_name_is_not_learned(self):
        for field in ("Nature Sounds", "Ocean Waves", "Studio Version", "Juz Amma", "Golden Hour", "Pure Serenity", "Life In Paris",
                      "Al Ikhlas", "Laylat Al-Qadr", "Ashab Al Kahf", "Bani Al Isra", "الحمد لله", "صوت المطر", "سورة الإخلاص"):
            self.assertIsNone(reciter.from_caption(f"Surah Al Ikhlas 112:1-4 | {field}", ["112:1"])[0], field)
        for name in ("Rashid Al Arkani", "Anas Al Miman", "Ahmad Salih Rajab", "Abdul Hamid Al Qaryou", "Anas al Imadi"):
            self.assertEqual(reciter.from_caption(f"Surah Al Ikhlas 112:1-4 | {name}", ["112:1"])[0], name)

    def test_lone_first_name_is_not_a_reciter(self):
        for text in ("Abdullah", "Rayan", "omar", "my brother Muhammad recites", "Islam is beautiful"):
            self.assertEqual(reciter.find_names(text), set(), text)

    def test_hashtags_written_as_one_word(self):
        self.assertEqual(reciter.find_names("#ماهرالمعيقلي #quran"), {"Maher Al Muaiqly"})
        self.assertEqual(reciter.find_names("#محمد_اللحيدان"), {"Muhammad Al Luhaidan"})
        self.assertEqual(reciter.find_names("#yasser_al_dosari1980"), {"Yasser Al-Dosari"})

    def test_words_that_name_others_do_not_count(self):
        for text in ("Remember Idris in the Book", "Whoever is an enemy to Jibreel", "and Ayyub when he called",
                     "Mossad #freepalestine", "رسول امين", "الدوسري"):
            self.assertEqual(reciter.find_names(text), set(), text)

    def test_shared_surname_and_article_spelling(self):
        self.assertEqual(reciter.find_names("reciter Mahdi al Shishani"), {"Mahdi Ash Shishani"})
        self.assertEqual(reciter.find_names("Shishani"), set())
        self.assertEqual(reciter.find_names("Maher Al-Mu'aiqly"), {"Maher Al Muaiqly"})

    def test_named_surah_field_and_junk_fields(self):
        with mock.patch.object(reciter, "learn"):
            self.assertEqual(reciter.from_caption("Surah Ali Imran 1-6 / Rashid Al Arkani / #quran", ["3:2"])[0],
                             "Rashid Al Arkani")
            self.assertIsNone(reciter.from_caption("Surah Ali Imran 1-6 / Rashid Al Arkani /", ["4:2"])[0])
            for junk in ("beautiful recitation", "Beautiful Recitation", "part 2", "listen till the end",
                         "تلاوة خاشعة", "So which of the favors"):
                self.assertIsNone(reciter.from_caption(f"Surah Yunus 10:36-39 | {junk} #quran", ["10:36"])[0], junk)

    def test_close_spelling_maps_to_catalog(self):
        self.assertEqual(reciter.close_catalog_name("Umar Sildinskiey"), "Umar Sildinsky")
        self.assertEqual(reciter.close_catalog_name("Yousef Al-Soqier"), "Youssef Al Soqier")
        self.assertIsNone(reciter.close_catalog_name("Abdullah Al Mousa"))

    def test_two_names_give_none(self):
        name, why = reciter.from_caption("Sheikh Shuraim and Sheikh Yasser Al Dosari", ["48:29"])
        self.assertIsNone(name)
        self.assertIn("several", why)

    def test_structured_unknown_name_needs_matching_passage(self):
        cap = "Surah At-Tawbah 9:31-33 | Abu Zaid Al-Testi #quran"
        self.assertEqual(reciter.from_caption(cap, ["9:31", "9:32"])[0], "Abu Zaid Al-Testi")
        reciter.catalog.cache_clear()
        name, why = reciter.from_caption("Surah Yusuf 12:4 | Someone Else", ["9:31"])
        self.assertIsNone(name)
        self.assertIn("disagrees", why)

    def test_a_denied_or_compared_name_and_plain_words_name_nobody(self):
        for text in ("Not Maher Al Muaiqly", "sounds like Sheikh Maher Al Muaiqly", "Surah Yunus 10:36 | Daily Reminder",
                     "Surah Yunus 10:36 | not Maher Al Muaiqly"):
            with mock.patch.object(reciter, "learn") as learn:
                self.assertIsNone(reciter.from_caption(text, ["10:36"])[0], text)
            learn.assert_not_called()
        self.assertTrue(reciter.from_caption("Do not skip | Maher Al Muaiqly", ["10:36"])[0])

    def test_structured_field_that_is_a_handle_is_not_a_name(self):
        self.assertIsNone(reciter.from_caption("Surah Al-Furqan 25:68-70 | @ismail | aboud", ["25:68"])[0])

    def test_comments_need_two_commenters_and_no_rival(self):
        one = [{"text": "Maher Al Muaiqly ❤️", "author": "a"}]
        self.assertIsNone(reciter.from_comments(one)[0])
        two = one + [{"text": "ماهر المعيقلي", "author": "b"}]
        self.assertEqual(reciter.from_comments(two)[0], "Maher Al Muaiqly")
        rival = two + [{"text": "this is Yasser Al Dosari", "author": "c"}]
        self.assertIsNone(reciter.from_comments(rival)[0])

    def test_questions_and_repeat_commenters_do_not_vote(self):
        c = [{"text": "is this Maher Al Muaiqly?", "author": "a"}, {"text": "Maher Al Muaiqly", "author": "b"},
             {"text": "Maher Al Muaiqly again", "author": "b"}]
        self.assertIsNone(reciter.from_comments(c)[0])

    def test_uploader_answer_counts(self):
        c = [{"text": "Reciter is Yasser Al Dosari", "author": "x", "is_uploader": True}]
        self.assertEqual(reciter.from_comments(c)[0], "Yasser Al-Dosari")


class HashtagOnlyNames(unittest.TestCase):
    """A name found only in hashtags stands unless the comments name someone else."""
    audio = {"verses": json.dumps(["10:36"])}
    item = {"caption": "words || meaning #محمد_اللحيدان #quran", "url": "u"}
    cfg = {"comments": {"enabled": True}}

    def _resolve(self, comments):
        with mock.patch.object(reciter, "fetch_comments", return_value=comments), \
             mock.patch.object(reciter, "comments_today_left", return_value=5), \
             mock.patch.object(db, "config", return_value=self.cfg):
            return reciter.resolve(None, self.audio, self.item, None)[0]

    def test_kept_when_comments_agree_or_say_nothing(self):
        self.assertEqual(self._resolve([{"text": "beautiful"}]), "Muhammad Al Luhaidan")
        self.assertEqual(self._resolve([]), "Muhammad Al Luhaidan")

    def test_dropped_when_comments_name_another(self):
        self.assertIsNone(self._resolve([{"text": "this is Yasser al Dosari not luhaidan"}]))


class CommentVotes(unittest.TestCase):
    """Comments that compare, deny, wish, ask or describe an imitation never vote."""

    def c(self, text, who):
        return {"text": text, "author": who}

    def test_hedged_comments_do_not_vote(self):
        hedged = ["sounds like sudais", "not sudais", "sudais is better", "who is this? sudais", "more sudais pls",
                  "مو السديس", "يشبه السديس", "ياليت السديس", "محاكاة الشيخ علي جابر", "تقليد الشيخ علي جابر",
                  "imitation of ali jaber"]
        for i, t in enumerate(hedged):
            self.assertIsNone(reciter.from_comments([self.c(t, "a"), self.c(t, "b"), self.c(t, "c")])[0], t)

    def test_two_plain_statements_name_the_reciter(self):
        name, _ = reciter.from_comments([self.c("أبو هاجر العراقي الحنجرة الذهبية", "a"),
                                         self.c("أبو هاجر العراقي فك الله أسره", "b")])
        self.assertEqual(name, "Abu Hajar Al-Iraqi")

    def test_one_commenter_repeating_is_one_vote(self):
        self.assertIsNone(reciter.from_comments([self.c("sheikh Shuraim", "a"), self.c("sheikh Shuraim", "a")])[0])

    def test_rival_blocks_a_thin_majority(self):
        votes = [self.c("sheikh Shuraim", "a"), self.c("sheikh Shuraim", "b"), self.c("Yasser Al Dosari", "c")]
        self.assertIsNone(reciter.from_comments(votes)[0])


class CommentRationing(unittest.TestCase):
    """Comments are spread over the month: once today's share is used, unnamed audio waits a day."""

    def _con(self, used_today, used_month):
        con = sqlite3.connect(":memory:")
        con.row_factory = sqlite3.Row
        con.execute("CREATE TABLE usage (month TEXT, provider TEXT, used INTEGER, PRIMARY KEY(month, provider))")
        import time
        con.execute("INSERT INTO usage VALUES(?, 'rapidapi-comments-day', ?)", (time.strftime("%Y-%m-%d"), used_today))
        con.execute("INSERT INTO usage VALUES(?, 'rapidapi-comments', ?)", (time.strftime("%Y-%m"), used_month))
        return con

    def _resolve(self, con, caption):
        cfg = {"comments": {"enabled": True, "monthly_cap": 30}}
        with mock.patch.object(db, "config", return_value=cfg), \
             mock.patch.object(reciter, "fetch_comments", side_effect=AssertionError("no fetch expected")):
            return reciter.resolve(con, {"verses": json.dumps(["10:36"])}, {"caption": caption, "url": "u"}, None)

    def test_deferred_when_todays_share_is_used(self):
        self.assertEqual(self._resolve(self._con(1, 5), "no name here"), (None, reciter.DEFERRED))

    def test_caption_names_need_no_comments(self):
        self.assertEqual(self._resolve(self._con(1, 5), "Surah Yunus by Maher Al Muaiqly")[0], "Maher Al Muaiqly")

    def test_month_used_up_posts_without_name(self):
        name, why = self._resolve(self._con(0, 30), "no name here")
        self.assertIsNone(name)
        self.assertIn("budget used", why)


class IntakeEvidence(unittest.TestCase):
    def test_low_similarity_with_a_confirmed_run_goes_to_review(self):
        result = dict(status="hold", issues=["unexplained speech"], similarity=.18, job={})
        self.assertTrue(sort.engine_call.no_recitation(result))
        result["job"]["reviewWordRun"] = 4
        self.assertFalse(sort.engine_call.no_recitation(result))
        self.assertEqual(result["status"], "hold")

    def test_a_song_on_a_scenery_account_is_not_a_held_recitation(self):
        no = sort.engine_call.no_recitation
        song = dict(status="hold", issues=["words not proven"], similarity=.70, job={})
        self.assertTrue(no(song, scenery=True))
        self.assertFalse(no(song))                                      # a recitation account's is kept
        self.assertFalse(no({**song, "similarity": .80}, scenery=True))
        self.assertFalse(no({**song, "status": "pass"}, scenery=True))  # a pass always counts


class Splitting(unittest.TestCase):
    LIB = {"post_max_seconds": 170, "part_min_seconds": 25, "part_target_seconds": 75}

    def test_short_post_is_one_piece(self):
        self.assertEqual(sort.split_points([], 90, self.LIB), [(0.0, None)])

    def test_long_post_cuts_only_after_complete_ayahs(self):
        cards, t = [], 0.0
        for i in range(30):          # 30 cards of 9 s, an ayah ends every third card, 1 s gaps
            cards.append({"start": t, "end": t + 8, "showAyahMarker": i % 3 == 2, "partialTail": False})
            t += 9
        spans = sort.split_points(cards, t, self.LIB)
        self.assertTrue(spans)
        self.assertEqual(spans[-1][1], t)
        self.assertEqual([a for a, b in spans[1:]], [b for a, b in spans[:-1]])
        ends = {c["end"] + 0.5 for c in cards[:-1] if c["showAyahMarker"]} | {t}
        for a, b in spans:
            self.assertIn(b, ends)
            self.assertLessEqual(b - a, 170.2)
            self.assertGreaterEqual(b - a, 25)

    def test_gapless_cards_use_speech_and_keep_the_last_ayah(self):
        cards = [{"start": t, "end": t + 60, "speechStart": t + .2, "speechEnd": t + 59.8,
                  "showAyahMarker": True} for t in (0, 60, 120, 180)]
        self.assertEqual(sort.split_points(cards, 195, self.LIB), [(0, 60), (60, 120), (120, 195)])
        for c in cards:
            c["speechEnd"] = c["end"]
            c["speechStart"] = c["start"]
        self.assertEqual(sort.split_points(cards, 195, self.LIB), [])

    def test_no_ayah_end_gives_nothing(self):
        cards = [{"start": i * 9, "end": i * 9 + 8, "showAyahMarker": False} for i in range(30)]
        self.assertEqual(sort.split_points(cards, 270, self.LIB), [])

    def test_reverberant_handoff_requires_clear_words_and_intact_ayahs(self):
        cards = [dict(verseKey=k, firstWord=0, lastWord=0, start=t, end=t+90, speechStart=t,
                      speechEnd=t+90, showAyahMarker=True) for k, t in (("1:1", 0), ("1:2", 90))]
        words = [dict(key=c["verseKey"], word=0, start=c["start"], end=c["end"]-.3,
                      confidence=.95, coverage=1.) for c in cards]
        self.assertEqual(sort.split_points(cards, 180, self.LIB, words), [(0, 90), (90, 180)])
        for change in (dict(end=89.95), dict(cut="tail"), dict(confidence=.4), dict(coverage=.3), dict(word=2)):
            self.assertEqual(sort.split_points(cards, 180, self.LIB, [words[0] | change, words[1]]), [])
        strong = [w | {"confidence": .99} for w in words]
        strong[0]["end"] = 89.89
        self.assertTrue(sort.split_points(cards, 180, self.LIB, strong))
        strong[0]["coverage"] = .9
        self.assertFalse(sort.split_points(cards, 180, self.LIB, strong))
        child = dict(status="pass", words=[words[0] | {"cut": "tail"}], cards=cards[:1])
        self.assertFalse(sort._part_matches(child, cards[:1], False, True))
        self.assertTrue(sort._part_matches(child, cards[:1], False, False))

    def test_dont_break_a_multi_ayah_restart(self):
        cards = [dict(verseKey=k, firstWord=0, lastWord=0, start=50*t, end=50*t+49, showAyahMarker=True)
                 for t, k in enumerate(("1:1", "1:2", "1:1", "1:2"))]
        words = [dict(key=c["verseKey"], word=0, coverage=1.) for c in cards]
        self.assertEqual(sort.split_points(cards, 200, self.LIB, words), [])

    def test_retry_disputed_split_only_with_an_exact_merged_pass(self):
        cards = [dict(verseKey=str(i), firstWord=0, lastWord=0, speechStart=i*60, showAyahMarker=True)
                 for i in range(3)]
        def passed(*indices):
            return dict(status="pass", issues=[], cards=[cards[i] for i in indices],
                        words=[dict(key=str(i), word=0, coverage=1.) for i in indices])
        with mock.patch.object(sort.media, "extract_audio"), mock.patch.object(
                sort.engine_call, "run", side_effect=[passed(0), passed(1, 1), passed(2), passed(0, 1)]):
            checked = sort._check_parts(Path("test.opus"), passed(0, 1, 2), [(0, 60), (60, 120), (120, 180)], 170)
        self.assertEqual([(p.start, p.end, p.problem) for p in checked], [(0, 120, None), (120, 180, None)])


class Slots(unittest.TestCase):
    CFG = {"timezone": "America/New_York", "publish": {"slots": {"tiktok": ["12:30", "20:30"]}}}

    def test_latest_due_slot_first(self):
        import posting
        now = datetime(2026, 12, 19, 21, 0, tzinfo=ZoneInfo("America/New_York"))
        slots = posting.due_slots(self.CFG, now, "tiktok")
        self.assertEqual((slots[0].hour, slots[0].minute), (20, 30))

    def ready(self, con, tmp, key="r1"):
        import media
        path = Path(tmp) / f"{key}.mp4"
        path.write_bytes(b"original")
        con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at,done_at,sha256) VALUES(?,?,'[]',?,30,'c','ready',8,0,NULL,?)",
                    (key, key, str(path), media.sha256(path)))
        return path


class Pictures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _clip(self, name: str, vf: str, seconds: int = 6) -> Path:
        out = self.dir / name
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"testsrc2=size=540x960:rate=30:duration={seconds}", "-vf", vf, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(out)], check=True)
        return out

    def test_burned_text_is_found(self):
        import screen
        # testsrc2 draws a frame counter, so the plain picture is a moving gradient instead
        scene = "geq=lum='60+50*sin(2*PI*(Y/H+T/6))+30*cos(2*PI*X/W)':cb=120:cr=140"
        texted = self._clip("text.mp4", scene + ",drawtext=text='there will be no fear on them':fontcolor=white"
                                                ":fontsize=34:x=(w-tw)/2:y=h*0.62")
        self.assertTrue(screen.look(texted, strict=True).has_text)

    def test_a_montage_is_seen_and_a_flicker_is_not(self):
        import media
        # five pictures of 0.8 s, over and over, starting and ending in the middle of one
        clip = self._clip("montage.mp4", "geq=lum='128+100*sin(6.28*(X/W*(1+mod(floor((T+0.601)/0.8),5))+Y/H*mod(floor((T+0.601)/0.8)*2,5)))':cb=128:cr=128", 7)
        found = media.cuts(clip)
        self.assertEqual(found["cuts"], list(range(6, 210, 24)))
        start, end = found["shots"]
        self.assertEqual((start, (end - start) % 24), (6, 0))                                     # whole pictures
        self.assertNotEqual((end - start) // 24 % 5, 1)                                             # not the same one last and first
        back = self._clip("back.mp4", "geq=lum='128+100*sin(6.28*X/W*(1+mod(floor(T/2),2)))':cb=128:cr=128")
        self.assertEqual(media.cuts(back), {"cuts": [60, 120], "shots": [0, 120]})                  # A B A
        lit = self._clip("lit.mp4", "geq=lum='if(lt(Y,H/2),190,60)+35*sin(6.28*X/W*(3+2*gte(T,3)))':cb=128:cr=128")
        self.assertEqual(media.cuts(lit)["cuts"], [90])                                               # other pictures, lit alike
        flicker = self._clip("flicker.mp4", "geq=lum='(60+40*sin(6.28*X/W))*(1+0.6*gt(mod(T,2),1))':cb=128:cr=128")
        self.assertEqual(media.cuts(flicker), {"cuts": []})

    def test_cut_and_dissolve_share_the_frame_clock(self):
        a, b = [str(self._clip(f"{v}.mp4", f"geq=lum={v}:cb=128:cr=128", 2)) for v in (32, 200)]
        plan = {"kind": "joined", "clips": [a, b, a, b], "transitions": ["cut", "dissolve", "cut"]}
        inputs, chain, _ = compose.picture_track(plan, self.dir, 7)
        out = self.dir / "joined.mp4"
        media.run([*inputs, "-filter_complex", chain + "null[v]", "-map", "[v]", str(out)])
        levels = media.small_frames(out, fps=30, w=8, h=8).mean(axis=(1, 2))
        self.assertEqual(len(levels), 210)
        self.assertEqual(list(np.flatnonzero(abs(np.diff(levels)) > 40)), [59, 149])
        self.assertTrue(95 < levels[105] < 135)

    def test_a_montage_repeats_with_straight_cuts(self):
        import compose
        import media
        clip = self._clip("three.mp4", "geq=lum='128+100*sin(6.28*X/W*(1+floor(T/2)))':cb=128:cr=128")
        found = media.cuts(clip)
        self.assertEqual(found, {"cuts": [60, 120], "shots": [0, 180]})
        plan = {"kind": "loop", "clips": [str(clip)], "shots": [8, 159]}
        for plan, whole in ((plan, 15), ({"kind": "own", "clips": [str(clip)]}, 11)):
            inputs, chain, _ = compose.picture_track(plan, self.dir, whole)
            out = self.dir / f"{plan['kind']}.mp4"
            media.run([*inputs, "-filter_complex", f"{chain}null[v]", "-map", "[v]", "-t", str(whole), str(out)])
            f = media.small_frames(out, fps=30, w=32, h=32)
            changes = np.flatnonzero(np.abs(np.diff(f, axis=0)).mean(axis=(1, 2)) > 5)
            self.assertGreaterEqual(len(changes), 5)
            self.assertGreater(np.diff(changes).min(), 30, plan["kind"])                       # one frame each, no dissolve
            if plan["kind"] == "loop":
                self.assertEqual([c + 1 for c in changes[:6]], [52, 112, 151, 203, 263, 302])        # to the frame

    def test_loop_point_finds_the_period_of_a_repeating_clip(self):
        import media
        # a moving bar with a 4 s period: the best seamless end is about a whole period
        clip = self._clip("loop.mp4", "geq=lum='128+100*sin(2*PI*(X/W+T/4))':cb=128:cr=128", seconds=10)
        end = media.loop_point(clip, 10.0)
        self.assertIsNotNone(end)
        self.assertLess(min(abs(end - 8.0), abs(end - 9.0), abs(end - 10.0)), 0.6)


import compose  # noqa: E402
import media  # noqa: E402


class TextOnTop(unittest.TestCase):
    """The detector finds letters; captions.py says whether they lie on top of the video."""

    def look(self, frames, found, scores, **kw):
        """`found`: {frame: boxes}; `scores`: what the judge gives each box, in order."""
        import engine_call
        import screen
        pictures = [np.full((96, 54, 3), i, np.uint8) for i in range(frames)]
        with mock.patch.object(screen, "frames", return_value=(pictures, dict(streams=[], format={}))), \
                mock.patch.object(screen, "text_boxes", side_effect=lambda f, strict=False: found.get(int(f[0, 0, 0]), [])) as detect, \
                mock.patch.object(engine_call, "describe", side_effect=lambda files: scores[:len(files)]) as judge:
            return screen.look(Path("clip"), **kw), detect, judge

    def test_a_posts_own_picture_needs_only_the_detector_and_stops_early(self):
        s, detect, judge = self.look(40, {i: [(0, 0, .2, .05)] for i in range(40)}, [], strict=True)
        self.assertTrue(s.has_text)
        self.assertEqual(detect.call_count, 2)
        judge.assert_not_called()

    def test_text_on_top_in_two_frames_refuses_a_background_and_signs_never_do(self):
        sign, title = (.1, .3, .3, .35), (.35, .5, .65, .55)
        every = {i: [sign] for i in range(10)}
        self.assertFalse(self.look(10, every, [.2] * 10)[0].has_text)
        self.assertFalse(self.look(10, every, [.2] * 9 + [.99])[0].has_text)                 # one odd frame
        self.assertTrue(self.look(10, every, [.2] * 8 + [.99] * 2)[0].has_text)
        self.assertTrue(self.look(10, {2: [title], 7: [title, sign]}, [.9, .8, .1])[0].has_text)
        self.assertFalse(self.look(10, {2: [title, title]}, [.9, .9])[0].has_text)          # both in the same frame
        self.assertTrue(self.look(1, {0: [title]}, [.9])[0].has_text)

    def test_nothing_found_asks_no_model(self):
        s, _, judge = self.look(10, {3: [(.1, .3, .3, .35)]}, [])
        self.assertFalse(s.has_text)
        judge.assert_not_called()

    @unittest.skipUnless((ROOT / ".venv" / "bin" / "python").exists(), "needs the engine's environment and a GPU")
    def test_the_judge_itself(self):
        import cv2

        import captions
        import engine_call
        self.addCleanup(engine_call.stop)
        y, x = np.mgrid[0:960, 0:540]
        scene = np.stack([90 + 40 * np.sin(y / 90), 80 + 30 * np.cos(x / 70), 60 + 30 * np.sin(x / 50 + y / 80)], -1).astype(np.uint8)
        caption = cv2.putText(scene.copy(), "there will be no fear", (90, 500), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        box = (90 / 540, 470 / 960, 450 / 540, 510 / 960)
        self.assertGreaterEqual(captions.lettering({0: caption}, {0: [box]}, 1), captions.SURE)
        self.assertLess(captions.lettering({0: scene}, {0: [box]}, 1), captions.SURE)


class SurahInComments(unittest.TestCase):
    """The audio owns the passage; comments read for the reciter can only agree or flag."""
    V = ["18:10", "18:11"]

    def c(self, author, text):
        return {"author": author, "text": text}

    def test_two_commenters_agree(self):
        note = reciter.surah_note([self.c("a", "سورة الكهف ما شاء الله"), self.c("b", "surah al-kahf 🤍")], self.V)
        self.assertIn("agree", note)

    def test_conflict_is_only_flagged(self):
        note = reciter.surah_note([self.c("a", "سورة مريم"), self.c("b", "Surah Maryam")], self.V)
        self.assertIn("flag only", note)

    def test_one_commenter_or_a_question_says_nothing(self):
        self.assertEqual(reciter.surah_note([self.c("a", "سورة مريم"), self.c("a", "سورة مريم")], self.V), "")
        self.assertEqual(reciter.surah_note([self.c("a", "سورة مريم؟"), self.c("b", "what surah?")], self.V), "")


class FramesAndLooks(unittest.TestCase):
    """Pictures keep their shape; subtitles follow; only alike clips are joined; looks follow the creator."""

    ASS = ("[Script Info]\nPlayResX: 1080\nPlayResY: 1920\n\n[V4+ Styles]\nFormat: x\n"
           "Style: Arabic,F,49.5,&H0,&H0,&H0,&H0,0,0,0,0,100,100,0,0,1,0.85,0,8,205,205,0,1\n\n[Events]\n"
           "Format: x\nDialogue: 1,0:00:00.00,0:00:04.88,Arabic,,0,0,916,,{\\q1}text, with comma\n")

    def test_frame_follows_the_picture_shape(self):
        self.assertEqual(media.frame_for((1920, 1080)), (1920, 1080))
        self.assertEqual(media.frame_for((1080, 1920)), (1080, 1920))
        self.assertEqual(media.frame_for((720, 720)), (1080, 1920))

    def test_only_persistent_paired_black_bands_change_picture_shape(self):
        frame = (1080, 1920)
        samples = np.zeros((4, 480, 270), np.float32)
        samples[1:, 164:316] = 100
        with mock.patch.object(media, "small_frames", return_value=samples):
            w, h = media.picture_area(Path("letterbox"), frame)
            self.assertEqual(media.frame_for((w, h)), media.LANDSCAPE)
            self.assertTrue(596 <= h <= 608 and w == 1080)
            samples[2] = 80
            self.assertEqual(media.picture_area(Path("fade"), frame), frame)
            samples[:, :164] = 0
            self.assertEqual(media.picture_area(Path("sky"), frame), frame)
            samples[:] = 0
            self.assertEqual(media.picture_area(Path("black"), frame), frame)
            samples[:, :, 24:-24] = 90
            self.assertLess(media.picture_area(Path("pillarbox"), frame)[0], 1080)

    def test_a_picture_fills_the_frame_without_being_stretched(self):
        with tempfile.TemporaryDirectory() as d:
            for size, full in (((1440, 1080), True), ((1080, 1440), True), ((1920, 1080), True), ((1080, 1080), False)):
                src, dst, (w, h) = Path(d) / "s.mp4", Path(d) / "d.mp4", size
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=gray:s={w}x{h}:d=0.4:r=30", "-vf",
                                f"drawbox=x={w // 2 - 100}:y={h // 2 - 100}:w=200:h=200:color=white:t=fill,noise=alls=40:allf=t", "-pix_fmt", "yuv420p", str(src)], check=True)
                media.picture(src, dst, 0, 0.3, size)
                fw, fh = media.frame_for(size)
                f = media.small_frames(dst, w=fw // 4, h=fh // 4)[0]
                edge = np.r_[f[:20].ravel(), f[-20:].ravel()] if fh > fw else np.c_[f[:, :20], f[:, -20:]].ravel()
                self.assertEqual(bool(edge.std() > 1.5), full, size)                                   # a blurred copy has no grain
                box = f > 190
                self.assertLess(abs(box.any(0).sum() - box.any(1).sum()), 6, size)                         # the square is still a square

    def test_landscape_subtitles_keep_their_share_of_the_width_and_stay_centred(self):
        out = compose.reframe_ass(self.ASS, (1920, 1080))
        self.assertIn("PlayResX: 1080", out)                      # libass scales the script to the frame
        self.assertIn("PlayResY: 608", out)
        self.assertIn(",49.5,", out)
        self.assertIn(",8,205,205,0,1", out)
        self.assertIn(",Arabic,,0,0,260,,{\\q1}text, with comma", out)   # 916 - (1920-608)/2

    def _test_ass(self):
        style = ("Style: Arabic,Liberation Serif,49.5,&H00FFFFFF,&H00FFFFFF,&H0,&H0,0,0,0,0,100,100,0,0,1,0.85,0,8,205,205,0,1")
        text = re.sub(r"Style: Arabic.*", style, self.ASS).replace("Format: x\nStyle", "Format: Name, Fontname, Fontsize, PrimaryColour, "
                      "SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
                      "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle").replace(
                      "Format: x\nDialogue", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue").replace(
                      "[Script Info]\n", "[Script Info]\nScriptType: v4.00+\nScaledBorderAndShadow: yes\n")
        return text, style

    def test_studio_layout_centres_visible_ink_and_keeps_both_cues_together(self):
        import subtitle_layout
        text, ar = self._test_ass()
        en = ar.replace("Arabic", "English").replace("49.5", "31")
        text = text.replace(ar, ar + "\n" + en).replace("text, with comma", "بِسْمِ اللَّهِ")
        text += r"Dialogue: 0,0:00:00.00,0:00:04.88,English,,0,0,973,,{\q1}In the name of Allah, the Most Compassionate, the Most Merciful" + "\n"
        with tempfile.TemporaryDirectory() as d:
            for w, h, centre, gap, size in [(1080, 1920, .53, 16, 65), (1920, 1080, .50, 14, 53)]:
                ass = Path(d) / "test.ass"
                fitted = subtitle_layout.apply(text, (w, h), json.loads(compose.STYLE.read_text()), Path(d))
                self.assertIn(f"Uthmanic Script,{size},", fitted)
                self.assertEqual(fitted.count("0:00:00.00,0:00:04.88"), 2)
                ass.write_text(fitted)
                raw = subprocess.check_output(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"color=black:s={w}x{h}:d=1", "-vf", f"ass={ass}:fontsdir={compose.FONTS},format=gray",
                    "-frames:v", "1", "-f", "rawvideo", "-"])
                y = np.flatnonzero((np.frombuffer(raw, np.uint8).reshape(h, w) > 110).any(1))
                x = np.flatnonzero((np.frombuffer(raw, np.uint8).reshape(h, w) > 110).any(0))
                self.assertGreaterEqual(min(x[0], w - 1 - x[-1]), 205 * w / 1080)
                self.assertAlmostEqual((y[0]+y[-1])/2, h*centre, delta=3)
                self.assertAlmostEqual(np.diff(y).max()-1, gap*w/1080, delta=3)

    def test_words_are_as_wide_a_part_of_the_picture_in_both_shapes(self):
        text, _ = self._test_ass()
        share = []
        with tempfile.TemporaryDirectory() as d:
            for w, h in ((1080, 1920), (1920, 1080)):
                ass = Path(d) / "t.ass"
                ass.write_text(text if h > w else compose.reframe_ass(text, (w, h)), encoding="utf-8")
                raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=black:s={w}x{h}:d=1", "-vf",
                                      f"ass={ass}:fontsdir={compose.FONTS},format=gray", "-frames:v", "1", "-f", "rawvideo", "-"],
                                     capture_output=True, check=True).stdout
                seen = np.frombuffer(raw, np.uint8).reshape(h, w) > 100
                x, y = np.flatnonzero(seen.any(0)), np.flatnonzero(seen.any(1))
                share.append(((x[-1] - x[0]) / w, (y[-1] - y[0]) / w))
                self.assertLess(abs((x[0] + x[-1]) / 2 / w - 0.5), 0.01)
        self.assertGreater(share[0][0], 0.1)
        self.assertLess(abs(share[0][0] - share[1][0]), 0.005)
        self.assertLess(abs(share[0][1] - share[1][1]), 0.005)

    def _bg(self, emb, vibe="dark", shape=(1080, 1920), grade=None):
        g = grade or {"brightness": 60, "contrast": 30, "saturation": 80, "warmth": -5}
        return {"vibe": json.dumps({"vibe": vibe, "embedding": emb}), "look": json.dumps({"grade": g}),
                "width": shape[0], "height": shape[1]}

    def test_games_need_a_matching_title_and_setting_even_with_identical_colours(self):
        real = self._bg([1., 0.])
        snowy = dict(real, handle="snowcreator",
                     vibe=json.dumps({"top": "snow falling at night", "embedding": [1., 0.]}))
        snowy["group"] = compose.scene_group(snowy, {"snowcreator": "minecraft"})
        tagged = dict(real, source_caption="#Minecraft #winter")
        self.assertTrue(compose.joinable(snowy, tagged))
        for other in (real, dict(real, source_caption="#minecraft #forest"),
                      dict(real, source_caption="#skyrim #snow"), self._bg([1., 0.], vibe="game")):
            self.assertFalse(compose.joinable(snowy, other))
            self.assertFalse(compose.joinable(other, snowy))
        self.assertFalse(compose.joinable(real, self._bg([1., 0.], vibe="game")))
        self.assertTrue(compose.joinable(dict(real, source_caption="#rdr2 #rain"),
                                         dict(real, source_caption="Red Dead Redemption 2 #rainy")))
        self.assertEqual(compose.join_transition(snowy, tagged), "dissolve")
        self.assertEqual(compose.join_transition(real, self._bg([.90, .43589])), "cut")

    def test_join_needs_same_look_shape_and_grade(self):
        a = [1.0, 0.0]
        near = [0.95, (1 - 0.95 ** 2) ** 0.5]
        far = [0.8, 0.6]
        self.assertTrue(compose.joinable(self._bg(a), self._bg(near)))
        self.assertFalse(compose.joinable(self._bg(a), self._bg(far)))                       # waves vs flowers
        self.assertFalse(compose.joinable(self._bg(a), self._bg(near, shape=(1920, 1080))))
        bright = {"brightness": 140, "contrast": 30, "saturation": 80, "warmth": -5}
        self.assertFalse(compose.joinable(self._bg(a), self._bg(near, grade=bright)))         # other camera filter
        montage = self._bg(near)
        montage["look"] = json.dumps(json.loads(montage["look"]) | {"cuts": [21, 42], "shots": [0, 63]})
        self.assertFalse(compose.joinable(self._bg(a), montage) or compose.joinable(montage, self._bg(a)))

    def test_older_backgrounds_are_looked_at_once_for_cuts(self):
        con = sqlite3.connect(":memory:", isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("CREATE TABLE backgrounds(bg_id, path, look)")
        con.executemany("INSERT INTO backgrounds VALUES(?,?,?)", [("old", "a", '{"motion": 1}'), ("known", "b", '{"cuts": []}'), ("broken", "c", "{")])
        with mock.patch.object(media, "cuts", return_value={"cuts": [9], "shots": [0, 60]}) as seen:
            compose.look_for_cuts(con)
            compose.look_for_cuts(con)
        self.assertEqual(seen.call_count, 1)
        self.assertEqual(json.loads(con.execute("SELECT look FROM backgrounds WHERE bg_id='old'").fetchone()[0]), {"motion": 1, "cuts": [9], "shots": [0, 60]})

    def test_reference_look_falls_back_to_reciter_then_account(self):
        con = sqlite3.connect(":memory:")
        con.row_factory = sqlite3.Row
        con.execute("CREATE TABLE audio (audio_id, item_id, reciter, vibe, repeat_of)")
        con.execute("CREATE TABLE items (item_id, handle, platform DEFAULT 'tiktok')")
        con.execute("CREATE TABLE accounts (platform, handle, active)")
        con.executemany("INSERT INTO accounts VALUES('tiktok',?,1)", [("acc",), ("other",)])
        crowd = json.dumps({"embedding": [1.0, 0.0]})       # any subject counts, a mosque crowd too
        waves = json.dumps({"embedding": [0.0, 1.0]})
        con.executemany("INSERT INTO items(item_id,handle) VALUES(?,?)", [("i1", "acc"), ("i2", "acc"), ("i3", "other")])
        con.executemany("INSERT INTO audio VALUES(?,?,?,?,NULL)", [("a1", "i1", "R", None), ("a2", "i3", "R", waves),
                                                              ("a3", "i2", None, crowd)])
        vec, why = compose.target_look(con, {"item_id": "i1", "reciter": "R", "vibe": crowd})
        self.assertEqual(why, "its original video")
        for i in ("i4", "i5"):
            con.execute("INSERT INTO items(item_id,handle) VALUES(?, 'other')", (i,))
            con.execute("INSERT INTO audio VALUES(?,?,'R',?,NULL)", (i, i, waves))
        vec, why = compose.target_look(con, {"item_id": "i1", "reciter": "R", "vibe": crowd})
        np.testing.assert_allclose(vec, np.array([4, 1]) / np.sqrt(17), atol=1e-6)
        vec, why = compose.target_look(con, {"item_id": "i1", "reciter": "R", "vibe": None})
        self.assertIn("reciter", why)
        self.assertAlmostEqual(float(vec[1]), 1.0)
        vec, why = compose.target_look(con, {"item_id": "i1", "reciter": None, "vibe": None})
        self.assertIn("account", why)
        self.assertAlmostEqual(float(vec[0]), 1.0)


class Copies(unittest.TestCase):
    def row(self, i, verses, voice, who=None):
        return {"audio_id": i, "verses": json.dumps(verses), "voice": json.dumps(voice), "reciter": who, "repeat_of": None}

    def test_a_repost_is_the_same_voice_in_the_same_passage(self):
        a = self.row("a", ["1:1", "1:2"], [1, 0])
        self.assertTrue(compose.same_recitation(a, self.row("b", ["1:2"], [.99, .1])))
        self.assertFalse(compose.same_recitation(a, self.row("b", ["1:1", "1:2"], [.5, .8])))      # another reciter
        self.assertFalse(compose.same_recitation(a, self.row("b", ["1:3"], [1, 0])))               # another passage
        self.assertTrue(compose.same_recitation(self.row("a", ["1:1"], [], "X"), self.row("b", ["1:1"], [1, 0], "X")))

    def test_dead_air_at_the_end_is_cut_but_pauses_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            for name, expr, want in (("dead", "if(lt(t,3.9),sin(2000*t)/3,0)", 5), ("pause", "if(between(t,3,8),0,sin(2000*t)/3)", 10),
                                     ("short", "if(lt(t,8.9),sin(2000*t)/3,0)", 10)):
                f = Path(d) / f"{name}.wav"
                media.run(["-f", "lavfi", "-i", f"aevalsrc='{expr}':d=10:s=16000", str(f)])
                self.assertEqual(compose.playable(str(f), 10.0), want, name)


class InvertedStereo(unittest.TestCase):
    """A post whose channels cancel each other was heard as silence (@finestvoices, Al-Kahf 1-8)."""

    def test_the_voice_survives_in_one_channel(self):
        import media
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name, right, cancels in (("same", "", False), ("inverted", "-1*", True), ("silent", "0*", False)):
                src = d / f"{name}.m4a"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=300:duration=3", "-af",
                                f"pan=stereo|c0=c0|c1={right}c0", "-c:a", "aac", str(src)], check=True)
                self.assertEqual(media.cancels_in_mono(src), cancels, name)
                got = media.library_audio(src, d / f"{name}-kept", media.probe(src))
                self.assertFalse(media.cancels_in_mono(got), name)
                self.assertEqual(got.suffix, ".opus" if cancels else ".m4a")


class Reposts(unittest.TestCase):
    """A recording already processed is recognised through re-encoding and trimming (repost.py)."""

    def setUp(self):
        import repost
        self.repost = repost
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.con = db.connect(Path(self.tmp.name) / "t.sqlite3")
        self.addCleanup(self.con.close)

    def sound(self, name, seed, start=0, codec=("-c:a", "libopus", "-b:a", "64k")):
        """24 s of notes that change every 0.4 s, from second `start`."""
        rng, rate = np.random.default_rng(seed), 16000
        t = np.arange(int(rate * .4)) / rate
        notes = np.concatenate([sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3)) * np.hanning(len(t))
                                for f in rng.uniform(150, 900, 60)])
        out = Path(self.tmp.name) / name
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "-", "-ss", str(start),
                        *codec, str(out)], input=(notes * .2).astype(np.float32).tobytes(), check=True)
        return self.repost.fingerprint(out)

    def test_a_trimmed_and_reencoded_copy_is_known_and_other_audio_is_not(self):
        self.repost.remember(self.con, "tiktok:1", "recitation", self.sound("a.opus", 1))
        copy = self.sound("b.m4a", 1, start=3.3, codec=("-c:a", "aac", "-b:a", "48k"))
        self.assertEqual(self.repost.find(self.con, copy, "tiktok:2"), ("tiktok:1", "recitation"))
        self.assertIsNone(self.repost.find(self.con, copy, "tiktok:1"))                 # itself, on a retry
        self.assertIsNone(self.repost.find(self.con, self.sound("c.opus", 2), "tiktok:3"))
        longer = np.concatenate([copy, self.sound("d.opus", 3)])                        # half of it is new
        self.assertIsNone(self.repost.find(self.con, longer, "tiktok:4"))
        whole = self.repost.find(self.con, copy, "tiktok:2", whole=True)                # lies inside the known one
        self.assertEqual(whole, ("tiktok:1", "recitation"))
        self.con.execute("DELETE FROM heard")
        more = np.concatenate([self.sound("a.opus", 1), self.sound("c.opus", 2)])
        self.repost.remember(self.con, "tiktok:1", "recitation", more[:-30])            # known without its last 4 s
        self.repost.remember(self.con, "tiktok:1", "recitation", np.concatenate([self.sound("e.opus", 5), more[-60:]]), key="elsewhere")   # its end, in another place
        self.assertIsNotNone(self.repost.find(self.con, more, "tiktok:2"))
        self.assertIsNone(self.repost.find(self.con, more, "tiktok:2", whole=True))     # recites more: worth hearing

    def test_same_reciter_and_verses_is_a_repeat_and_another_reciter_is_not(self):
        near, far = [1.0, 0.0], [0.0, 1.0]
        rows = [("a", "Al Luhaidan", '["55:1"]', near), ("b", "Al Luhaidan", '["55:1"]', near),
                ("c", "Al-Dosari", '["55:1"]', far), ("d", "Al Luhaidan", '["55:1","55:2"]', near),
                ("e", None, '["55:1"]', near), ("f", None, '["55:1"]', [0.6, 0.6])]
        for n, (key, name, verses, voice) in enumerate(rows):
            self.con.execute("INSERT INTO audio(audio_id,item_id,path,job_dir,duration,verses,surah,ayah_from,ayah_to,bytes,"
                             "created_at,reciter,voice) VALUES(?,?,'','',1,?,55,1,1,1,?,?,?)",
                             (key, f"i{key}", verses, n, name, json.dumps(voice)))
        tags = lambda: {r[0]: r[1] for r in self.con.execute("SELECT audio_id, repeat_of FROM audio WHERE repeat_of IS NOT NULL")}
        self.assertEqual(self.repost.tag_repeats(self.con), 2)
        self.assertEqual(tags(), {"b": "a", "e": "a"})                    # unnamed: only by a matching voice
        self.con.execute("DELETE FROM audio WHERE audio_id='a'")
        self.repost.tag_repeats(self.con)
        self.assertEqual(tags(), {"e": "b"})                              # the next copy takes its place
        self.con.execute("INSERT INTO accounts(platform,handle,source,added_at,active) VALUES('tiktok','left','following',1,0)")
        self.con.execute("INSERT INTO items(item_id,platform,handle,url,state,created_at,updated_at) VALUES('ib','tiktok','left','u','sorted',1,1)")
        self.repost.tag_repeats(self.con)
        self.assertEqual(tags(), {"b": "e"})                              # one that is not used any more stands for nothing

    def test_the_engine_is_not_run_on_a_repost_but_is_on_a_copy_of_a_held_clip(self):
        audio = Path(self.tmp.name) / "a.opus"
        prints = self.sound("a.opus", 1)
        info = dict(audio=True, video=False, duration=24, offset=0)
        for i in (1, 2):
            self.con.execute("INSERT INTO items(item_id,platform,handle,url,state,created_at,updated_at) VALUES(?,'tiktok','h','u','listed',1,1)", (f"tiktok:{i}",))
        held = {"status": "review", "issues": ["unsure"], "words": 5}
        with mock.patch.object(sort.media, "probe", return_value=info), \
                mock.patch.object(sort.media, "library_audio", return_value=audio), \
                mock.patch.object(sort, "_to_review") as kept, mock.patch.object(sort, "WORK", Path(self.tmp.name) / "w"), \
                mock.patch.object(sort.engine_call, "run", return_value=held) as engine:
            self.repost.remember(self.con, "tiktok:1", "held", prints)
            sort.sort_item(self.con, {"item_id": "tiktok:2", "handle": "h"}, audio)
            engine.assert_called_once()
            kept.assert_not_called()                                                    # one held copy is enough
            self.repost.remember(self.con, "tiktok:1", "recitation", prints)
            sort.sort_item(self.con, {"item_id": "tiktok:2", "handle": "h"}, audio)
            engine.assert_called_once()
        row = self.con.execute("SELECT kind, reason FROM items WHERE item_id='tiktok:2'").fetchone()
        self.assertEqual(tuple(row), ("recitation", "same recording as tiktok:1"))


class ShadeMask(unittest.TestCase):
    def test_only_the_title_area_is_shaded_in_both_shapes(self):
        with tempfile.TemporaryDirectory() as d:
            for w, h in ((1080, 1920), (1920, 1080)):
                raw = compose.shade_mask((w, h), Path(d) / "m.pgm").read_bytes()
                m = np.frombuffer(raw[-w * h:], np.uint8).reshape(h, w)
                middle = round(h * (0.53 if h > w else 0.50))
                self.assertEqual(m[middle, w // 2], 255)
                self.assertGreater(m[middle + 60 * w // 1080, w // 2 - 300 * w // 1080], 250)      # as large as the words
                self.assertLess(m[[0, h - 1]].max(), 8)            # of 255: not visible


class QueueMix(unittest.TestCase):
    def test_source_rotation_counts_archived_renders_and_falls_back(self):
        with tempfile.TemporaryDirectory() as d:
            con = db.connect(Path(d) / "t.sqlite3")
            for n, handle in enumerate("abcda"):
                con.execute("INSERT OR IGNORE INTO accounts(platform,handle,source,added_at) VALUES('tiktok',?,'following',0)", (handle,))
                con.execute("INSERT INTO items(item_id,platform,handle,url,state,created_at,updated_at) "
                            "VALUES(?,'tiktok',?,'','sorted',0,0)", (str(n), handle))
                con.execute("INSERT INTO audio(audio_id,item_id,path,job_dir,duration,verses,surah,ayah_from,ayah_to,"
                            "bytes,created_at,reciter_checked) VALUES(?,?,'','',1,'[]',1,1,1,0,?,1)", (str(n), str(n), 100 - n))
            for n in range(3):
                con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at,recital) "
                            "VALUES(?,?,'[]','',1,'','expired',0,?,?)", (str(n), 'gone' + str(n), time.time() - 60 + n, json.dumps(
                                dict(item_id=str(n), audio_id=str(n), part=0, verses='[]', reciter=None, voice=None, repeat_of=None))))
            self.assertEqual([a["source_handle"] for a in compose.pick_audios(con, db.config())], ["d", "a"])
            con.execute("UPDATE accounts SET active=0 WHERE handle='d'")
            self.assertEqual(compose.pick_audios(con, db.config())[0]["source_handle"], "a")
            con.close()

    def test_variety_does_not_promote_a_bad_match_or_count_one_source_twice(self):
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE backgrounds(handle,last_used_at)")
        con.execute("INSERT INTO backgrounds VALUES('frequent',?)", (time.time(),))

        def scene(handle, score, brightness):
            return dict(handle=handle, score=score, look=json.dumps({"grade": dict(brightness=brightness, warmth=0)}))

        ranked = [scene("frequent", .82, 30), scene("fresh", .78, 40), scene("fresh", .75, 31),
                  scene("day", .74, 160), scene("unrelated", .65, 30)]
        choices = compose.varied_scenes(con, ranked, dict(brightness=30, warmth=0), random.Random(42))
        self.assertEqual(choices, [ranked[1], ranked[0]])
        con.close()

    def test_parts_come_in_order_and_neither_post_nor_reciter_repeats_at_once(self):
        with tempfile.TemporaryDirectory() as d:
            con = db.connect(Path(d) / "t.sqlite3")
            con.execute("INSERT INTO accounts(platform,handle,source,added_at) VALUES('tiktok','h','following',0)")
            clips = [("a", 0, "X"), ("a", 1, "X"), ("a", 2, "X"), ("b", 0, "X"), ("c", 0, "Y")]
            for n, (item, part, who) in enumerate(clips):
                con.execute("INSERT OR IGNORE INTO items(item_id,platform,handle,url,state,created_at,updated_at) "
                            "VALUES(?,'tiktok','h','','sorted',0,0)", (item,))
                con.execute("INSERT INTO audio(audio_id,item_id,part,path,job_dir,duration,verses,surah,ayah_from,ayah_to,"
                            "bytes,created_at,reciter,reciter_checked) VALUES(?,?,?,'','',1,'[]',1,1,1,0,?,?,1)",
                            (f"{item}{part}", item, part, 100 - 10 * (item != "a") + n * .1, who))
            made = []
            for n in range(5):
                pick = compose.pick_audios(con, db.config())[0]["audio_id"]
                made.append(pick)
                con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at) "
                            "VALUES(?,?,'[]','',1,'','ready',0,?)", (str(n), pick, n))
            self.assertEqual(made, ["a0", "c0", "b0", "a1", "a2"])
            con.close()


class VoiceNames(unittest.TestCase):
    """voice.py: a name only from a clear match, never from the audio's own post."""

    def setUp(self):
        import voice
        self.v = voice
        self.a, self.b = np.eye(4, dtype=np.float32)[:2]
        self.near = np.array([.9, .1, .42, 0], np.float32)
        self.refs = [("A", "p1", self.a), ("A", "p2", self.a), ("B", "p3", self.b), ("B", "p4", self.b)]

    def test_a_clear_voice_is_named(self):
        self.assertEqual(self.v.match(self.near, "new", self.refs)[0], "A")

    def test_unsure_between_two_or_far_from_all_says_nothing(self):
        between = (self.a + self.b) / np.sqrt(2)
        self.assertIsNone(self.v.match(between, "new", self.refs)[0])
        self.assertIsNone(self.v.match(np.eye(4, dtype=np.float32)[3], "new", self.refs)[0])

    def test_one_post_or_the_same_post_is_no_reference(self):
        self.assertIsNone(self.v.match(self.a, "new", [("A", "p1", self.a), ("A", "p1", self.a)])[0])
        self.assertIsNone(self.v.match(self.a, "p1", self.refs)[0])

    def test_caption_wins_and_the_voice_saves_a_comment_lookup(self):
        said = lambda row, named=None, labelled=False: None if named else ("Voice Name", "voice match")
        row = {"verses": '["1:1"]', "item_id": "x", "audio_id": "y"}
        with mock.patch.object(reciter, "from_caption", return_value=("Caption Name", "caption text")):
            self.assertEqual(reciter.resolve(None, row, {"caption": "", "url": ""}, None, by_voice=said)[0], "Caption Name")
        with mock.patch.object(reciter, "from_caption", return_value=(None, "no caption")), \
                mock.patch.object(reciter, "fetch_comments", side_effect=AssertionError("comments were read")):
            self.assertEqual(reciter.resolve(None, row, {"caption": "", "url": ""}, None, by_voice=said)[0], "Voice Name")

    def test_a_voice_can_take_a_name_away_but_not_an_outright_label(self):
        far = np.array([.2, .1, .9, 0], np.float32)
        doubt = lambda voice, name, sure=False: self.v.doubt(voice, "new", self.refs, name, sure)  # noqa: E731
        self.assertIsNone(doubt(self.near, "A"))
        self.assertIn("another's", doubt(self.near, "B"))
        self.assertIn("another's", doubt(self.near, "B", True))    # clearly someone else, whatever the label says
        self.assertIn("unlike", doubt(far, "A"))
        self.assertIsNone(doubt(far, "A", True))                   # an old recording of a labelled reciter
        self.assertIsNone(doubt(far, "C"))                         # nobody to compare with

    def test_a_comparison_is_no_label_and_names_nobody(self):
        name = "Yasser Al-Dosari"
        for text in ("Reciter: Yasser Al Dosari #quran", "القارئ الشيخ ياسر الدوسري", "Recited by Sheikh Yasser Al Dosari"):
            self.assertTrue(reciter.labelled(text, name), text)
        for text in ("This kid sounds exactly like Sheikh Yasser Al Dosari 😭 #quran", "طفل يقرأ بطريقة الشيخ ياسر الدوسري #قرآن",
                     "A reciter who sounds like Yasser Al Dosari", "This kid sounds exactly like #yasser_al_dosari",
                     "This kid sounds like #yasserdosari", "القارئ ياسر الدوسري ❌ طفل عمره ١٢ سنة ✅ #قرآن",
                     "❌ القارئ ياسر الدوسري\n✅ طفل عمره ١٢ سنة #قرآن", "❌ Reciter: Yasser Al Dosari\n✅ a boy of 12",
                     "✕ Reciter: Yasser Al Dosari\n✅ a boy of 12", "القارئ ياسر الدوسري × طفل"):
            self.assertFalse(reciter.labelled(text, name), text)
            self.assertIsNone(reciter.from_caption(text, ["2:255"])[0], text)
        for text in ("This child has the same voice as reciter Yasser Al Dosari", "طفل كأنه القارئ ياسر الدوسري",
                     "سورة مريم وكأنه القارئ ياسر الدوسري"):
            self.assertFalse(reciter.labelled(text, name), text)
        for text in ("Surah al najm verse 24-26 سورة النجم reciter Yasser Al Dosari", "سورة آل عمران القارئ ياسر الدوسري",
                     "سورة الكهف [36 - 35] | القارئ: ياسر الدوسري"):
            self.assertTrue(reciter.labelled(text, name), text)
        # Words no list has: the voice decides.
        odd = "Close your eyes and you would swear it is Yasser Al Dosari"
        row = {"verses": '["2:255"]', "item_id": "x", "audio_id": "y"}
        self.assertEqual(reciter.from_library(row, odd, lambda a, named=None, labelled=False: None)[0], name)
        got = reciter.from_library(row, odd, lambda a, named=None, labelled=False: "the voice is another's")
        self.assertEqual((got[0], got[2]), (None, True))
        no = lambda a, named=None, labelled=False: "the voice is unlike theirs" if named else (None, "not certain")  # noqa: E731
        copy = lambda a: (name, "caption of a repost")  # noqa: E731
        for caption, repost in (("#yasser_al_dosari", copy), ("#yasser_al_dosari", None), ("", copy)):
            self.assertIsNone(reciter.from_library(row, caption, no, repost)[0], caption)

    def test_a_wrong_name_goes_once_and_the_right_ones_stay(self):
        with tempfile.TemporaryDirectory() as d:
            con = db.connect(Path(d) / "t.sqlite3")
            con.execute("INSERT INTO accounts(platform,handle,source,added_at,role) VALUES('tiktok','h','following',1,'recitation')")
            for i, (vec, src) in enumerate((([1, 0, 0], "caption text (catalog name)"), ([.8, .6, 0], "caption text (catalog name)"),
                                            ([.1, 0, .99], "no caption; caption of a repost by @x"), ([0, 0, 1], "verified account mapping"))):
                con.execute("INSERT INTO items(item_id,platform,handle,url,caption,state,created_at,updated_at) VALUES(?,'tiktok','h','u',"
                            "'Yasser Al Dosari','sorted',1,1)", (f"p{i}",))
                con.execute("INSERT INTO audio(audio_id,item_id,path,job_dir,duration,verses,surah,ayah_from,ayah_to,bytes,created_at,reciter,"
                            "reciter_source,reciter_checked,voice) VALUES(?,?,'','',1,'[\"2:255\"]',2,255,255,0,0,'Yasser Al-Dosari',?,1,?)",
                            (str(i), f"p{i}", src, json.dumps(vec)))
            con.execute("UPDATE audio SET reciter='Someone Else' WHERE audio_id='3'")
            for _ in range(3):
                with mock.patch.object(self.v, "fingerprint_missing"), mock.patch.object(run, "_last", return_value=0):
                    run._name_reciters(con)
                self.assertEqual([r[0] for r in con.execute("SELECT reciter FROM audio ORDER BY audio_id")],
                                 ["Yasser Al-Dosari", "Yasser Al-Dosari", None, "Someone Else"])
            con.close()

    def test_names_given_now_already_judge_an_older_one(self):
        with tempfile.TemporaryDirectory() as d:
            con = db.connect(Path(d) / "t.sqlite3")
            con.execute("INSERT INTO accounts(platform,handle,source,added_at,role) VALUES('tiktok','h','following',1,'recitation')")
            for i, vec in enumerate(([0, 0, 1], [1, 0, 0], [.8, .6, 0])):
                con.execute("INSERT INTO items(item_id,platform,handle,url,caption,state,created_at,updated_at) VALUES(?,'tiktok','h','u',"
                            "'Yasser Al Dosari','sorted',1,1)", (f"p{i}",))
                con.execute("INSERT INTO audio(audio_id,item_id,path,job_dir,duration,verses,surah,ayah_from,ayah_to,bytes,created_at,voice,"
                            "reciter,reciter_source,reciter_checked) VALUES(?,?,'','',1,'[\"2:255\"]',2,255,255,0,0,?,?,?,?)",
                            (str(i), f"p{i}", json.dumps(vec), *((None, None, 0) if i else ("Yasser Al-Dosari", "caption text (catalog name)", 1))))
            with mock.patch.object(self.v, "fingerprint_missing"):
                run._name_reciters(con)
            self.assertEqual([r[0] for r in con.execute("SELECT reciter FROM audio ORDER BY audio_id")], [None, "Yasser Al-Dosari", "Yasser Al-Dosari"])
            con.close()

    def test_a_voice_name_is_never_a_reference(self):
        with tempfile.TemporaryDirectory() as d:
            con = db.connect(Path(d) / "t.sqlite3")
            for i, src in enumerate(("caption text (catalog name)", "caption names no reciter; voice match (x)",
                                     "caption hashtag (catalog name); voice match (x)")):
                con.execute("INSERT INTO audio(audio_id,item_id,path,job_dir,duration,verses,surah,ayah_from,ayah_to,bytes,"
                            "created_at,reciter,reciter_source,voice) VALUES(?,?,'','',1,'[]',1,1,1,0,0,'A',?,'[1]')",
                            (str(i), f"p{i}", src))
            self.assertEqual({r[1] for r in self.v.references(con)}, {"p0", "p2"})
            con.close()


class FollowChanges(unittest.TestCase):
    """New follows are added, unfollows stop polling and lose their unposted library, and a
    re-follow brings the account back (intake.apply_following / drop_account)."""

    def setUp(self):
        import intake
        self.intake = intake
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.con = db.connect(d / "t.sqlite3")
        now = 1.0
        for h in ("old1", "old2"):
            self.con.execute("INSERT INTO accounts(platform,handle,source,added_at,role) VALUES('tiktok',?,'following',?,'recitation')", (h, now))
        self.con.execute("UPDATE accounts SET missing_at=1 WHERE handle='old2'")     # already missing yesterday
        for n, (h, state) in enumerate([("old2", "listed"), ("old2", "sorted"), ("old2", "sorted"), ("old1", "listed")]):
            self.con.execute("INSERT INTO items(item_id,platform,handle,url,state,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                             (f"tiktok:{n}", "tiktok", h, "u", state, now, now))
        self.audio = d / "a.opus"; self.audio.write_bytes(b"x")
        self.posted_audio = d / "p.opus"; self.posted_audio.write_bytes(b"x")
        self.bg = d / "b.mp4"; self.bg.write_bytes(b"x")
        self.video = d / "v.mp4"; self.video.write_bytes(b"x")
        for aid, item, path in (("A", "tiktok:1", self.audio), ("P", "tiktok:2", self.posted_audio)):
            self.con.execute("INSERT INTO audio(audio_id,item_id,path,job_dir,duration,verses,surah,ayah_from,ayah_to,bytes,created_at) "
                             "VALUES(?,?,?,?,1,'[]',1,1,1,1,1)", (aid, item, str(path), str(d / f"job{aid}")))
        self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,bytes,created_at) VALUES('B','tiktok:2','old2',?,9,'{}',1,1)", (str(self.bg),))
        self.con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at) VALUES('R','A','[\"X\"]',?,1,'',?,1,1)", (str(self.video), "ready"))
        self.con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at) VALUES('R2','P','[\"X\"]','gone',1,'','posted',1,1)")

    def tearDown(self):
        self.con.close()
        self.tmp.cleanup()

    def test_draft_and_its_inputs_survive_an_unfollow(self):
        self.con.execute("""UPDATE renders SET backgrounds='["B"]',state='draft' WHERE render_id='R'""")
        self.intake.apply_following(self.con, ["old1"], 1)
        self.assertTrue(all(p.exists() for p in (self.video, self.audio, self.bg)))

    def test_prefetched_file_only_resumes_after_hash_check(self):
        folder = Path(self.tmp.name) / "downloads"
        item = dict(item_id="tiktok:1", url="url")
        def fetch(*args, **kwargs):
            (folder / "tiktok-1.mp4").write_bytes(b"complete")
            (folder / "tiktok-1.info.json").write_text('{"description":"caption"}')
            return subprocess.CompletedProcess([], 0)
        with mock.patch.object(self.intake, "DOWNLOADS", folder), mock.patch.object(subprocess, "run", side_effect=fetch) as dl:
            path, meta = self.intake.fetch(item)
            self.assertEqual(self.intake.fetch(item), (path, meta))
            dl.assert_called_once()
            path.write_bytes(b"damaged!")
            self.assertEqual(self.intake.fetch(item)[0].read_bytes(), b"complete")
            self.assertEqual(dl.call_count, 2)

    def test_a_missing_cover_is_asked_for_once_a_day(self):
        import judge
        self.con.execute("UPDATE audio SET vibe=NULL")
        root = Path(self.tmp.name)
        with mock.patch.object(self.intake, "fetch_covers", return_value={}) as fetch, \
                mock.patch.object(judge, "run_vibe", return_value={}), \
                mock.patch.object(judge, "FRAMES", root / "frames"), mock.patch.object(judge, "COVERS", root / "covers"):
            asked = lambda: (judge.step(self.con), len(fetch.call_args.args[0]))[1]  # noqa: E731
            self.assertGreater(asked(), 0)
            self.assertEqual(asked(), 0)
            self.con.execute("UPDATE events SET at=at-25*3600 WHERE step='covers'")
            self.assertGreater(asked(), 0)

    def test_a_clip_on_its_side_is_kept_but_not_used(self):
        import judge
        w = np.array(json.loads((ROOT / "config" / "sideways.json").read_text())["weights"])
        side = (w / np.linalg.norm(w)).tolist()
        for i, size in enumerate(((1080, 1920), (1920, 1080), (1080, 1920))):
            self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,bytes,created_at,width,height) VALUES(?,?,'x',?,9,'{}',1,1,?,?)",
                             (f"bg{i}", f"t:{i}", f"/{i}.mp4", *size))
        look = lambda e: {"scenery": 1, "steady": 1, "vibe": "dark", "vibes": {}, "top": "", "embedding": e}  # noqa: E731
        with mock.patch.object(self.intake, "fetch_covers", return_value={}), mock.patch.object(judge, "FRAMES", Path(self.tmp.name) / "frames"), \
                mock.patch.object(judge, "run_vibe", return_value={"/0.mp4": look(side), "/1.mp4": look(side), "/2.mp4": look([-x for x in side])}):
            judge.step(self.con)
        self.assertEqual([r[0] for r in self.con.execute("SELECT judged FROM backgrounds WHERE bg_id LIKE 'bg_' ORDER BY bg_id")], [2, 1, 1])
        own = Path(self.tmp.name) / "own.mp4"                               # a post's own picture as well
        own.write_bytes(b"123")
        self.con.execute("UPDATE audio SET own_picture=?, own_judged=0, bytes=10 WHERE audio_id='P'", (str(own),))
        with mock.patch.object(self.intake, "fetch_covers", return_value={}), mock.patch.object(judge, "FRAMES", Path(self.tmp.name) / "frames"), \
                mock.patch.object(judge.media, "probe", return_value={"video": (1080, 1920)}), mock.patch.object(judge, "run_vibe", return_value={str(own): look(side)}):
            judge.step(self.con)
        self.assertEqual(tuple(self.con.execute("SELECT own_picture, bytes FROM audio WHERE audio_id='P'").fetchone()), (None, 7))
        self.assertFalse(own.exists())

    def test_inactive_sources_do_not_get_optional_lookups(self):
        import judge
        self.con.execute("UPDATE accounts SET active=0")
        with mock.patch.object(reciter, "resolve") as resolve, \
                mock.patch.object(self.intake, "fetch_covers", return_value={}) as fetch, \
                mock.patch.object(judge, "run_vibe", return_value={}), \
                mock.patch.object(db, "DATA", Path(self.tmp.name)), \
                mock.patch.object(judge, "FRAMES", Path(self.tmp.name) / "frames"), \
                mock.patch.object(judge, "COVERS", Path(self.tmp.name) / "covers"):
            run.step_reciters(self.con)
            judge.step(self.con)
            resolve.assert_not_called()
            self.assertFalse(fetch.call_args.args[0])

    def test_new_and_unfollowed(self):
        out = self.intake.apply_following(self.con, ["old1", "new1"], 2)
        self.assertEqual((out["added"], out["dropped"]), (["new1"], ["old2"]))
        q = lambda sql, *a: self.con.execute(sql, a).fetchall()
        self.assertEqual(q("SELECT active FROM accounts WHERE handle='old2'")[0][0], 0)
        self.assertEqual(q("SELECT role FROM accounts WHERE handle='new1'")[0][0], "probe")
        self.assertEqual(q("SELECT state FROM items WHERE item_id='tiktok:0'")[0][0], "dropped")
        self.assertEqual(q("SELECT state FROM items WHERE item_id='tiktok:3'")[0][0], "listed")   # old1 untouched
        self.assertEqual([r[0] for r in q("SELECT audio_id FROM audio")], ["P"])   # posted audio is kept
        self.assertFalse(self.audio.exists() or self.bg.exists() or self.video.exists())
        self.assertTrue(self.posted_audio.exists())
        self.assertEqual(q("SELECT COUNT(*) FROM backgrounds")[0][0], 0)

    def test_partial_list_drops_nobody(self):
        out = self.intake.apply_following(self.con, ["old1"], 30)
        self.assertEqual(out["dropped"], [])
        self.assertEqual(self.con.execute("SELECT active FROM accounts WHERE handle='old2'").fetchone()[0], 1)

    def test_failed_wider_poll_keeps_catchup_window_open(self):
        self.con.execute("UPDATE accounts SET backfilled=1")
        first = [{"id": str(i + 100)} for i in range(db.config()["intake"]["new_per_poll"])]
        with mock.patch.object(self.intake, "list_posts", side_effect=[first, RuntimeError("offline")]):
            result = self.intake.poll(self.con, ["old1"])
        self.assertTrue(result["errors"])
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM items").fetchone()[0], 4)
        with mock.patch.object(self.intake, "list_posts", side_effect=[first, first + [{"id": "3"}, {"id": "999"}]]):
            self.assertEqual(self.intake.poll(self.con, ["old1"])["added"], len(first) + 1)

    def test_a_new_account_gives_its_most_viewed_posts_and_no_long_ones(self):
        cfg = db.config()["intake"]
        self.con.execute("UPDATE accounts SET backfilled=0")
        posts = [{"id": str(i + 100), "duration": 40, "view_count": i} for i in range(60)]
        posts.append({"id": "999", "duration": cfg["max_seconds"] + 1, "view_count": 10**9})
        with mock.patch.object(self.intake, "list_posts", return_value=posts) as listing:
            self.assertEqual(self.intake.poll(self.con, ["old1"])["added"], cfg["backfill_per_account"])
            self.assertEqual(listing.call_args.args[1], cfg["backfill_scan"])
            new = {"id": "1000", "duration": 40, "view_count": 0}             # later: whatever is new
            listing.return_value = [new, *posts[:20]]
            self.assertEqual(self.intake.poll(self.con, ["old1"])["added"], 1)
        got = {r[0] for r in self.con.execute("SELECT views FROM items WHERE handle='old1' AND state='listed' AND views>0")}
        self.assertEqual(got, set(range(60 - cfg["backfill_per_account"], 60)))
        self.assertIn("outside", self.con.execute("SELECT reason FROM items WHERE item_id='tiktok:999'").fetchone()[0])

    def test_a_new_follow_is_fetched_without_waiting_for_the_next_full_poll(self):
        self.con.execute("UPDATE accounts SET backfilled=1")
        self.intake.apply_following(self.con, ["old1", "old2", "new1"], 3)
        with mock.patch.object(self.intake, "list_posts", return_value=[{"id": "500", "duration": 40}]) as listing:
            run.step_poll_new(self.con)
            self.assertEqual(listing.call_args.args, ("new1", db.config()["intake"]["probe_posts"]))
            run.step_poll_new(self.con)                                      # probed: nothing more to list yet
            listing.assert_called_once()
            self.con.execute("UPDATE accounts SET role='recitation' WHERE handle='new1'")
            run.step_poll_new(self.con)                                      # recognised: its popular posts
            self.assertEqual(listing.call_args.args[1], db.config()["intake"]["backfill_scan"])
            self.assertEqual(self.intake.unfetched(self.con), ["new1"])      # nothing but what the first look had: cut off?
            listing.return_value = [{"id": "500", "duration": 40}, {"id": "400", "duration": 40}]
            run.step_poll_new(self.con)
        self.assertEqual(self.intake.unfetched(self.con), [])
        self.con.execute("UPDATE accounts SET backfilled=0, short_at=? WHERE handle='new1'", (time.time() - 7 * 3600,))
        with mock.patch.object(self.intake, "list_posts", return_value=listing.return_value):
            run.step_poll_new(self.con)                                      # asked for hours: it has no more
        self.assertEqual(self.intake.unfetched(self.con), [])
        self.assertEqual(run._last(self.con, "poll"), 0)                     # the full poll keeps its own clock

    def test_an_account_is_what_its_newest_posts_are(self):
        def role(*newest_first, was="recitation"):
            self.con.execute("DELETE FROM items WHERE handle='old1'")
            self.con.execute("UPDATE accounts SET role=?, backfilled=1 WHERE handle='old1'", (was,))
            for n, kind in enumerate(newest_first):
                self.con.execute("INSERT INTO items(item_id,platform,handle,url,state,kind,posted_at,created_at,updated_at) "
                                 "VALUES(?,'tiktok','old1','u','sorted',?,?,1,1)", (f"tiktok:r{n}", kind, 1000 - n))
            self.intake.settle_roles(self.con)
            return tuple(self.con.execute("SELECT role, backfilled FROM accounts WHERE handle='old1'").fetchone())
        self.assertEqual(role(*["none"] * 10, "recitation"), ("other", 1))            # stopped posting Quran
        self.assertEqual(role(*["none"] * 4, *["background"] * 6, "recitation"), ("background", 1))
        self.assertEqual(role(*["background"] * 5, "recitation", was="background"), ("recitation", 1))
        self.assertEqual(role(*["background"] * 6, "review", "background", was="background"), ("background", 1))
        self.assertEqual(role("review", "none", "none", was="probe"), ("recitation", 0))
        self.assertEqual(role(*["none"] * 3), ("recitation", 1))                      # too few to change it
        self.assertEqual(role("recitation", *["none"] * 4, was="probe"), ("recitation", 0))

    def test_a_flagged_video_is_taken_back_and_its_evidence_kept(self):
        import records
        job = Path(self.tmp.name) / "jobA"
        job.mkdir()
        (job / "quality.json").write_text("{}")
        with mock.patch.object(records, "REVIEW", Path(self.tmp.name) / "review"):
            folder = records.flag(self.con, "R.mp4", "a repeat is missing")
        self.assertTrue(all((folder / n).exists() for n in ("a.opus", "quality.json", "reason.json")))
        self.assertFalse(self.video.exists() or self.audio.exists() or job.exists())
        self.assertEqual(self.con.execute("SELECT state FROM renders WHERE render_id='R'").fetchone()[0], "failed")
        self.assertIsNone(self.con.execute("SELECT 1 FROM audio WHERE audio_id='A'").fetchone())

    def test_a_photo_posts_mp3_is_kept_as_it_is(self):
        import media
        heard = lambda f: subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-f", "f32le", "-"],
                                         check=True, capture_output=True).stdout
        for name, rate, kept in (("steady", ["-b:a", "128k", "-write_xing", "0"], ".mp3"), ("changing", ["-q:a", "4"], None)):
            src, base = Path(self.tmp.name) / f"{name}.mp3", Path(self.tmp.name) / f"{name}-out"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=4", "-f", "lavfi", "-i", "anoisesrc=d=4",
                            "-filter_complex", "[0][1]concat=v=0:a=1", "-ac", "2", *rate, str(src)], check=True)
            info = media.probe(src)
            out = media.library_audio(src, base, info)
            self.assertLess(abs(media.probe(out)["audio_duration"] - info["audio_duration"]), .11, name)
            if kept:
                self.assertEqual(out.suffix, kept)
                self.assertEqual(heard(out), heard(src))

    def test_a_copy_that_does_not_play_is_re_encoded(self):
        import media
        src, base = Path(self.tmp.name) / "s.mp4", Path(self.tmp.name) / "s-out"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=2", "-ac", "2", "-c:a", "aac",
                        "-b:a", "96k", str(src)], check=True)
        info = media.probe(src)
        self.assertEqual(media.library_audio(src, base, info).suffix, ".m4a")
        real = media.run
        def broken(args):
            if "null" in args:
                raise RuntimeError("Input channel layout is not supported")
            return real(args)
        with mock.patch.object(media, "run", broken):
            self.assertEqual(media.library_audio(src, base, info).suffix, ".opus")
        self.assertFalse(base.with_suffix(".m4a").exists())

    def test_a_dark_post_gets_a_dark_background(self):
        import compose
        look = lambda b, w: json.dumps({"grade": {"brightness": b, "contrast": 40, "saturation": 90, "warmth": w}})
        vibe = lambda x: json.dumps({"embedding": [x, (1 - x * x) ** .5]})
        for key, similar, brightness in (("day", .99, 170), ("night", .95, 30)):
            path = Path(self.tmp.name) / f"{key}.mp4"
            path.write_bytes(b"x")
            self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,bytes,created_at,judged,vibe,width,height) "
                             "VALUES(?,'tiktok:1','old1',?,60,?,1,1,1,?,1080,1920)", (key, str(path), look(brightness, 0), vibe(similar)))
        audio = dict(audio_id="A", item_id="tiktok:1", own_picture=None, own_judged=0, uses=0, duration=20, reciter=None)
        for post, want in ((25, "night"), (180, "day")):
            audio["vibe"] = json.dumps(json.loads(vibe(1.0)) | json.loads(look(post, 0)))
            rng = mock.Mock(uniform=lambda a, b: 0)
            self.assertEqual(compose.plan_picture(self.con, audio, db.config(), rng)["ids"], [want])

    def test_a_resting_background_beats_an_empty_slot(self):
        import compose
        with mock.patch.object(compose, "playable", side_effect=lambda path, seconds, title=0: seconds), \
                mock.patch.object(compose, "_make", return_value={"render_id": "x"}), \
                mock.patch.object(compose, "plan_picture", side_effect=lambda c, a, f, r, step: {"kind": "single"} if step else None) as plan:
            self.assertTrue(compose.make_one(self.con))
            self.assertEqual([c.args[4] for c in plan.call_args_list], [0, 1])

    def test_only_far_too_quiet_or_loud_sound_is_changed(self):
        import media
        def gain(level, extra=""):
            path = Path(self.tmp.name) / "tone.wav"
            media.run(["-f", "lavfi", "-i", f"sine=440:d=4,volume={level}dB{extra}", str(path)])
            return media.level_gain(path)
        self.assertEqual(gain(6), 0)                                        # usual level: untouched
        self.assertGreater(gain(-20), 15)
        self.assertAlmostEqual(gain(16), -10, delta=2)                      # as loud as the loudest posts: down to the usual
        click = ",volume=enable='lt(t,0.01)':volume=60dB"
        self.assertLess(gain(-20, click), 1)                                # a loud moment leaves no room
        self.assertEqual(gain(-200), 0)                                     # silence

    def test_bad_render_waits_before_retry(self):
        import compose
        with mock.patch.object(compose, "plan_picture", return_value={"kind": "single"}), \
                mock.patch.object(compose, "playable", side_effect=lambda path, seconds, title=0: seconds), \
                mock.patch.object(compose, "_make", side_effect=RuntimeError("bad checksum")) as attempt:
            self.assertIsNone(compose.make_one(self.con))
            self.assertIsNone(compose.make_one(self.con))
            attempt.assert_called_once()

    def test_unreported_account_does_not_count_as_hidden(self):
        with self.assertRaises(ValueError):
            self.intake.apply_following(self.con, [], 0)
        out = self.intake.apply_following(self.con, ["old1", "old1"], 2)
        self.assertEqual(out["dropped"], [])
        self.assertTrue(self.video.exists())
        self.assertEqual(run._last(self.con, "follow"), 0)

    def test_cover_failure_still_requires_full_screening(self):
        import judge
        self.con.execute("UPDATE accounts SET role='background' WHERE handle='old2'")
        with mock.patch.object(self.intake, "fetch_covers", return_value={}), \
                mock.patch.object(judge, "COVERS", Path(self.tmp.name) / "covers"):
            self.assertEqual(judge.prescreen(self.con)["unavailable"], 1)
        self.assertEqual(tuple(self.con.execute("SELECT state,cover FROM items WHERE item_id='tiktok:0'").fetchone()),
                         ("listed", "unavailable"))

    def test_refollow_comes_back(self):
        self.intake.apply_following(self.con, ["old1"], 1)
        out = self.intake.apply_following(self.con, ["old1", "old2"], 2)
        self.assertEqual(out["back"], ["old2"])
        row = self.con.execute("SELECT active, backfilled FROM accounts WHERE handle='old2'").fetchone()
        self.assertEqual(tuple(row), (1, 0))
        self.assertEqual(self.con.execute("SELECT state FROM items WHERE item_id='tiktok:0'").fetchone()[0], "listed")

    def test_one_missing_day_is_no_unfollow(self):
        self.con.execute("UPDATE accounts SET missing_at=NULL")
        self.assertEqual(self.intake.apply_following(self.con, ["old1"], 1)["dropped"], [])
        self.con.execute("UPDATE accounts SET missing_at=missing_at-90000 WHERE missing_at IS NOT NULL")
        self.assertEqual(self.intake.apply_following(self.con, ["old1", "old2"], 2)["dropped"], [])      # back: forgotten
        self.assertEqual(self.intake.apply_following(self.con, ["old1"], 1)["dropped"], [])

    def test_accounts_listed_without_a_handle_are_kept_and_renamed_ones_followed(self):
        self.con.execute("UPDATE accounts SET uid=CASE handle WHEN 'old1' THEN '11' ELSE '22' END")
        out = self.intake.apply_following(self.con, ["fresh"], 2, hidden={"22"}, ids={"fresh": "11"})
        self.assertEqual((out["added"], out["dropped"]), ([], []))
        self.assertEqual({tuple(r) for r in self.con.execute("SELECT handle, role, active FROM accounts")},
                         {("fresh", "recitation", 1), ("old2", "recitation", 1)})
        self.assertEqual(self.con.execute("SELECT handle FROM items WHERE item_id='tiktok:3'").fetchone()[0], "fresh")
        self.con.execute("UPDATE accounts SET uid=NULL")         # ids not known yet: no telling who the hidden one is
        self.assertEqual(self.intake.apply_following(self.con, ["fresh"], 2, hidden={"22"})["dropped"], [])

    def test_an_unfollow_keeps_what_a_platform_already_has(self):
        self.con.execute("INSERT INTO posts(render_id,platform,state,posted_at) VALUES('R','instagram','posted',1)")
        self.intake.apply_following(self.con, ["old1"], 1)
        self.assertEqual(self.con.execute("SELECT state FROM renders WHERE render_id='R'").fetchone()[0], "expired")
        self.assertTrue(self.con.execute("SELECT 1 FROM audio WHERE audio_id='A'").fetchone())
        self.assertFalse(self.video.exists())

    def test_an_outage_never_empties_the_queue(self):
        def state():
            return tuple(self.con.execute("SELECT state, attempts FROM items WHERE item_id='tiktok:3'").fetchone())
        for _ in range(20):
            self.intake.fail(self.con, "tiktok:3", "work", "offline")
        self.assertEqual(state(), ("listed", 0))
        for n in range(4):                    # others get through and this one does not: the post is the problem
            self.con.execute("UPDATE items SET updated_at=? WHERE item_id='tiktok:1'", (time.time() + 60,))
            self.intake.fail(self.con, "tiktok:3", "work", "gone")
        self.assertEqual(state(), ("failed", 4))
        self.con.execute("UPDATE items SET state='listed', attempts=1 WHERE item_id='tiktok:3'")
        self.con.execute("UPDATE items SET reason='same recording as tiktok:9', updated_at=?", (time.time() + 60,))
        self.intake.fail(self.con, "tiktok:3", "engine", "no GPU")      # what got through needed no GPU
        self.assertEqual(state(), ("listed", 1))

    def test_an_outage_is_not_a_poll(self):
        with mock.patch.object(self.intake, "list_posts", side_effect=RuntimeError("offline")), self.assertRaises(RuntimeError):
            self.intake.poll(self.con)
        self.assertEqual(run._last(self.con, "poll"), 0)

    def test_an_empty_or_short_listing_is_asked_again(self):
        with mock.patch.object(self.intake, "list_posts", return_value=[]):
            self.assertTrue(self.intake.poll(self.con, ["old1"])["errors"])
        self.assertEqual(self.con.execute("SELECT backfilled FROM accounts WHERE handle='old1'").fetchone()[0], 0)
        self.con.execute("UPDATE accounts SET backfilled=1, polled_at=?", (time.time() - 3600,))
        for n in range(20):
            self.con.execute("INSERT INTO items(item_id,platform,handle,url,state,created_at,updated_at) VALUES(?,'tiktok','old1','u','sorted',1,1)", (f"tiktok:k{n}",))
        with mock.patch.object(self.intake, "list_posts", return_value=[{"id": f"n{n}"} for n in range(5)]):
            self.assertTrue(self.intake.poll(self.con, ["old1"])["errors"])
        with mock.patch.object(self.intake, "list_posts", return_value=[{"id": f"n{n}"} for n in range(5)] + [{"id": f"k{n}"} for n in range(5)]):
            self.assertEqual(self.intake.poll(self.con, ["old1"])["added"], 5)

    def test_a_post_newer_than_the_first_look_is_taken_whatever_its_views(self):
        self.con.execute("UPDATE accounts SET backfilled=0, polled_at=1000")
        posts = [{"id": str(i), "view_count": 1000, "timestamp": 500} for i in range(100, 160)] + [{"id": "new", "view_count": 1, "timestamp": 2000}]
        with mock.patch.object(self.intake, "list_posts", return_value=posts):
            self.intake.poll(self.con, ["old1"])
        self.assertEqual(self.con.execute("SELECT state FROM items WHERE item_id='tiktok:new'").fetchone()[0], "listed")

    def test_audio_that_does_not_play_is_fetched_again_and_blocks_nothing(self):
        import repost
        self.con.execute("DELETE FROM renders WHERE audio_id='A'")
        with mock.patch.object(repost, "fingerprint", side_effect=lambda p: np.zeros(50, np.uint32) if p == self.posted_audio else subprocess.run(["false"], check=True)):
            repost.backfill(self.con)
        self.assertEqual(self.con.execute("SELECT state FROM items WHERE item_id='tiktok:1'").fetchone()[0], "listed")
        self.assertEqual([r[0] for r in self.con.execute("SELECT audio_id FROM audio")], ["P"])
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM heard").fetchone()[0], 1)

    def test_a_background_with_a_broken_look_stops_nothing(self):
        import compose
        good = json.dumps({"embedding": [1.0, 0.0]})
        for key, vibe in (("bad", None), ("good", good)):
            path = Path(self.tmp.name) / f"{key}.mp4"
            path.write_bytes(b"x")
            self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,bytes,created_at,judged,vibe,width,height) "
                             "VALUES(?,'tiktok:1','old1',?,60,'{}',1,1,1,?,1080,1920)", (key, str(path), vibe))
        audio = dict(audio_id="A", item_id="tiktok:1", own_picture=None, own_judged=0, uses=0, duration=20, reciter=None, vibe=good)
        self.assertEqual(compose.plan_picture(self.con, audio, db.config(), random.Random(1))["ids"], ["good"])
        self.assertEqual(self.con.execute("SELECT judged FROM backgrounds WHERE bg_id='bad'").fetchone()[0], 0)

    def test_every_neighbour_in_a_joined_picture_fits(self):
        import compose
        look = json.dumps({"grade": {"brightness": 90, "contrast": 40, "saturation": 90, "warmth": 0}})
        self.con.execute("DELETE FROM backgrounds")
        # A fits B and C; B and C do not fit each other; D is A posted twice.
        for key, deg, dur in (("A", 0, 10.0), ("B", 25, 10.5), ("C", -25, 11.0), ("D", 0.1, 10.0)):
            path = Path(self.tmp.name) / f"{key}.mp4"
            path.write_bytes(b"x")
            r = np.radians(deg)
            self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,bytes,created_at,judged,vibe,width,height) "
                             "VALUES(?,'tiktok:1',?,?,?,?,1,1,1,?,1080,1920)",
                             (key, "old1", str(path), dur, look, json.dumps({"embedding": [float(np.cos(r)), float(np.sin(r))]})))
        audio = dict(audio_id="A", item_id="tiktok:1", own_picture=None, own_judged=0, uses=0, duration=25, reciter=None,
                     vibe=json.dumps({"embedding": [1.0, 0.0]}))
        plan = compose.plan_picture(self.con, audio, db.config(), mock.Mock(uniform=lambda a, b: 0), 3)
        for x, y in zip(plan["ids"] if plan else [], (plan["ids"] if plan else [])[1:]):
            self.assertNotIn({x, y}, ({"B", "C"}, {"A", "D"}))
        self.assertFalse(plan and {"A", "D"} <= set(plan["ids"]))

        # A cut preserves all of the second shot. A repeated chain needs its own transition back to A.
        rng = mock.Mock(uniform=lambda a, b: 0)
        audio["duration"] = 18.1
        short = compose.plan_picture(self.con, audio, db.config(), rng, 3)
        self.assertEqual(short["transitions"], ["cut"])
        self.con.execute("UPDATE backgrounds SET vibe=? WHERE bg_id='C'",
                         (json.dumps({"embedding": [float(np.cos(.18)), float(np.sin(.18))]}),))
        audio["duration"] = 50
        twice = compose.plan_picture(self.con, audio, db.config(), rng, 3)
        self.assertEqual(twice["ids"][:3], twice["ids"][3:])
        self.assertEqual(twice["transitions"], ["dissolve", "dissolve", "cut", "dissolve", "dissolve"])

    def test_the_longest_recitation_of_a_verse_is_the_one_used(self):
        import repost
        self.con.execute("DELETE FROM renders")
        repost._words_said.cache_clear()
        for key, words, seconds in (("A", 10, 30), ("P", 37, 44)):
            job = Path(self.tmp.name) / f"job{key}"
            job.mkdir()
            (job / "alignment.json").write_text(json.dumps({"words": [{"key": "2:286", "word": n} for n in range(words)]}))
            self.con.execute("UPDATE audio SET verses='[\"2:286\"]', reciter='X', duration=? WHERE audio_id=?", (seconds, key))
        repost.tag_repeats(self.con)
        self.assertEqual(dict(self.con.execute("SELECT audio_id, repeat_of FROM audio").fetchall()), {"A": "P", "P": None})
        self.con.execute("UPDATE audio SET duration=500 WHERE audio_id='P'")          # too long to be used itself
        repost.tag_repeats(self.con)
        self.assertEqual(dict(self.con.execute("SELECT audio_id, repeat_of FROM audio").fetchall()), {"A": None, "P": "A"})
        (Path(self.tmp.name) / "jobP" / "alignment.json").write_text(json.dumps({"words": [{"key": "2:286", "word": n} for n in range(20, 40)]}))
        repost._words_said.cache_clear()
        repost.tag_repeats(self.con)                                              # another part of the long verse
        self.assertEqual(dict(self.con.execute("SELECT audio_id, repeat_of FROM audio").fetchall()), {"A": None, "P": None})


class Unattended(unittest.TestCase):
    """What months without anyone looking bring."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.con = db.connect(Path(self.tmp.name) / "t.sqlite3")
        self.addCleanup(self.con.close)
        self.cfg = db.config()
        self.cfg["publish"].update(enabled=True, schedule_days=0, platforms=["tiktok", "instagram"], slots={"tiktok": ["12:00", "20:00"], "instagram": ["12:00", "20:00"]})
        self.day = datetime(2026, 12, 19, 12, 5, tzinfo=ZoneInfo(self.cfg["timezone"]))
        import posting
        for patch in (mock.patch.object(db, "config", return_value=self.cfg), mock.patch.object(posting, "step_publish")):
            patch.start()
            self.addCleanup(patch.stop)

    def ready(self, key, created=0):
        Slots.ready(self, self.con, self.tmp.name, key)
        self.con.execute("UPDATE renders SET created_at=? WHERE render_id=?", (created, key))

    def test_videos_made_before_posting_was_on_reach_every_platform(self):
        import gc_flow
        old = self.day.timestamp() - 20 * 86400
        self.ready("r1", old)
        self.con.execute("INSERT INTO posts(render_id,platform,state,posted_at) VALUES('r1','tiktok','posted',?)", (time.time(),))
        self.con.execute("INSERT INTO posts(render_id,platform,state) VALUES('r1','instagram','failed')")
        with mock.patch.object(db, "DATA", Path(self.tmp.name) / "flow"), mock.patch.object(db, "ROOT", Path(self.tmp.name)):
            gc_flow.collect(self.con)
        self.assertEqual(self.con.execute("SELECT state FROM renders").fetchone()[0], "ready")

    def test_a_full_library_makes_room_for_new_posts(self):
        import gc_flow
        root = Path(self.tmp.name)
        folder = root / "flow" / "library"
        folder.mkdir(parents=True)
        for n in range(200):
            path = folder / f"{n}.mp4"
            path.write_bytes(b"x" * 1000)
            self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,bytes,created_at) VALUES(?,'i','h',?,9,'{}',1000,?)", (str(n), str(path), n))
        self.cfg["storage_cap_gb"] = 190_000 / gc_flow.GB
        with mock.patch.object(db, "DATA", root / "flow"), mock.patch.object(db, "ROOT", root):
            used = gc_flow.collect(self.con)["usage"]["total"]
        self.assertLessEqual(used, 0.95 * 190_000)
        self.assertFalse((folder / "0.mp4").exists())
        self.assertTrue((folder / "199.mp4").exists())

    def test_a_full_disk_still_reaches_the_cleaning(self):
        import gc_flow
        self.con.execute("PRAGMA max_page_count=1")
        with mock.patch.object(run, "step_follow", side_effect=lambda c: db.log(c, "x", "y" * 2000 * 50)), \
                mock.patch.object(db, "log", side_effect=sqlite3.OperationalError("database or disk is full")), \
                mock.patch.multiple(run, step_poll=mock.DEFAULT, step_poll_new=mock.DEFAULT, step_prescreen=mock.DEFAULT, step_work=mock.DEFAULT,
                                    step_judge=mock.DEFAULT, step_reciters=mock.DEFAULT, step_compose=mock.DEFAULT), \
                mock.patch.object(gc_flow, "collect") as clean:
            run.tick(self.con)
        clean.assert_called_once()

    def test_an_imitation_names_nobody_and_a_contradicted_hashtag_neither(self):
        audio = {"verses": '["48:29"]', "item_id": "x"}
        say = lambda name: (lambda a, named=None, labelled=False: None if named else (name, f"says {name}"))  # noqa: E731
        name = lambda caption, voice=None, copy=None: reciter.resolve(None, audio, {"caption": caption, "url": ""}, None, allow_comments=False, by_voice=say(voice), by_repost=say(copy))[0]  # noqa: E731
        self.assertIsNone(name("Surah Al-Fath [48:29] - Imitation of Sheikh Maher Al Muaiqly", "Maher Al Muaiqly"))
        tag = "#yasser_al_dosari"
        yasser = name(tag, reciter.from_caption(tag, [])[0])
        self.assertTrue(yasser)
        self.assertIsNone(name(tag, "Maher Al Muaiqly"))
        self.assertIsNone(name(tag, None, "Maher Al Muaiqly"))
        self.assertEqual(name(tag, "Maher Al Muaiqly", "Maher Al Muaiqly"), "Maher Al Muaiqly")

    # What the second audit found (22 December 2026)

    def test_an_incomplete_following_list_is_not_read_again_every_tick(self):
        self.con.execute("INSERT INTO events VALUES(?,'poll','info','x')", (time.time(),))
        stub = {f"step_{n}": mock.DEFAULT for n in ("poll", "poll_new", "prescreen", "work", "judge", "reciters", "compose")}
        partly = lambda con: db.log(con, "follow", "30 of 55 followed accounts read", "warn")  # noqa: E731
        with mock.patch.object(run, "step_follow", side_effect=partly) as follow, \
                mock.patch.multiple(run, **stub), mock.patch("gc_flow.collect"):
            run.tick(self.con)
            run.tick(self.con)
            follow.assert_called_once()
            self.con.execute("UPDATE events SET at=at-7*3600 WHERE step='follow'")
            run.tick(self.con)
        self.assertEqual(follow.call_count, 2)

    def test_a_challenge_stops_everything_signed_in_until_the_user_has_been_there(self):
        import browser
        import posting
        self.con.execute("INSERT INTO events VALUES(?,'poll','info','x')", (time.time(),))
        stub = {f"step_{n}": mock.DEFAULT for n in ("poll", "poll_new", "prescreen", "work", "judge", "reciters", "compose")}
        with mock.patch.object(run, "step_follow", side_effect=browser.Challenge("TikTok asked for a sign-in")) as follow, \
                mock.patch.multiple(run, **stub), mock.patch("gc_flow.collect"):
            run.tick(self.con)
            self.assertIn("following", posting.trouble(self.con))
            self.con.execute("DELETE FROM events")
            run.tick(self.con)
            follow.assert_called_once()
            self.assertEqual(posting.step_publish.call_count, 2)               # posting does not need that sign-in
            posting.looked_at(self.con, "following")
            run.tick(self.con)
        self.assertEqual(follow.call_count, 2)

    def test_the_following_list_is_read_as_the_right_account_only(self):
        import browser
        page = mock.MagicMock(url="https://www.tiktok.com/@mine", frames=[])
        for html, right in (('"webapp.app-context":{"user":{"uniqueId":"mine"}},"x":{"uniqueId":"other"}', True), ("", True),
                            ('"webapp.app-context":{"user":{"uniqueId":"other"}},"x":{"uniqueId":"mine"}', False)):
            page.content.return_value = html
            if right:
                browser.guard(page, "mine")
            else:
                with self.assertRaises(browser.Challenge):
                    browser.guard(page, "mine")

    def account(self, handle, role="recitation", **more):
        cols = {"platform": "tiktok", "handle": handle, "source": "following", "added_at": 1, "role": role, "backfilled": 1, **more}
        self.con.execute(f"INSERT INTO accounts({','.join(cols)}) VALUES({','.join('?' * len(cols))})", tuple(cols.values()))

    def item(self, key, handle="acc", **more):
        cols = {"item_id": key, "platform": "tiktok", "handle": handle, "url": "u", "state": "sorted", "created_at": 1, "updated_at": 1, **more}
        self.con.execute(f"INSERT INTO items({','.join(cols)}) VALUES({','.join('?' * len(cols))})", tuple(cols.values()))

    def audio(self, key, verses='["2:286"]', **more):
        self.item(f"i-{key}", more.pop("handle", "acc"))
        cols = {"audio_id": key, "item_id": f"i-{key}", "path": f"{self.tmp.name}/{key}.opus", "job_dir": f"{self.tmp.name}/job-{key}", "duration": 30,
                "verses": verses, "surah": 2, "ayah_from": 286, "ayah_to": 286, "bytes": 1, "created_at": 1, "reciter_checked": 1, **more}
        self.con.execute(f"INSERT INTO audio({','.join(cols)}) VALUES({','.join('?' * len(cols))})", tuple(cols.values()))

    def test_posts_that_cannot_be_fetched_do_not_hold_up_new_ones(self):
        import engine_call
        import intake
        self.account("acc")
        self.account("probe", role="probe")
        for n in range(8):
            self.item(f"tiktok:gone{n}", "probe", state="listed")
        fetched = []
        def fetch(item):
            fetched.append(item["item_id"])
            if "gone" in item["item_id"]:
                raise RuntimeError("removed")
            return Path("x"), {}
        with mock.patch.object(intake, "fetch", side_effect=fetch), mock.patch.object(intake, "record", return_value=Path("x")), \
                mock.patch.object(sort, "sort_item", side_effect=lambda con, item, src: con.execute("UPDATE items SET state='sorted', updated_at=? WHERE item_id=?", (time.time(), item["item_id"]))), \
                mock.patch("gc_flow.usage", return_value={"total": 0}), mock.patch.object(engine_call, "stop"), mock.patch("time.time") as clock:
            for n in range(12):
                clock.return_value = 1e9 + n * 30000
                self.item(f"tiktok:new{n}", state="listed", posted_at=n)
                run.step_work(self.con)
        self.assertEqual({r[0] for r in self.con.execute("SELECT state FROM items WHERE item_id LIKE '%new%'")}, {"sorted"})
        self.assertEqual({r[0] for r in self.con.execute("SELECT state FROM items WHERE item_id LIKE '%gone%'")}, {"failed"})

    def test_a_full_gpu_costs_no_tries_and_keeps_the_download(self):
        import engine_call
        import intake
        db.DATA.mkdir(parents=True, exist_ok=True)       # a fresh copy has none, and its disk is measured
        self.account("acc")
        self.item("tiktok:x", state="listed")
        src = Path(self.tmp.name) / "tiktok-x.mp4"
        for n in range(6):
            src.write_bytes(b"video")
            self.item(f"tiktok:ok{n}", updated_at=time.time() + 1e6 * (n + 1), reason="1 audio part(s)")       # others get through
            self.con.execute("UPDATE items SET next_try_at=0 WHERE item_id='tiktok:x'")
            with mock.patch.object(intake, "fetch", return_value=(src, {})), mock.patch.object(engine_call, "stop"), \
                    mock.patch.object(sort, "sort_item", side_effect=engine_call.EngineFault("CUDA out of memory")), \
                    mock.patch("gc_flow.usage", return_value={"total": 0}):
                run.step_work(self.con)
            self.assertTrue(src.exists())
        self.assertEqual(tuple(self.con.execute("SELECT state, attempts FROM items WHERE item_id='tiktok:x'").fetchone()), ("listed", 0))

    def test_a_recitation_stored_before_a_cut_off_is_used_though_its_post_is_gone(self):
        import intake
        self.audio("a")
        self.con.execute("UPDATE items SET state='listed' WHERE item_id='i-a'")
        for n in range(5):
            self.item(f"tiktok:ok{n}", updated_at=time.time() + 1e6 * (n + 1))
            intake.fail(self.con, "i-a", "work", "removed")
        self.assertEqual(tuple(self.con.execute("SELECT state, kind FROM items WHERE item_id='i-a'").fetchone()), ("sorted", "recitation"))

    def test_a_cut_off_unfollow_is_finished_before_anything_else(self):
        import intake
        self.account("gone", active=0)
        self.item("tiktok:x", "gone", state="listed")
        intake.finish_unfollows(self.con)
        self.assertEqual(self.con.execute("SELECT state FROM items WHERE item_id='tiktok:x'").fetchone()[0], "dropped")

    def test_a_time_from_a_wrong_clock_does_not_hold_a_step_back(self):
        with mock.patch("time.time", return_value=4e9):
            db.log(self.con, "poll", "polled")
        self.assertEqual(run._last(self.con, "poll"), 0.0)

    def test_a_dead_caption_judge_costs_no_tries(self):
        import intake
        self.item("tiktok:x", state="listed")
        for n in range(9):
            self.item(f"tiktok:ok{n}", updated_at=time.time() + 100 * n + 100)       # others get through
            intake.fail(self.con, "tiktok:x", "captions", "no GPU memory")
        self.assertEqual(tuple(self.con.execute("SELECT state, attempts FROM items WHERE item_id='tiktok:x'").fetchone()), ("listed", 0))

    def test_what_was_shown_is_remembered_when_its_audio_leaves(self):
        import compose
        self.account("acc")
        near = json.dumps([1.0, 0.0])
        self.audio("short", reciter="X", voice=near)
        self.con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at) VALUES('r','short','[]','',30,'c','expired',0,?)", (time.time(),))
        self.con.execute("INSERT INTO posts(render_id,platform,state) VALUES('r','tiktok','claimed')")
        self.audio("long", reciter="X", voice=json.dumps([0.6, 0.8]))               # one name, voices 0.60 alike: still the same
        self.assertEqual(compose.pick_audios(self.con, self.cfg | {"library": {"audio_cooldown_days": 30}}), [])
        db.forget_audio(self.con, "short")
        self.assertEqual(compose.pick_audios(self.con, self.cfg | {"library": {"audio_cooldown_days": 30}}), [])

    def test_unfollowing_a_scenery_account_keeps_the_history_of_its_videos(self):
        import intake
        self.account("acc")
        self.account("scenes", role="background")
        self.audio("a")
        path = Path(self.tmp.name) / "bg.mp4"
        path.write_bytes(b"x")
        self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,bytes,created_at) VALUES('b','i','scenes',?,9,'{}',1,1)", (str(path),))
        Slots.ready(self, self.con, self.tmp.name, "r")
        self.con.execute("UPDATE renders SET audio_id='a', backgrounds='[\"b\"]'")
        self.con.execute("INSERT INTO posts(render_id,platform,state,posted_at) VALUES('r','tiktok','posted',1)")
        intake.drop_account(self.con, "scenes")
        self.assertEqual(self.con.execute("SELECT state FROM renders").fetchone()[0], "expired")

    def test_a_nameless_sighting_ends_an_absence_and_a_recycled_handle_inherits_nothing(self):
        import intake
        self.account("old", uid="11", missing_at=1, reciter="X")
        self.account("other", uid="22")
        self.assertEqual(intake.apply_following(self.con, ["other"], 2, hidden={"11"}, ids={"other": "22"})["dropped"], [])
        self.assertEqual(intake.apply_following(self.con, ["other"], 1, ids={"other": "22"})["dropped"], [])
        out = intake.apply_following(self.con, ["old", "other"], 2, ids={"old": "33", "other": "22"})
        self.assertEqual(out["added"], ["old"])
        self.assertEqual({tuple(r) for r in self.con.execute("SELECT handle, uid, reciter FROM accounts WHERE handle LIKE 'old%'")},
                         {("old", "33", None), ("old~11", "11", "X")})

    def test_posts_of_whoever_took_a_handle_are_not_taken(self):
        import intake
        self.account("old", uid="11", role="recitation", backfilled=1)
        post = {"id": "9", "duration": 30, "timestamp": 1, "uploader_id": "33"}
        with mock.patch.object(intake, "list_posts", return_value=[post]):
            intake.poll(self.con, ["old"])
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM items WHERE item_id='tiktok:9'").fetchone()[0], 0)
        with mock.patch.object(intake, "list_posts", return_value=[{**post, "uploader_id": "11"}]):
            intake.poll(self.con, ["old"])
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM items WHERE item_id='tiktok:9'").fetchone()[0], 1)

    def test_a_file_over_the_limit_is_refused_even_when_its_length_was_not_announced(self):
        import intake
        item = {"item_id": "tiktok:5", "url": "u"}
        def download(cmd, **kw):
            (Path(self.tmp.name) / "tiktok-5.mp4").write_bytes(b"x" * (size))
            return mock.Mock(returncode=0, stdout="", stderr="")
        limit = json.loads(json.dumps(db.config()))
        limit["intake"]["max_download_mb"] = 1
        with mock.patch.object(intake, "DOWNLOADS", Path(self.tmp.name)), mock.patch.object(db, "config", return_value=limit), \
                mock.patch.object(intake.subprocess, "run", side_effect=download):
            size = 1024 ** 2 + 1
            self.assertRaises(intake.TooLarge, intake.fetch, item)
            self.assertEqual(list(Path(self.tmp.name).glob("tiktok-5*")), [])
            size = 1024 ** 2
            self.assertEqual(intake.fetch(item)[0].name, "tiktok-5.mp4")

    def test_a_cut_off_list_with_a_pinned_post_is_not_the_whole_list(self):
        import intake
        self.account("acc", polled_at=time.time() - 3600)
        for n in range(20):
            self.item(f"tiktok:k{n}")
        cut = [{"id": "k0"}] + [{"id": f"n{n}"} for n in range(14)]
        with mock.patch.object(intake, "list_posts", return_value=cut):
            self.assertTrue(intake.poll(self.con, ["acc"])["errors"])
        whole = [{"id": "k0"}] + [{"id": f"n{n}"} for n in range(20)] + [{"id": f"k{n}"} for n in range(1, 10)]
        with mock.patch.object(intake, "list_posts", side_effect=lambda h, limit: whole[:limit]):
            self.assertEqual(intake.poll(self.con, ["acc"])["added"], 20)

    def test_a_full_disk_sets_no_recitation_aside(self):
        import compose
        with mock.patch("shutil.disk_usage", return_value=mock.Mock(free=10 ** 8)), mock.patch.object(compose, "make_one") as make:
            self.assertEqual(run.step_compose(self.con, 2), 0)
        make.assert_not_called()

    def test_a_post_whose_stored_twin_is_damaged_takes_its_place(self):
        import hashlib

        import engine_call
        import media
        import repost
        self.account("acc")
        digest = hashlib.sha256(b"sound").hexdigest()
        self.audio(digest)                                                   # its file is gone
        self.item("copy", state="listed")
        sound = Path(self.tmp.name) / "new.opus"
        sound.write_bytes(b"sound")
        with mock.patch.object(media, "probe", return_value={"audio": True, "video": False, "duration": 20, "offset": 0}), \
                mock.patch.object(media, "library_audio", return_value=sound), mock.patch.object(repost, "fingerprint", return_value=np.zeros(9, "u4")), \
                mock.patch.object(engine_call, "run", side_effect=engine_call.EngineFault("reached the engine")):
            with self.assertRaisesRegex(engine_call.EngineFault, "reached the engine"):
                sort.sort_item(self.con, dict(self.con.execute("SELECT * FROM items WHERE item_id='copy'").fetchone()), Path("x"))
        self.assertEqual(self.con.execute("SELECT state FROM items WHERE item_id=?", (f"i-{digest}",)).fetchone()[0], "listed")
        self.assertIsNone(self.con.execute("SELECT 1 FROM audio").fetchone())

    def library_piece(self, sound=b"sound"):
        """A recitation with its job, as intake leaves it."""
        import hashlib
        root = Path(self.tmp.name)
        key = hashlib.sha256(sound).hexdigest()
        path, job = root / f"{key[:9]}.opus", root / f"job-{key[:9]}"
        path.write_bytes(sound)
        job.mkdir()
        (job / "subtitles.ass").write_text("x")
        (job / "job.json").write_text(json.dumps({"subtitlesSha256": hashlib.sha256(b"x").hexdigest()}))
        (job / "quality.json").write_text("{}")
        (job / "alignment.json").write_text('{"cards": [1]}')
        self.audio(key, path=str(path), job_dir=str(job))
        return dict(self.con.execute("SELECT * FROM audio WHERE audio_id=?", (key,)).fetchone())

    def test_a_damaged_job_is_made_again_from_the_stored_sound(self):
        import compose
        import intake
        self.account("acc")
        for n, name in enumerate(("job.json", "quality.json", "alignment.json", "subtitles.ass")):
            audio = self.library_piece(b"sound%d" % n)
            with mock.patch.object(intake, "DOWNLOADS", Path(self.tmp.name) / "downloads"):
                compose.drop_damaged(self.con, audio, None)
                self.assertTrue(self.con.execute("SELECT 1 FROM audio WHERE audio_id=?", (audio["audio_id"],)).fetchone())   # whole: stays
                (Path(audio["job_dir"]) / name).unlink()
                compose.drop_damaged(self.con, audio, None)
                item = dict(self.con.execute("SELECT * FROM items WHERE item_id=?", (audio["item_id"],)).fetchone())
                self.assertEqual(item["state"], "listed", name)
                with mock.patch("subprocess.run", side_effect=AssertionError("the post may be gone")):
                    self.assertEqual(intake.fetch(item)[0].read_bytes(), b"sound%d" % n)
        self.assertIsNone(self.con.execute("SELECT 1 FROM audio").fetchone())

    def test_damaged_files_leave_and_healthy_ones_never_do(self):
        import hashlib

        import compose
        import intake
        import media
        self.account("acc")
        audio = self.library_piece()
        for key in ("good", "bad"):
            path = Path(self.tmp.name) / f"{key}.mp4"
            path.write_bytes(key.encode())
            self.item(f"i-{key}")
            self.con.execute("INSERT INTO backgrounds(bg_id,item_id,handle,path,duration,look,bytes,created_at) VALUES(?,?,'acc',?,1,'{}',1,1)",
                             (hashlib.sha256(key.encode()).hexdigest()[:16], f"i-{key}", str(path)))
        ids = [r[0] for r in self.con.execute("SELECT bg_id FROM backgrounds")]
        (Path(self.tmp.name) / "bad.mp4").write_bytes(b"ba")
        state = lambda: dict(self.con.execute("SELECT item_id, state FROM items").fetchall())  # noqa: E731
        with mock.patch.object(media, "sha256", side_effect=BlockingIOError("too many processes")):
            self.assertEqual(compose.drop_damaged(self.con, audio, {"kind": "joined", "ids": ids}), 0)
        self.assertEqual(set(state().values()), {"sorted"})
        self.assertEqual(compose.drop_damaged(self.con, audio, {"kind": "joined", "ids": ids}), 1)
        self.assertEqual(state(), {audio["item_id"]: "sorted", "i-good": "sorted", "i-bad": "listed"})
        Path(audio["path"]).write_bytes(b"soun")
        with mock.patch.object(intake, "DOWNLOADS", Path(self.tmp.name) / "downloads"):
            compose.drop_damaged(self.con, audio, None)
        self.assertEqual(state()[audio["item_id"]], "listed")
        self.assertFalse((Path(self.tmp.name) / "downloads").exists())                     # nothing sound to keep

    # What the third audit found (22 December 2026)

    def test_a_cut_off_list_after_days_offline_is_not_the_whole_list(self):
        import intake
        self.account("acc", role="background", polled_at=time.time() - 4 * 86400)
        for n in range(20):
            self.item(f"tiktok:k{n}")
        cut = [{"id": f"n{n}"} for n in range(15)]
        with mock.patch.object(intake, "list_posts", return_value=cut):
            self.assertTrue(intake.poll(self.con, ["acc"])["errors"])
            self.assertEqual(self.con.execute("SELECT COUNT(*) FROM items").fetchone()[0], 20)
            self.con.execute("UPDATE accounts SET short_at=short_at-4*86400")              # asked for days: the old ones are gone
            self.assertEqual(intake.poll(self.con, ["acc"])["added"], 15)
        self.assertIsNone(self.con.execute("SELECT short_at FROM accounts").fetchone()[0])

    def test_a_recitation_rests_from_the_day_it_was_shown(self):
        import compose
        self.account("acc")
        self.audio("a", reciter="X", last_used_at=time.time() - 32 * 86400, uses=1)
        self.ready("r-a", created=time.time() - 32 * 86400)
        self.con.execute("UPDATE renders SET audio_id='a', state='expired'")
        self.con.execute("INSERT INTO posts(render_id,platform,state,slot_at,posted_at) VALUES('r-a','tiktok','posted',?1,?1)", (time.time() - 26 * 86400,))
        self.assertEqual(compose.pick_audios(self.con, self.cfg), [])                        # made 32 days ago, shown 26 days ago
        self.con.execute("UPDATE posts SET slot_at=slot_at-5*86400, posted_at=posted_at-5*86400")
        self.assertEqual([a["audio_id"] for a in compose.pick_audios(self.con, self.cfg)], ["a"])

    def test_a_video_is_posted_with_the_name_the_library_has_now(self):
        import posting
        self.account("acc")
        self.audio("a", reciter=None)
        self.ready("r-a")
        self.con.execute("UPDATE renders SET audio_id='a', caption='Surah X 2:286 | Wrong Name'")
        row = dict(self.con.execute("SELECT * FROM renders").fetchone())
        self.con.execute("INSERT INTO posts(render_id,platform,state) VALUES('r-a','instagram','pending')")
        self.assertIn("Wrong Name", posting._named(self.con, row)["caption"])                # its upload is still looked for by that caption
        self.con.execute("DELETE FROM posts")
        self.assertNotIn("Wrong Name", posting._named(self.con, row)["caption"])
        self.assertNotIn("Wrong Name", self.con.execute("SELECT caption FROM renders").fetchone()[0])

    def event(self, days, step, level, message="x"):
        self.con.execute("INSERT INTO events(at,step,level,message) VALUES(?,?,?,?)", (time.time() - days * 86400, step, level, message))

    def test_a_following_list_that_stays_unreadable_is_told(self):
        import posting
        self.event(9, "follow", "info")
        for days in (4, 3.5, 3, 2.5):
            self.event(days, "follow", "error")
        self.assertEqual(posting.trouble(self.con), {})
        self.event(1, "follow", "error")
        self.assertIn("could not be read", posting.trouble(self.con)["following"])
        self.event(0.5, "follow", "warn")                               # read in part: another matter, told after a week
        self.assertEqual(posting.trouble(self.con), {})
        self.event(8, "follow", "warn")
        self.assertIn("in part", posting.trouble(self.con)["following"])
        self.event(0.1, "follow", "info")
        self.assertEqual(posting.trouble(self.con), {})

    def test_an_intake_that_stands_still_is_told(self):
        import posting
        self.event(9, "sort", "info", "tiktok:1 -> background: clean picture")
        def broken(days, message, step="work", level="warn"):
            for d in days:
                self.event(d, "gc", "info")
                self.event(d, step, level, message)
        broken([3 + n / 48 for n in range(10)], "x: HTTP 403")
        broken([0.1], "x: HTTP 403")
        self.assertEqual(posting.trouble(self.con), {})                  # the computer was off in between
        broken([1 + n / 48 for n in range(30)], "no internet, leaving downloads queued")
        self.con.execute("DELETE FROM events WHERE message LIKE '%403'")
        self.assertEqual(posting.trouble(self.con), {})                  # no internet, or nothing but quiet accounts
        self.event(5, "gc", "info")
        broken([n / 48 for n in range(20)], "tiktok:2: HTTP 403")
        self.assertEqual(posting.trouble(self.con), {})                  # one post that is gone
        self.con.execute("DELETE FROM events WHERE message LIKE '%403'")
        broken([3 + n / 48 for n in range(20)], "storage limit reached, leaving downloads queued")
        self.assertEqual(posting.trouble(self.con), {})                  # there is room again
        broken([n / 48 for n in range(20)], "storage limit reached, leaving downloads queued")
        self.event(0.3, "sort", "info", "pexels:3 -> background: clean picture")
        self.assertIn("storage limit", posting.trouble(self.con)["flow"])
        self.event(0.2, "sort", "info", "tiktok:3 -> recitation: the same recording as tiktok:9")
        self.assertIn("flow", posting.trouble(self.con))                 # that needed no engine
        posting.looked_at(self.con, "flow")
        self.assertEqual(posting.trouble(self.con), {})

    def test_accounts_tiktok_never_gets_to_are_told_and_come_first(self):
        import intake
        import posting
        for n in range(9):
            self.account(f"a{n}", polled_at=time.time() - 9 * 86400 + n)
        asked = []
        def listing(handle, limit):
            asked.append(handle)
            if len(asked) > 4:
                raise RuntimeError("429")
            return [{"id": f"{handle}{len(asked)}", "duration": 40}]
        self.cfg["intake"]["poll_threads"] = 1
        with mock.patch.object(intake, "list_posts", side_effect=listing), mock.patch.object(intake, "_incomplete", return_value=False), \
                mock.patch.object(posting, "online", return_value=True):
            for first in (["a0", "a1", "a2", "a3"], ["a4", "a5", "a6", "a7"], ["a8", "a0", "a1", "a2"]):
                asked.clear()
                with self.assertRaises(RuntimeError):
                    intake.poll(self.con)
                self.assertEqual(asked[:4], first)
        self.event(5, "poll", "info")
        for n in range(12):
            self.event(4 - n / 4, "poll", "error", "45 of 75 accounts could not be listed")
        self.event(0.1, "sort", "info", "tiktok:1 -> background: clean picture")
        self.assertIn("45 of 75", posting.trouble(self.con)["flow"])
        self.event(0.05, "poll", "info")
        self.assertEqual(posting.trouble(self.con), {})

    def test_downloads_wait_for_the_internet_without_blame(self):
        import intake
        import posting
        import repost
        self.account("acc")
        for n in range(3):
            self.item(f"tiktok:n{n}", state="listed")
        with mock.patch.object(intake, "fetch", side_effect=RuntimeError("no route")), mock.patch.object(posting, "online", return_value=False), \
                mock.patch.object(repost, "backfill"):
            run.step_work(self.con)
        self.assertEqual({tuple(r) for r in self.con.execute("SELECT state, attempts, next_try_at, reason FROM items")}, {("listed", 0, 0, None)})

    def test_a_long_video_is_looked_at_twice_a_second(self):
        import screen
        path = Path(self.tmp.name) / "long.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=108x192:d=100:r=5", str(path)], check=True)
        self.assertGreaterEqual(len(screen.frames(path)[0]), 199)

    def test_one_recording_is_not_posted_twice_when_it_is_recognised_late(self):
        import posting
        self.account("acc")
        self.audio("short", verses='["56:1"]')
        self.audio("long", verses='["56:1", "56:2"]')
        for key in ("short", "long"):
            Slots.ready(self, self.con, self.tmp.name, f"r-{key}")
            self.con.execute("UPDATE renders SET audio_id=?, created_at=? WHERE render_id=?", (key, time.time(), f"r-{key}"))
        self.con.execute("INSERT INTO posts(render_id,platform,state,posted_at) VALUES('r-short','tiktok','posted',?)", (time.time(),))
        self.con.execute("UPDATE renders SET created_at=1 WHERE render_id='r-short'")        # made long ago, posted now
        self.assertEqual(posting._next_video(self.con, "tiktok", datetime.now())["render_id"], "r-long")      # nothing says they are one
        self.con.execute("UPDATE audio SET repeat_of='long' WHERE audio_id='short'")         # the fingerprints do
        self.assertIsNone(posting._next_video(self.con, "tiktok", datetime.now()))
        self.assertEqual(self.con.execute("SELECT state FROM renders WHERE render_id='r-long'").fetchone()[0], "failed")
        self.assertEqual(posting._next_video(self.con, "instagram", datetime.now())["render_id"], "r-short")

    def test_a_rename_before_the_id_is_known_keeps_the_library(self):
        import intake
        self.account("old", reciter="X")
        for n in range(6):
            self.item(f"tiktok:p{n}", "old")
        self.audio("a", handle="old")
        intake.apply_following(self.con, ["new"], 1, ids={"new": "77"})                      # looks like a new follow
        with mock.patch.object(intake, "list_posts", return_value=[{"id": f"p{n}"} for n in range(6)] + [{"id": "p9"}]):
            intake.poll(self.con, ["new"])
        self.assertEqual([tuple(r) for r in self.con.execute("SELECT handle, uid, reciter, role, active, missing_at FROM accounts")],
                         [("new", "77", "X", "recitation", 1, None)])
        with mock.patch("time.time", return_value=time.time() + 3 * 86400):
            self.assertEqual(intake.apply_following(self.con, ["new"], 1, ids={"new": "77"})["dropped"], [])
        self.assertTrue(self.con.execute("SELECT 1 FROM audio").fetchone())
        self.assertEqual({r[0] for r in self.con.execute("SELECT handle FROM items")}, {"new"})

    def test_an_arabic_imitation_names_nobody(self):
        for text in ("تلاوة بتقليد الشيخ ماهر المعيقلي", "تقليدًا للشيخ ماهر المعيقلي", "#تقليد_الشيخ ماهر المعيقلي", "وتقليده للشيخ ماهر المعيقلي"):
            self.assertEqual(reciter.from_caption(text, ["2:286"]), (None, reciter.IMITATED), text)
        self.assertEqual(reciter.from_caption("تلاوة الشيخ ماهر المعيقلي", ["2:286"])[0], "Maher Al Muaiqly")

    def test_the_second_look_for_names_keeps_the_rules_of_the_first(self):
        import voice
        self.account("acc")
        self.audio("a", reciter=None, reciter_checked=0)
        self.con.execute("UPDATE items SET caption='Imitation of Sheikh Maher Al Muaiqly'")
        with mock.patch.object(voice, "fingerprint_missing"), mock.patch.object(voice, "matcher", return_value=lambda a, named=None, labelled=False: None if named else ("Maher Al Muaiqly", "voice")):
            run._name_reciters(self.con)
            self.con.execute("DELETE FROM events")
            run._name_reciters(self.con)
            self.assertIsNone(self.con.execute("SELECT reciter FROM audio").fetchone()[0])
            self.con.execute("UPDATE items SET caption='#yasser_al_dosari'")
            self.con.execute("DELETE FROM events")
            run._name_reciters(self.con)
        self.assertIsNone(self.con.execute("SELECT reciter FROM audio").fetchone()[0])


if __name__ == "__main__":
    unittest.main()
