"""Occurrence-local checks with synthetic free emissions and no checkpoints."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v2"))
import engine as E  # noqa: E402
import reentry as R  # noqa: E402
import turns  # noqa: E402


class FilledInTest(unittest.TestCase):
    def test_unexplained_speech_must_be_read_by_another_model(self):
        # three words of 12:3 before the clip, shown as 40:18 «لِلظَّـٰلِمِينَ مِنْ»
        again = dict(alignment=dict(words=[dict(key="40:18", word=9, modelWord=9, start=0.0, end=1.3),
                                           dict(key="40:18", word=10, modelWord=10, start=1.3, end=1.6)]))
        def away(letters, heard, issue="unexplained speech: ['0.00-2.40 s']"):
            with patch.object(E.reentry, "_events", return_value=[(.05 * n, c, 1.) for n, c in enumerate(heard)]):
                return bool(E._explained_away([issue], again, letters, (None, None)))
        said = "".join(E._shown_text("40:18", n) for n in (9, 10))
        self.assertTrue(away([("قبله", .1, .8), ("من", 1.0, 1.4)], "قَبلِه"))
        self.assertFalse(away([(said, .1, 1.4)], "قَبلِه"))               # the letter model writes them
        self.assertFalse(away([], "لِظَالِمِۦنَمِن"))                       # the second model hears them
        self.assertFalse(away([], "قَبلِه", "a repeat may be hidden: 1:1:0"))
        self.assertTrue(away([(said, .1, .7), (said, .8, 1.4)], "لِظَالِمِۦنَمِن" * 2))      # said twice, shown once
        one, two = (E._shown_text("40:18", n) for n in (9, 10))
        # one word said twice and shown once: alike enough as a whole, but both models write it twice
        twice = [(one, .1, .5), (one, .6, 1.2), (two, 1.3, 1.6)]
        self.assertTrue(away(twice, "لِظَالِمِۦنَلِظَالِمِۦنَمِن"))
        self.assertFalse(away(twice, "لِظَالِمِۦنَمِن"))                    # only one model does: an echo
        for w, at in zip(again["alignment"]["words"], ((1.3, 2.0), (2.0, 2.4))):      # shown on the second saying only
            w["start"], w["end"] = at
        self.assertTrue(away([(one, .1, .9), (one, 1.3, 2.0), (two, 2.0, 2.4)], "لِظَالِمِۦنَلِظَالِمِۦنَمِن"))
        cut = dict(alignment=dict(words=[dict(key="1:6", word=2, modelWord=2, start=0.0, end=1.0, cut="head")]))
        for word, heard, wrong in (("تقيم", "تَقِۦم", False), ("قبله", "قَبلِه", True)):
            with patch.object(E.reentry, "_events", return_value=[(.05 * n, c, 1.) for n, c in enumerate(heard)]):
                self.assertEqual(bool(E._explained_away(["unexplained speech: ['0.00-1.00 s']"], cut, [(word, .1, .9)], (None, None))), wrong)
        # nothing of the cut last word «ٱلْقَيُّومُ» is heard
        cut = dict(alignment=dict(words=[dict(key="2:255", word=n, modelWord=n, start=n - 5., end=n - 4., **c) for n, c in ((5, {}), (6, dict(cut="tail")))]))
        self.assertEqual([E._shown_text("2:255", n) for n in (5, 6)], ["الحي", "القيوم"])
        with patch.object(E.reentry, "_events", return_value=[(.05 * n, c, 1.) for n, c in enumerate("لحَيُ")]):
            self.assertTrue(E._explained_away(["unexplained speech: ['0.00-2.00 s']"], cut, [("الحي", .1, .9)], (None, None)))
        def shown(key, words, letters, heard, **last):
            ws = [dict(key=key, word=n, modelWord=n, start=k * 1., end=k + 1.) for k, n in enumerate(words)]
            ws[-1].update(last)
            with patch.object(E.reentry, "_events", return_value=[(.05 * n, c, 1.) for n, c in enumerate(heard)]):
                return not E._explained_away([f"unexplained speech: ['0.00-{len(ws)}.00 s']"], dict(alignment=dict(words=ws)),
                                             [(h, .1 + .3 * n, .3 + .3 * n) for n, h in enumerate(letters)], (None, None))
        self.assertFalse(shown("95:5", (2, 3), ["اسفل"], "ءَسفَلَ", cut="tail"))              # the end of the word before it
        self.assertTrue(shown("95:5", (2, 3), ["اسفل", "سافل"], "ءَسفَلَسَاافِلِ", cut="tail"))
        self.assertFalse(shown("33:23", (0, 1), ["من", "من", "المومنين"], "مِنَمِنَلمُءمِنِۦنَ"))      # «مِنْ» also inside the next word
        self.assertTrue(shown("33:23", (0, 1), ["من", "المومنين"], "مِنَلمُءمِنِۦنَ"))
        words = [E._shown_text("2:131", n) for n in (4, 5, 6)]
        self.assertEqual(words, ["اسلم", "قال", "اسلمت"])
        self.assertTrue(shown("2:131", (4, 5, 6), ["اسلم", "قال", "اسلم"], "ءَسلِمقَالَءَسلَم", cut="tail"))
        for w, at in zip(again["alignment"]["words"], ((0, 2.4), (2.4, 4.8))):      # long words, each partly in the span
            w["start"], w["end"] = at
        self.assertTrue(away([("قبله", 1.5, 2.2), ("من", 2.8, 3.2)], "قَبلِه", "unexplained speech: ['1.40-3.40 s']"))

    def test_a_missing_word_must_be_heard_clearly_the_second_time(self):
        def filled(issue, note, words=range(4, 10)):
            return E._filled_in([issue], dict(quality=dict(notes=[note]), alignment=dict(words=[dict(key="2:153", word=n) for n in words])))
        unproven = "words not proven by the audio (nobody heard them): 2:153:7"
        barely = "shown from the Quran's text, barely heard: 2:153:7 at 27.98 s"
        self.assertEqual(filled(unproven, barely), [("2:153", 7)])
        self.assertEqual(filled("canonical words skipped with no sign the reciter left them out: 2:153:6 -> 2:153:8", barely), [("2:153", 7)])
        self.assertEqual(filled("1 words with none of their required phonemes heard: 2:153:7", barely), [("2:153", 7)])
        self.assertEqual(filled(unproven, "shown from the Quran's text, barely heard: 2:153:5 at 26.1 s"), [])
        self.assertEqual(filled("1 words with posterior confidence < 0.05", barely), [("2:153", 7)])
        self.assertEqual(filled("a repeat may be hidden: 2:153:7", barely), [])               # too much sound, not too little
        self.assertEqual(filled(unproven, "unrecited canonical words between 2:153:7 and 2:153:9"), [])
        self.assertEqual(filled(unproven, barely, range(7, 10)), [])                          # the clip's own first word

        # 8:6 «بَعْدَ مَا» is two words in the model: its word 5 is the fifth displayed (index 4)
        again = dict(quality=dict(notes=["shown from the Quran's text, barely heard: 8:6:5 at 3.2 s"]),
                     alignment=dict(words=[dict(key="8:6", word=n) for n in range(7)]))
        self.assertIn(("8:6", 4), E._filled_in(["canonical words skipped with no sign the reciter left them out: 8:6:3 -> 8:6:5"], again))
        again = dict(quality=dict(notes=[]), alignment=dict(words=[dict(key="2:153", word=n) for n in range(10)],
                     witness=dict(secondReading=dict(unheardByOthers=[dict(key="2:153", modelWord=7, start=7.1)]))))
        self.assertEqual(E._filled_in(["canonical words skipped with no sign the reciter left them out: 2:153:6 -> 2:153:8"], again), [("2:153", 7)])


class AcousticTest(unittest.TestCase):
    def setUp(self):
        rows = [dict(text=t, wasl=t) for t in ("قل", "هو", "رب", "عالم", "من", "في", "هم", "عن")]
        table = patch.object(E.PN, "table", return_value={"ayahs": {"line": rows}})
        table.start()
        self.addCleanup(table.stop)

    def test_fixed_echo_and_a_real_repeat(self):
        rng = np.random.default_rng(534)
        voice = rng.normal(size=160000).astype(np.float32)
        voice[(np.arange(len(voice)) // 3200) % 4 == 2] *= .01
        voice[96000:128000] = voice[32000:64000]  # an edited repeat to preserve
        self.assertIsNone(E.echo.estimate(voice))
        self.assertIsNone(E.echo.estimate(np.tile(voice[:4700], 40)))
        self.assertIsNone(E.echo.estimate(np.zeros_like(voice)))
        for lag, gain in [(2632, .43), (7201, .81)]:
            wet = voice.copy()
            wet[lag:] += gain * voice[:-lag]
            original = wet.copy()
            delay = E.echo.estimate(wet)
            self.assertEqual(delay[0], lag)
            restored = E.echo.remove(wet, *delay)
            self.assertLess(np.mean(abs(restored - voice)), .003)
            np.testing.assert_array_equal(wet, original)

    def test_unplaced_speech_needs_every_occurrence_in_place(self):
        def path(words, **flags):
            return dict(status="aligned", _path=(None, None, words), cutWordsNotShown=[], **flags)
        words = [dict(key="line", modelWord=i, start=t, end=t+1, coverage=1, support=1,
                      deletionMargin=24, pace=4) for t, i in enumerate([0, 1, 1, 2])]
        def check(*xs, **flags):
            return E._same_speech(path(words), path(list(xs), **flags), (.5, 2.5))
        self.assertTrue(check(*words))
        self.assertFalse(check(*words, unexplainedSpeech=["1.00-3.00 s"]))
        self.assertFalse(check(*words, hiddenRepeats=["line:1"]))
        self.assertFalse(check(*words[:2], words[3]))
        for weak in [dict(start=2.4), dict(coverage=.5), dict(cut="tail"), dict(modelWord=2)]:
            self.assertFalse(check(*words[:2], dict(words[2], **weak), words[3]))

    def test_review_run_does_not_count_loops_or_bridge_weak_words(self):
        ws = [dict(key="line", modelWord=i, start=i, end=i+1, coverage=1, support=1,
                   deletionMargin=30, pace=4) for i in range(5)]
        letters = [("قل", .1, .2)]
        self.assertEqual(E._review_run(ws, letters), 5)
        self.assertEqual(E._review_run(ws, []), 0)
        self.assertEqual(E._review_run(ws[:2] * 3, letters), 2)
        self.assertEqual(E._review_run(ws[:2] + [dict(ws[2], coverage=.5)] + ws[3:], letters), 2)
        with patch.object(E, "_word_text", return_value="الله"):
            self.assertEqual(E._review_run(ws, letters), 0)

    def test_echo_retry_is_bounded_and_keeps_faults(self):
        def result(status="hold", digest="a", fault=None):
            return dict(job=dict(status=status, sha256=digest, fault=fault), _echo=(4000, .6),
                        quality=dict(notes=[], issues=["unexplained speech"]))
        def check(*results):
            with patch.object(E, "_readings", side_effect=results) as readings:
                out = E._first_hearing(None, "phone", None)
                self.assertEqual(len(results), readings.call_count)
                return out["job"]
        self.assertEqual(check(result("pass"))["status"], "pass")
        self.assertEqual(check(result(), result("pass"))["status"], "pass")
        self.assertEqual(check(result(), result("pass", "b"))["status"], "hold")
        self.assertEqual(check(result(), result(fault="GPU"))["fault"], "GPU")
        self.assertEqual(check(result(fault="timeout"))["fault"], "timeout")
        degraded = result("pass")
        degraded["job"]["degradedChecks"] = ["witness unavailable"]
        self.assertEqual(check(result(), degraded)["fault"], "witness unavailable")

    def test_a_held_recitation_is_heard_again_from_other_renderings(self):
        def result(status="hold", digest="a", fault=None, similarity=.9, words=1):
            return dict(job=dict(status=status, sha256=digest, fault=fault), alignment=dict(words=[{}] * words),
                        quality=dict(notes=[], issues=["a repeat may be hidden"], phonetic=dict(similarity=similarity)))
        def check(first, *retries, rendered=np.ones(4)):
            with patch.object(E, "_first_hearing", return_value=first), patch.object(E, "_rendered", return_value=rendered), \
                    patch.object(E.PH, "model_name", return_value="muaalem"), \
                    patch.object(E, "_readings", side_effect=retries) as readings:
                out = E._evaluate(Path("clip.mp4"), "phone", Path("."))
                self.assertEqual(len(retries), readings.call_count)
                self.assertTrue(all(c.kwargs["alternate"] is rendered for c in readings.call_args_list))
                return out["job"]
        self.assertEqual(check(result("pass"))["status"], "pass")                             # nothing to ask
        self.assertEqual(check(result(), result("pass"))["status"], "pass")
        self.assertEqual(check(result(), result(), result("pass"))["status"], "pass")
        self.assertEqual(check(result(), result(), result())["status"], "hold")               # twice, no more
        self.assertEqual(check(result(), result("pass", "b"), result())["status"], "hold")    # another file
        self.assertEqual(check(result(similarity=.4))["status"], "hold")                      # no recitation
        self.assertEqual(check(result(words=0))["status"], "hold")
        self.assertEqual(check(result(fault="GPU"))["fault"], "GPU")
        self.assertEqual(check(result(), result(fault="GPU"))["fault"], "GPU")                # tried again later
        self.assertEqual(check(result(), rendered=None)["status"], "hold")                    # another clock

    def test_a_fault_is_not_covered_by_the_second_reading(self):
        held = dict(job=dict(status="hold", sha256="a", fault="second model failed (RuntimeError): CUDA"),
                    alignment=dict(words=[{}]), quality=dict(issues=["unexplained speech"], notes=[]))
        with patch.object(E, "_retried", side_effect=[held]), patch.object(E.PH, "model_name", return_value="muaalem"):
            self.assertIs(E._readings(Path("clip.mp4"), "phone", Path(".")), held)

    def test_a_rendering_keeps_the_clock(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "input.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=3:c=brown:r=44100", "-ac", "2", str(src)], check=True)
            for how in (E.OPENING, *E.HEARINGS):
                audio, original = E._rendered(src, *how), E.A.decode(src)
                self.assertEqual(len(audio), len(original), how)
                self.assertGreater(np.corrcoef(audio, original)[0, 1], .95)

    def test_each_attempt_needs_a_conflicting_continuation(self):
        def broken(extra):
            events = [(i / 10, c, 1) for i, c in enumerate("قلهو" + extra)] + [(1, "ق", 1)]
            letters = [("قل", 0, .1), ("هو", .2, .3), (extra, .4, .5)]
            return R._broken_prefix([("line", 0), ("line", 1)], ("line", 2),
                                    dict(start=0, end=.2), dict(start=1, end=1.2), [events]*2, letters)
        self.assertTrue(broken("شد"))
        self.assertFalse(broken(""))          # real repeat
        self.assertFalse(broken("رب"))        # correct continuation
        self.assertFalse(broken("قلهو"))      # another copy

    def test_quiet_word_needs_its_own_audio_and_token(self):
        ws = [dict(key="line", modelWord=i, start=i, end=i+1, coverage=1, support=1,
                   heardRequired=True, deletionMargin=20) for i in range(8)]
        letters = [("رب", 2.2, 2.3)]
        r = dict(status="aligned", words=ws, _path=(None, None, ws),
                 _second=lambda: None, _letters=lambda: letters)
        env = np.full(800, -15.)
        env[:50], env[200:300], env[220:230] = -55, -33, -21
        events = [(2.2, "ر", 1), (2.3, "ب", 1)]
        def check():
            return E._soft_words([ws[2]], r, ws, None, .04, env, np.ones_like(env))
        with patch.object(E.AP, "align_logprobs", return_value=r), patch.object(R, "_events", return_value=events):
            self.assertTrue(check())
            letters[0] = ("رب", 3, 3.1)
            self.assertFalse(check())
            letters[0] = ("رب", 2.2, 2.3)
            env[200:300] = -33
            self.assertFalse(check())         # both phones and letters fill a flat bed

    def test_only_the_missing_suffix_at_eof(self):
        audio = np.sin(2*np.pi*160*np.arange(16000)/16000)
        prev = dict(key="line", modelWord=2, end=.4)
        w = dict(key="line", modelWord=3, start=.5, end=.9, cut="tail",
                 tailMissing=2, heardRequired=True, deletionMargin=10)
        def check(claim):
            return turns._cut_suffix(dict(at=1, heard="", claimed=claim), prev, w,
                                     [(.6, "ع", 1), (.8, "ع", 1)], [], [], E.A.envelope(audio), audio)
        self.assertTrue(check("لم"))
        self.assertFalse(check("علم"))
        audio[-3200:] = 0
        self.assertFalse(check("لم"))

    def test_skipping_ahead_and_going_back(self):
        word = lambda i, t: dict(key="line", modelWord=i, start=t, end=t + .5, coverage=1, support=1,
                                 heardRequired=True, deletionMargin=50, pace=3)
        # words 0 1, then 4 5 said too early, then 0 1 2 3 4 5
        path = [word(0, 0), word(1, .5)] + [word(i, 3 + i / 2) for i in range(6)]
        def slip(said, letters=("من", "في"), path=path):
            events = [(1.2 + i / 10, c, 1) for i, c in enumerate(said)] + [(2.96, "ق", 1)]
            tokens = [(h, 1.2 + i / 2, 1.5 + i / 2) for i, h in enumerate(letters)]
            return R._ahead(path, 1, [events, events], lambda: tokens, 8)
        self.assertEqual(slip("منفي")[:2], (1., 3))
        self.assertIsNone(slip("منفي", ("من",)))                  # the letter model hears something else
        self.assertIsNone(slip("ربعالم", ("رب", "عالم")))         # reading on, then a repeat: a missed subtitle
        self.assertIsNone(slip("منشد", ("من", "في")))             # other words
        with patch.dict(E.PN.table()["ayahs"], line=[*E.PN.table()["ayahs"]["line"][:2], *E.PN.table()["ayahs"]["line"][4:6],
                                                      *E.PN.table()["ayahs"]["line"][4:6]]):
            self.assertIsNone(slip("منفي"))                       # also the very next words: reading on
        self.assertIsNone(slip("منفي", path=path[:6]))            # never reads on to the words it skipped to
        self.assertIsNone(slip("منفي", path=path[:4] + [dict(path[4], coverage=.5)] + path[5:]))

    def test_join_needs_quiet_and_both_models_blank(self):
        r = {"unexplainedSpeech": ["0.00-1.00 s"]}
        lp = np.zeros((75, 2))
        lp[[23, 40], 1] = 1
        env = np.full(300, -15.)
        self.assertIsNone(E._passage_span(r, lp, lp, .04, env))
        env[96:160] = -65
        self.assertEqual(E._passage_span(r, lp, lp, .04, env), (0, 32))
        q = lp.copy()
        q[32, 1] = 1
        self.assertIsNone(E._passage_span(r, lp, q, .04, env))

    def test_insert_requires_each_timed_token_and_free_reading(self):
        ws = [dict(key="line", modelWord=i, start=i, end=i+.8, coverage=1, support=1, confidence=1,
                   pace=2, heardRequired=True, deletionMargin=25) for i in range(8)]
        r = dict(words=ws, _path=(None, None, ws), cutWordsNotShown=[], recitationSlips=[], unprovenWords=[])
        letters = [(E._word_text("line", i), i+.2, i+.3) for i in range(8)]
        lp = np.zeros((200, len(E.PN.vocab())))
        for i in range(8):
            for j, ch in enumerate(E.AP.word_skeleton("line", i)):
                lp[i*25+j+1, E.PN.vocab()[ch]] = 1
        q = lp.copy()
        def check():
            return E._passage_piece(lp, q, .04, np.zeros(800), None, letters, True)
        with patch.object(E.AP, "align_logprobs", return_value=r), patch.object(E.PH, "compare", return_value={"findings": []}):
            self.assertIsNotNone(check())
            letters.append(("قل", 7.9, 7.9))
            self.assertIsNone(check())
            letters.pop()
            q[51:53] = 0
            self.assertIsNone(check())  # unchanged forced path

    def test_both_models_must_find_the_passage(self):
        word = lambda key, t: dict(key=key, modelWord=int(t), start=t, end=t + 1)
        shown = [word("3:29", 1), word("3:29", 2), word("3:29", 3)]
        ref = lambda *ws: dict(status="aligned", cutWordsNotShown=[], _path=(None, None, list(ws)))
        self.assertTrue(E._found_too(shown, ref(word("3:29", 1.2), word("3:29", 2.2))))
        self.assertFalse(E._found_too(shown, ref(dict(word("3:29", 1), end=4))))                # one word is one vote
        self.assertFalse(E._found_too(shown, ref(*(dict(w, modelWord=9) for w in shown))))      # other words of the verse
        self.assertFalse(E._found_too(shown, ref(word("3:18", 1), word("3:18", 2), word("3:29", 3))))
        self.assertFalse(E._found_too(shown, ref(word("3:29", 10), word("3:29", 11))))      # elsewhere in the clip
        self.assertFalse(E._found_too(shown, dict(status="no_passage", words=[])))
        faded = dict(key="3:29", word=0, start=0, end=1)            # added by the letter model
        self.assertTrue(E._found_too([faded, *shown], ref(*shown)))
        self.assertEqual(E._edge_words([faded], ref(*shown), np.full(300, -15.)), [])

    def test_a_word_the_clip_cuts(self):
        word = lambda i, a, b, **kw: dict(dict(key="line", modelWord=i, start=a, end=b, coverage=1, support=1,
                                               deletionMargin=9, confidence=1, heardRequired=True), **kw)
        shown = [word(2, 1, 1.5, word=2), word(3, 1.5, 2, word=3)]
        env = np.full(300, -15.)
        def edge(*before):
            ref = dict(status="aligned", cutWordsNotShown=[], _path=(None, None, [*before, *shown]))
            with patch.object(E.AP, "to_corpus_words", side_effect=lambda ws: [dict(w) for w in ws]), \
                    patch.object(E.PN, "corpus_map", return_value=[(i,) for i in range(6)]):
                return [w["modelWord"] for w in E._edge_words(shown, ref, env)]
        self.assertEqual(edge(word(0, 0, .5), word(1, .5, 1)), [0, 1])
        self.assertEqual(edge(word(0, 0, .8), word(1, .8, 1)), [])          # too short a piece
        self.assertEqual(edge(word(1, .5, 1, coverage=0)), [])              # none of its letters heard
        self.assertEqual(edge(word(0, .5, 1)), [])                          # not the word before
        env[50:100] = -40
        self.assertEqual(edge(word(1, .5, 1)), [])                          # the last of a fade
        env[:] = -15
        self.assertEqual(edge(word(1, .5, 1.4)), [1])
        env[50:65] = -65
        self.assertEqual(edge(word(1, .5, 1)), [])  # first attack is in silence
        env[50:65] = -45
        self.assertEqual(edge(word(1, .5, 1)), [1])  # soft but audible
        env[:100] = -60
        self.assertEqual(edge(word(1, .5, 1.4)), [])                        # its sound belongs to the word shown


class SplitWordTest(unittest.TestCase):
    def test_two_halves_of_one_display_word(self):
        half = lambda i, a, b: dict(key="37:130", modelWord=i, start=a, end=b, coverage=1, support=1, deletionMargin=9,
                                    confidence=1, heardRequired=True)
        shown = [dict(half(2, 1, 1.5), word=2)]
        ref = dict(status="aligned", cutWordsNotShown=[], _path=(None, None, [half(2, 1, 1.5), half(3, 1.5, 2.2)]))
        self.assertEqual(E.PN.corpus_map("37:130")[2], E.PN.corpus_map("37:130")[3])
        self.assertEqual(E._edge_words(shown, ref, np.full(300, -15.)), [])


class SearchTest(unittest.TestCase):
    def test_window_reuse_preserves_votes_and_first_tie(self):
        ap = E.AP
        code = np.array(list(map(ord, "بتتبتت")))
        with patch.object(ap, "_fuzzy_text", return_value=(code, np.array([0, 1, 1]*2), {"ب": 0, "ت": 1, "ط": 1})), \
                patch.object(E.PH, "device", return_value="cpu"), ap.reuse_searches():
            windows = ["بتت", "ط", "بتت", "ج", "تبت"]
            self.assertEqual(ap._window_scores(windows), [ap._local_best(w) for w in windows])
            self.assertEqual(ap._window_scores(["بتت"]), [(2, 6.)])

    def test_search_retry_is_private_and_uses_all_scores(self):
        ap = E.AP
        lp = np.zeros((2, 3))
        with patch.object(ap, "_search", side_effect=lambda *a: {"occs": []}) as search, ap.reuse_searches():
            ap.search(lp, .04)["occs"].append(1)
            self.assertFalse(ap.search(lp.copy(), .04)["occs"])
            lp[0, 2] = -1  # same greedy reading
            ap.search(lp, .04)
            ap.search(lp, .04, prayer=True)
            ap.search(lp, .04, {"P_REPEAT": -4.})
            self.assertEqual(search.call_count, 4)


if __name__ == "__main__":
    unittest.main()
