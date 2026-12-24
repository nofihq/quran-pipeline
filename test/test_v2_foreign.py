"""Speech around the recitation, and the second full reading: synthetic letters, no model."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v2"))
import numpy as np  # noqa: E402
import agree as G  # noqa: E402
import align_phone as AP  # noqa: E402
import engine as E  # noqa: E402
import foreign as F  # noqa: E402
import phones as PN  # noqa: E402
from unittest.mock import patch  # noqa: E402

ENGLISH = "وَدِزبِكِسترِملَيف"            # «What is your biggest dream in life?», as the main model heard it


def said(key, words):
    return "".join("".join(PN._collapse(PN.table()["ayahs"][key][w]["wasl"])) for w in words)


class FirstWordDrawnOverTalk(unittest.TestCase):
    def check(self, start, quiet=5.):
        word = lambda i, a, b, sure: dict(key="48:14", modelWord=i, start=a, end=b, coverage=1 if sure else .25,
                                          support=1 if sure else .25, deletionMargin=50, pace=3)
        rest = [word(1, 8, 9, True), word(2, 9, 10, True)]
        again = dict(status="aligned", _path=(None, None, [word(0, start, 8, False)] + rest), unexplainedSpeech=[])
        with patch.object(F.AP, "align_logprobs", return_value=again):
            return F._without([word(0, 3, 8, False)] + rest, None, .04, None, 0., 7.5, quiet)

    def test_it_keeps_only_its_own_sound(self):
        self.assertIsNotNone(self.check(7.))      # after the talk's last sound, before the cut
        self.assertIsNone(self.check(4.8))        # still over the talk


class Talk(unittest.TestCase):
    def test_english_is_not_quran(self):
        self.assertTrue(F._not_quran(ENGLISH, ""))
        self.assertTrue(F._not_quran(ENGLISH, ENGLISH))

    def test_recitation_is_never_talk(self):
        for key in ("2:255", "18:10", "55:13", "112:1", "69:30"):
            n = len(PN.table()["ayahs"][key])
            self.assertFalse(F._not_quran(said(key, range(min(n, 6))), ""), key)

    def test_second_model_reading_quran_there_vetoes(self):
        self.assertFalse(F._not_quran(ENGLISH, said("2:255", range(5))))

    def test_barely_heard_speech_proves_nothing(self):
        self.assertFalse(F._not_quran(ENGLISH[:10], ""))

    def test_recitation_beside_talk_is_mixed(self):
        self.assertTrue(F._mixed(said("2:255", range(5)) + ENGLISH))
        self.assertFalse(F._mixed(ENGLISH))

    def test_takbir_but_not_a_verse_beginning_with_allah(self):
        self.assertTrue(F._takbir("ءَللَاهُءَكبَر"))
        self.assertFalse(F._takbir(said("2:255", range(4))))

    def test_a_verse_ending_in_akbar_is_not_the_takbir(self):
        self.assertFalse(F._takbir(said("2:217", (20, 21))))

    def test_a_verse_only_the_second_model_hears_vetoes(self):
        short = said("112:2", range(2))             # 13 letters: too few to be judged as talk
        self.assertTrue(F._surah(short, {"112"}))
        self.assertFalse(F._surah(short, {"55"}))
        self.assertFalse(F._surah(ENGLISH, {"2"}))

    def test_very_long_talk_is_not_searched(self):
        with patch.object(F, "_fit", side_effect=AssertionError):
            self.assertIsNone(F._evidence([ENGLISH * 50, ""], True, False))

    def test_closing_words_one_model_heard_clearly(self):
        smudged, clear = "لحدلَصَلَتوَسَلَم", "لحَمدُلِلَاوَصلَاتوَسَلام"
        self.assertEqual(F._evidence([smudged, clear], True, True), "closing words after the recitation")
        self.assertIsNone(F._evidence([smudged, clear], False, True))      # the verse before it is unfinished
        praise = said("27:59", range(len(PN.table()["ayahs"]["27:59"])))   # «ٱلْحَمْدُ لِلَّهِ وَسَلَٰمٌ»
        self.assertIsNone(F._evidence([praise, praise], True, True))

    def test_a_clipped_first_word_is_recitation(self):
        words = [("17:8", w) for w in range(len(PN.table()["ayahs"]["17:8"]))][-3:]
        tail = "".join(PN._collapse(PN.table()["ayahs"]["17:8"][-1]["stop"]))[-2:]
        self.assertTrue(F._recited(tail, words, True))
        self.assertFalse(F._recited("سِك", words, True))


def word(key, n, t, **kw):
    return {"key": key, "modelWord": n, "word": n, "start": t, "end": t + 0.9, "support": 1.0, "coverage": 1.0,
            "heardRequired": True, "pace": 2.0, "deletionMargin": 30.0, "absenceMargin": -30.0, **kw}


class SecondReading(unittest.TestCase):
    KEY = "2:255"

    def read(self, main, second, letter=lambda w: False, restarts=lambda w: 1, free="", voiced=True, outside="", odd=(), voice=0.0):
        ears = G.Ears(letter, restarts, lambda a, b: outside if b > 1e8 else free, lambda *a: voiced,
                      lambda x, y: y["modelWord"] == x["modelWord"] + 1, lambda a, b: voice)
        alt = {"status": "aligned", "words": second, "_path": (None, None, second, None)}
        with patch.object(AP, "align_logprobs", return_value=alt):
            return G.second_reading({"status": "aligned", "_path": (None, None, main, None), "unexplainedSpeech": list(odd)},
                                    None, 0.04, None, ears, 3)

    def test_a_last_word_that_is_the_one_before_it_again(self):
        """59:22 «هُوَ ٱلرَّحْمَـٰنُ» said again: every consonant of «ٱلرَّحِيمُ» is in it (Astra)."""
        line = [word("59:22", n, n) for n in range(13)]
        self.assertIsNone(self.read(line[:12], line, free="رَحمَانُ", odd=["11.20-13.20 s"]))
        ears = G.Ears(lambda w: False, lambda w: 1, lambda a, b: "رَحمَانُ", lambda *a: True, lambda x, y: True, lambda a, b: 0.0)
        for confirmed in (frozenset(), frozenset({12})):          # nor when three speeds place it
            self.assertIsNone(G.assess({"_path": (None, None, line[:12], None), "unexplainedSpeech": ["11.20-13.20 s"]},
                                       {"status": "aligned", "words": line, "_path": (None, None, line, None)}, None, .04, ears, 3, confirmed))

    def test_an_amin_only_one_model_hears(self):
        line = [word("1:7", n, n) for n in range(9)]
        self.assertIsNone(self.read(line, line + [word("formula:amin", 0, 9)]))

    def line(self, n=12, weak=()):
        bad = dict(support=0.0, coverage=0.0, heardRequired=False, deletionMargin=0.0)
        return [word(self.KEY, i, i, **(bad if i in weak else {})) for i in range(n)]

    def test_a_word_dying_away_before_the_next(self):
        """66:8 «تُوبُوا۟ إِلَى ٱللَّهِ» said three times in a hall: the gaps hold its echo."""
        def read(free="", other="", letters=(), again=False, gap=.8):
            line = self.line()
            for w in line[6:]:
                w["start"], w["end"] = w["start"] - .1 + gap, w["end"] - .1 + gap
            if again:                                   # the reciter goes back after the gap
                line[6:] = [dict(w, modelWord=w["modelWord"] - 2, word=w["word"] - 2) for w in line[6:]]
            ears = G.Ears(lambda w: False, lambda w: 1, lambda a, b: free if abs(a - 5.9) < .01 else "", lambda *a: True,
                          lambda x, y: y["modelWord"] == x["modelWord"] + 1, lambda a, b: gap, letters)
            with patch.object(G, "_free", side_effect=lambda q, f, a, b: other if abs(a - 5.9) < .01 else ""):
                return G.assess({"_path": (None, None, line, None), "unexplainedSpeech": [f"5.90-{5.9 + gap:.2f} s"]},
                                {"status": "aligned", "words": line, "_path": (None, None, line, None)}, np.zeros((500, 2)), .04, ears, 3)
        self.assertIsNotNone(read())
        self.assertIsNotNone(read(again=True))
        self.assertIsNotNone(read("ۥم", "ۥۥ"))          # a vowel carried, the next word begun
        self.assertIsNone(read("ۥم", "ۥۥ", again=True))
        self.assertIsNone(read("لَا"))                 # a word said again
        self.assertIsNone(read("", "ل"))
        self.assertIsNone(read(letters=[("لا", 6.0, 6.3)]))
        self.assertIsNone(read(gap=1.4))

    def test_a_weak_word_between_heard_ones(self):
        self.assertIsNotNone(self.read(self.line(weak=(5,)), self.line()))

    def test_no_time_or_voice_for_it(self):
        self.assertIsNone(self.read(self.line(weak=(5,)), self.line(), voiced=False))

    def test_too_many_in_a_row(self):
        self.assertIsNone(self.read(self.line(20, weak=(5, 6, 7, 8)), self.line(20)))

    def test_a_word_the_main_model_is_sure_of_is_never_dropped(self):
        second = [w for w in self.line() if w["modelWord"] != 5]
        self.assertIsNone(self.read(self.line(), second))

    def test_a_repeat_only_the_second_model_hears(self):
        main = self.line()
        again = [word(self.KEY, i, i if i < 6 else i + 2) for i in range(12)]
        second = again[:6] + [word(self.KEY, 4, 6), word(self.KEY, 5, 7)] + again[6:]
        main = [{**w, "start": s["start"], "end": s["end"]} for w, s in zip(main, again)]
        self.assertIsNone(self.read(main, second))
        self.assertIsNotNone(self.read(main, second, letter=lambda w: True))

    def test_a_repeat_the_second_model_swallowed(self):
        self.assertIsNone(self.read(self.line(), self.line(), restarts=lambda w: 2 if w["modelWord"] == 3 else 1))

    def test_speech_the_second_model_was_deaf_to(self):
        self.assertIsNone(self.read(self.line(), self.line(), outside="لِجِبَالِفَقُل"))
        self.assertIsNotNone(self.read(self.line(), self.line(), outside="مم"))

    # Review 16 Dec (Astra): what the second model may not settle by itself.
    def test_voice_the_main_model_could_not_explain_must_be_explained(self):
        second = [word(self.KEY, i, i if i < 6 else i + 2) for i in range(12)]
        self.assertIsNone(self.read(second, second, odd=["5.5-8.5 s"], voice=1.0))
        self.assertIsNotNone(self.read(second, second, odd=["5.5-8.5 s"], voice=0.4))
        self.assertIsNotNone(self.read(second, second, voice=1.0))          # nothing was unexplained there

    def test_one_word_heard_answers_for_one_copy(self):
        one = [word("9:106", i, i if i <= 6 else i + 1) for i in range(12)]
        two = one[:7] + [word("9:106", 6, 7)] + one[7:]
        one[6] = {**one[6], "end": 7.9}
        self.assertIsNone(self.read(one, two))
        self.assertIsNone(self.read(two, one))

    def test_a_phrase_only_the_second_model_places(self):
        self.assertIsNotNone(self.read([w for w in self.line() if w["modelWord"] != 5], self.line()))
        self.assertIsNone(self.read([w for w in self.line() if w["modelWord"] not in (5, 6)], self.line()))

    def test_a_whole_verse_is_never_filled_in(self):
        words = [word("112:1" if i < 6 else "112:2" if i < 8 else "112:3", i, i) for i in range(14)]
        weak = [dict(w, support=0.5, coverage=0.0) if w["key"] == "112:2" else w for w in words]
        self.assertIsNone(self.read(weak, words))

    def test_an_unheard_repeat_at_the_end(self):
        bad = dict(coverage=0.0, deletionMargin=-20.0)
        self.assertIsNone(self.read(self.line() + [word(self.KEY, 11, 12, **bad)], self.line() + [word(self.KEY, 11, 12)]))
        self.assertIsNotNone(self.read(self.line(weak=(11,)), self.line()))

    def test_a_word_stretched_over_another(self):
        self.assertTrue(G._overfull(word(self.KEY, 0, 0), "ءَللَاهُءَابَااءِك"))
        self.assertFalse(G._overfull(word(self.KEY, 0, 0), "ءَللَاهُ"))

    def test_only_a_doubled_nasal_may_be_heard_twice(self):
        self.assertFalse(G._overfull(word("101:9", 0, 0), "فَءَمنميُهُۥ"))
        self.assertTrue(G._overfull(word("114:6", 0, 0), "منمِنَمِنَ"))       # «مِنَ» said again, not one held letter
        self.assertTrue(G._overfull(word("114:5", 4, 0), "نَاسنمنَاس"))     # ...nor where the word has no doubled one


class VoiceOverTheVerse(unittest.TestCase):
    """22 Dec 2026: a second takbir before 32:16, and a takbir over the last words of 33:35."""
    KEY = "33:35"

    def ending(self, spoken=(1, .67, 1), last=30.0, **change):
        n = len(PN.table()["ayahs"][self.KEY])
        body = [word(self.KEY, i, i) for i in range(n)]
        main = {"status": "aligned", "_path": (None, None, body[:-1], None), "unexplainedSpeech": ["29.1-31.0 s"]}
        readings = [({"status": "aligned", "_path": (None, None, [{**w, **(change if k == 2 and w is body[-1] else {})}
                                                                  for w in body], None)}, share, .04)
                    for k, share in enumerate(spoken)]
        with patch.object(G, "_free", side_effect=lambda q, *_: "عَظِۦمَا"[:{1: 9, .67: 4, .33: 2, 0: 0}[q]]):
            return G.closing(main, readings)

    def test_a_last_word_two_speeds_hear(self):
        self.assertEqual(self.ending(), 1)

    def test_a_last_word_finished_from_memory(self):
        self.assertEqual(self.ending((1, .33, 0)), 0)       # one speed alone
        self.assertEqual(self.ending((.67, .67, .67)), 0)   # never heard whole
        self.assertEqual(self.ending((1, 1)), 0)

    def test_akbar_is_not_the_verses_kabir(self):
        body = [word("11:11", i, i) for i in range(len(PN.table()["ayahs"]["11:11"]))]       # ends on «كَبِيرٌ»
        main = {"status": "aligned", "_path": (None, None, body[:-1], None), "unexplainedSpeech": ["8.1-12.0 s"]}
        with patch.object(G, "_free", return_value="كَبَر"):
            self.assertEqual(G.closing(main, [({"status": "aligned", "_path": (None, None, body, None)}, 0, .04)] * 3), 0)

    def test_a_last_word_that_moves(self):
        self.assertEqual(self.ending(start=29.5), 0)

    def answered(self, second="", unexplained=0.0, free="ءَاءب", nxt=("32:16", 0), more=()):
        before, after = word("formula:takbir", 1, 1, end=1.5), word(*nxt, 4.2)
        ears = G.Ears(None, None, lambda a, b: free, None, None, lambda a, b: unexplained, [("الله", 2.5, 2.6), ("اكبر", 3.3, 3.8), *more])
        with patch.object(G, "_free", return_value=second):
            return G._answered(before, after, 1.5, 4.2, 0, .04, ears)

    def test_a_takbir_said_again_before_the_verse(self):
        self.assertTrue(self.answered())
        self.assertFalse(self.answered(second="قَل"))              # recitation there
        self.assertFalse(self.answered(unexplained=1.0))           # not a takbir to the letter model
        self.assertFalse(self.answered(free="قُلهُ"))
        self.assertFalse(self.answered(more=[("الله", 3.9, 4.1)]))      # the verse begun, then begun again
        self.assertFalse(self.answered(nxt=("32:16", 3)))          # words of the verse are missing


def sound(*pieces, hold=4, gap=2):
    """Log-probabilities of a model that hears exactly these letters; a number is a pause in s."""
    inv = AP._inverse()
    code = {c: i for i, c in inv.items()}
    row = [0] * 10
    for piece in pieces:
        if isinstance(piece, (int, float)):
            row += [0] * round(piece / .04)
            continue
        for c in piece:
            row += [code[c]] * hold + [0] * gap
    row += [0] * 10
    lp = np.full((len(row), max(inv) + 1), np.log(1e-6), np.float32)
    lp[np.arange(len(row)), row] = np.log(.99)
    return lp


class TwoVoicesCallAtTheEnd(unittest.TestCase):
    """22 Dec 2026: «allahu... allahu akbar» over each other after 107:7."""
    SURAH = [said("107:%d" % a, range(len(PN.table()["ayahs"]["107:%d" % a]))) for a in range(2, 8)]
    CALL = "ءَلَهُءَلَهُقَضاوَاق"

    def left(self, main, second):
        lp, q = sound(*main), sound(*second)
        n = max(len(lp), len(q))
        pad = lambda x: np.concatenate([x, np.repeat(x[-1:], n - len(x), 0)])
        lp, q = pad(lp), pad(q)
        result = AP.align_logprobs(lp, .04)
        return result, F.leave_out(result, lp, .04, None, lambda: q)

    def test_the_call_is_untitled_and_the_verse_stays_whole(self):
        clear = "ءَلَهُلءَلَهءَكبَر"
        result, got = self.left([*self.SURAH, 1., clear], [*self.SURAH, 1., clear])
        if got:                             # a clear one may be shown instead
            last = got[0]["_path"][2][-1]
            self.assertEqual((last["key"], last["modelWord"]), ("107:7", 1))
            self.assertGreaterEqual(got[2][-1][0], last["emitEnd"])
        self.assertTrue(F._calls(clear))

    def test_a_verse_the_second_model_hears_there_is_kept(self):
        call = "ءَلَهُءَلَهُءَكبَر"
        _, got = self.left([*self.SURAH[:-1], 1., call], [*self.SURAH[:-1], 1., self.SURAH[-1], call])
        self.assertIsNone(got)
        _, got = self.left([*self.SURAH[:-1], 1.5, call], [*self.SURAH[:-1], .8, self.SURAH[-1], call])
        self.assertIsNone(got)

    def test_a_word_said_again_under_the_call_is_kept(self):
        again = said("107:7", (1,))
        line = [*self.SURAH, 1., again + "ءَلَهُءَكبَر"]
        result, got = self.left(line, line)
        if got:
            self.assertGreaterEqual(sum((w["key"], w["modelWord"]) == ("107:7", 1) for w in got[0]["_path"][2]), 2)

    def called(self, letters, call="ءَلَهُطَلَا"):
        lp = sound(*self.SURAH, 1.2, call)
        result = AP.align_logprobs(lp, .04)
        start = len(lp) * .04 - 2.4
        return result, F.leave_out(result, lp, .04, None, lambda: lp, lambda: [(h, start + n, start + n) for n, h in enumerate(letters)])

    def test_worshippers_calling_allah(self):
        for heard, left in ((("الله", "الله"), True), (("الله",), False), (("الله", "الصمد"), False)):
            result, got = self.called(heard, "ءَلَهُقَرظَاا")
            self.assertEqual(result["_path"][2][-1]["key"], F.CALL)
            self.assertEqual(bool(got) and got[2][-1][2] == "calls after the recitation", left, heard)


class ProstrationBetweenTwoAyahs(unittest.TestCase):
    """«...نُفُورًا» allahu... allahu akbar «تَبَارَكَ...» (25:60, 25:61)."""
    def left(self, said, call="ءلَاهُلَاهُعَكبَر", other="كرت"):
        lp = sound(2.0, call, 2.0)
        path = [word("25:60", 12, 0.0), word("25:61", 0, len(lp) * .04 - .4)]
        result = {"_path": (None, None, path), "unexplainedSpeech": ["2.50-4.00 s"]}
        words = lambda: [(h, 2.5 + n, 2.6 + n) for n, h in enumerate(said)]
        with patch.object(F, "_stretches", return_value=[(1.8, len(lp) * .04 - .4, True)]), \
                patch.object(F, "_without", side_effect=[result, None, None]), patch.object(F, "_beside", return_value=False):
            got = F.leave_out(result, lp, .04, None, lambda: sound(2.0, other, 6.0)[:len(lp)], words)
        return [why for *_, why in got[2]] if got else None

    def test_the_letter_model_names_the_calls(self):
        self.assertEqual(self.left(("الله", "الله", "اكبر")), ["takbir"])
        self.assertIsNone(self.left(("الله", "الله", "ربنا")))
        samad = "".join("".join(PN._collapse(r["wasl"])) for r in PN.table()["ayahs"]["112:2"])
        self.assertIsNone(self.left(("الله", "الله", "اكبر"), other=samad))         # the second model reads a verse
        self.assertIsNone(self.left(()))
        self.assertIsNone(self.left(("الله", "الله", "اكبر"), call="تَبَارَكَللَذِجَعَلَ"))
        near = "لَاهُلَكَ"                                       # «ٱللَّهُ لَكَ» (66:1) said again (Astra)
        self.assertTrue(F._takbir(near))
        self.assertEqual(self.left(("الله", "اكبر"), call=near, other=near), ["takbir"])
        for written in (("الله", "لك"), ("اللهلك",), ("الله",)):
            self.assertIsNone(self.left(written, call=near, other=near))


class WordBegunBeforeARestart(unittest.TestCase):
    """«كُلُّ مَنْ عَلَيْهَا فَا... كُلُّ مَنْ عَلَيْهَا فَانٍ» (55:26)."""
    def begun(self, main, second):
        with patch.object(G, "_free", return_value=second):
            ears = type("Ears", (), {"free": staticmethod(lambda a, b: main)})
            return G._begun(word("55:26", 3, 0), ears, None, .04)

    def test_both_models_hear_the_same_half(self):
        self.assertTrue(self.begun("فَاا", "فَااا"))
        self.assertFalse(self.begun("فَاا", "فَ"))
        self.assertFalse(self.begun("فَ", "فَ"))              # one letter proves nothing
        self.assertFalse(self.begun("قَاا", "قَاا"))


class VerseUnderCalls(unittest.TestCase):
    def test_what_counts_as_a_verse(self):
        samad = "".join("".join(PN._collapse(r["wasl"])) for r in PN.table()["ayahs"]["112:2"])
        self.assertTrue(F._verse_read([samad, ""]))
        self.assertTrue(F._verse_read(["", samad]))
        self.assertFalse(F._verse_read(["ءلَاهُقَرظَا", "َلَاهُطَلَا"]))          # the calls after 10:12
        self.assertFalse(F._verse_read(["ءَلَاهُءَكبَر", "ءَلَاهُءَكبَر"]))


class UnclearEdge(unittest.TestCase):
    """A few seconds at the clip's start or end that no model can read stay untitled."""
    def test_what_is_refused(self):
        talk = ["وَدِزبِكِسترِملَيف", "وَِزيُبِكِلَف"]                # «what is your biggest dream in life?»
        path = [word("43:70", 0, 4.3), word("43:70", 1, 5.1)]
        told = lambda heard, said=(), s=2.0, before=True: F.unclear(heard, list(said), s, path, before)
        self.assertTrue(told(talk))
        self.assertTrue(F.unclear(["كمَت", ""], ["كنتم"], 1.2, [word("2:44", 6, 1.2)], True))    # «وَأَنتُمْ», cut
        self.assertFalse(told(talk, s=4.5))                       # too long to leave unread
        self.assertFalse(told(["ِذَابَلَغَتِسَرَاتِۦ", ""]))             # 75:26, another recitation joined on
        self.assertFalse(told(["", "ءِذَاسَجَامَاوَدَعَك"]))
        self.assertFalse(told(["", ""], ["قال", "ربنا"]))         # two words of the Quran
        self.assertFalse(told(["", ""], ["مسلمين"]))              # the word before 43:70
        self.assertFalse(F.unclear(["يُۥلَدڇ", ""], ["يولد"], 1.2, [word("112:3", 3, 1.2)], False))    # its last word again
        self.assertFalse(told(["", ""], ["تحبرون"], before=False))      # a word left out before the clip's last
        self.assertFalse(F.unclear(["", ""], [], 1.0, [], True))

    def test_only_the_sound_counts(self):
        self.assertAlmostEqual(F.sounding([.1, 1.5, 9.0], 0, 4.3), 1.9)
        self.assertEqual(F.sounding([9.0], 0, 4.3), 0)


class ClipEndsInsideItsLastWord(unittest.TestCase):
    """«مِن ضُرٍّ» (21:84): both phoneme models hear only «ظ» of the last word."""
    def test_short_words_that_share_a_letter(self):
        self.assertTrue(G.other_word("قل", word("2:255", 7, 7.0), word("2:255", 6, 0)))           # not «لَا»
        self.assertTrue(G.other_word("قل", word("112:4", 2, 12.0), word("112:4", 1, 0)))          # nor «لَّهُۥ»
        self.assertFalse(G.other_word("ظر", word("21:84", 6, 39.9), word("21:84", 5, 0)))
        self.assertFalse(G.other_word("ل", word("2:255", 7, 7.0), word("2:255", 6, 0)))
        self.assertTrue(G.other_word("له", word("2:255", 7, 7.0), word("2:255", 6, 0)))
        for said in ("ءلحي", "لحي"):                                         # «ٱلْحَىُّ», begun with or run on to
            self.assertFalse(G.other_word(said, word("2:255", 5, 0.0), word("2:255", 4, 0)))
        self.assertTrue(G.other_word("رحمن", word("59:22", 12, 12.0), word("59:22", 11, 0)))
        self.assertFalse(G.other_word("تن", word("2:44", 6, .39), word("2:44", 5, 0)))           # garbled, no word at all
        self.assertTrue(G.other_word("وسلم", word("33:56", 12, 12.0), word("33:56", 11, 11.0)))     # «وَسَلِّمُوا۟» again
        self.assertTrue(G.other_word("بدل", word("33:23", 17, 17.0), word("33:23", 16, 16.0)))      # nor «تَبْدِيلًا»
        self.assertFalse(G.other_word("تبدل", word("33:23", 17, 17.0), word("33:23", 16, 16.0)))
        self.assertFalse(G.other_word("تسلم", word("33:56", 12, 12.0), word("33:56", 11, 11.0)))
        self.assertFalse(G.other_word("رحم", word("59:22", 12, 12.0), word("59:22", 11, 0)))
        self.assertFalse(G.other_word("متن", word("63:2", 2, 0.0), word("63:2", 1, 0)))          # «جُنَّةً», its beginning cut off

    def test_a_word_the_main_model_contradicts(self):
        """112:4 «وَلَمْ» from the second model alone, while the main one hears «أَحَد» again (Astra)."""
        w = {**word("112:4", 0, 10.0), "deletionMargin": 3.0}
        ears = type("Ears", (), {"free": staticmethod(lambda a, b: "ءَحَدڇ"), "main": 1, "letters": (), "voiced": staticmethod(lambda *a: True)})
        with patch.object(G, "_free", return_value="وَلَم"), patch.object(G, "_contrast", return_value=True):
            self.assertFalse(G._last_word(w, word("112:3", 3, 8.0), ears, 1, .04))
            ears.free = staticmethod(lambda a, b: "وَل")                     # the beginning of it: no other word
            self.assertTrue(G._last_word(w, word("112:3", 3, 8.0), ears, 1, .04))

    def last(self, main, second, letters=(), margin=3.0):
        ears = type("Ears", (), {"free": staticmethod(lambda a, b: main), "main": 1, "letters": letters,
                                 "voiced": staticmethod(lambda *a: True)})
        w = {**word("21:84", 6, 39.9), "deletionMargin": margin}
        with patch.object(G, "_free", return_value=second), patch.object(G, "_contrast", return_value=True):
            return G._last_word(w, word("21:84", 5, 37.0), ears, 1, .04)

    def test_begun_by_both(self):
        self.assertTrue(self.last("ظ", "ظ"))
        self.assertFalse(self.last("", "ظ"))
        self.assertFalse(self.last("ك", "ك"))                                # another word
        self.assertFalse(self.last("ظ", "ك"))
        self.assertFalse(self.last("ظ", "ظ", margin=-1.0))
        self.assertFalse(self.last("ظ", "ظ", letters=[("كان", 40.0, 40.2)]))


class ReturnIntoTheMiddleOfAnAyah(unittest.TestCase):
    def test_landing(self):
        seq = lambda *ws: [dict(key=k, modelWord=n) for k, n in ws]
        self.assertEqual(AP._landed_inside(seq(("97:2", 2), ("97:1", 3))), ("97:1",))
        self.assertEqual(AP._landed_inside(seq(("97:2", 2), ("97:1", 0))), ())        # said again from its start
        self.assertEqual(AP._landed_inside(seq(("97:2", 2), ("97:2", 1))), ())        # a repeat inside the ayah

    def test_the_next_surah_only(self):
        self.assertEqual(AP._leads("96:19", ["97:1", "97:2"]), "96:19")
        self.assertFalse(AP._leads("96:19", ["97:2"]))
        self.assertFalse(AP._leads("95:8", ["97:1"]))


class SameWordsInTwoVerses(unittest.TestCase):
    """«مَا ٱلْقَارِعَةُ» is all of 101:2 and the end of 101:3."""
    def keys(self, *verses):
        lines = [said(k, range(len(PN.table()["ayahs"][k]))) for k in verses]
        return [w["key"] for w in AP.align_logprobs(sound(*[x for l in lines for x in (l, .4)]), .04)["_path"][2]]

    def test_a_verse_said_twice_is_not_broken_off(self):
        self.assertEqual(self.keys("101:1", "101:2", "101:3", "101:3", "101:4"),
                         ["101:1"] + ["101:2"] * 2 + ["101:3"] * 8 + ["101:4"] * 5)

    def test_a_return_to_the_verse_before(self):
        n = lambda k: len(PN.table()["ayahs"][k])
        self.assertEqual(self.keys("94:5", "94:6", "94:5", "94:6"),
                         (["94:5"] * n("94:5") + ["94:6"] * n("94:6")) * 2)


class SoundOutsideTheVerses(unittest.TestCase):
    """An outro effect after 93:11 is no speech; a word only the main model heard is."""
    def outro(self, voice=1.0, extra=(), free=""):
        line = [word("2:255", i, i) for i in range(12)]
        ears = G.Ears(lambda w: False, lambda w: 1, lambda a, b: "", lambda *a: True,
                      lambda x, y: y["modelWord"] == x["modelWord"] + 1, lambda a, b: voice)
        alt = {"status": "aligned", "words": line, "_path": (None, None, line, None)}
        with patch.object(G, "_free", return_value=free):
            return G.assess({"_path": (None, None, line + list(extra), None), "unexplainedSpeech": ["12.0-16.0 s"]},
                            alt, 0, .04, ears, 3)

    def test_a_wordless_outro(self):
        self.assertIsNotNone(self.outro())
        self.assertIsNone(self.outro(voice=4.0))
        self.assertIsNone(self.outro(free="م"))
        self.assertIsNone(self.outro(extra=[word("114:4", 0, 12, deletionMargin=8.7)]))
        self.assertIsNone(self.outro(extra=[word("2:254", 0, -1, deletionMargin=6.6)]))      # at the other edge


class FullGpu(unittest.TestCase):
    def test_a_file_replaced_between_the_two_readings(self):
        job = lambda status, sha: {"quality": {"issues": ["x"], "notes": []}, "job": {"status": status, "sha256": sha},
                                   "alignment": {"words": [1]}, "_bundle": ("", {})}
        for sha, status in (("a", "pass"), ("b", "hold")):
            with patch.object(E, "_job", side_effect=[job("hold", "a"), job("pass", sha)]), \
                    patch.object(E.PH, "model_name", return_value="muaalem"):
                self.assertEqual(E.run("x", None, "phone")["job"]["status"], status)

    def test_waits_and_tries_again(self):
        job = lambda issue, fault=None: {"quality": {"issues": issue}, "job": {"status": "hold" if issue else "pass", "fault": fault}}
        full = job(["no passage aligned"], "main model (OutOfMemoryError): CUDA out of memory")
        with patch.object(E, "_job", side_effect=[full, full, job([])]) as tries, patch.object(E.time, "sleep"):
            self.assertEqual(E._retried("x", "phone")["job"]["status"], "pass")
            self.assertEqual(tries.call_count, 3)
        with patch.object(E, "_job", return_value=full), patch.object(E.time, "sleep"):
            self.assertIs(E._retried("x", "phone"), full)
        with patch.object(E, "_job", return_value=job(["an unclear word"])) as once:
            E._retried("x", "phone")
            self.assertEqual(once.call_count, 1)

    def test_a_broken_gpu_while_waiting(self):
        full = {"quality": {"issues": ["x"]}, "job": {"status": "hold", "fault": "OutOfMemoryError"}}
        with patch.object(E, "_job", return_value=full), patch("torch.cuda.empty_cache", side_effect=RuntimeError("CUDA")):
            self.assertIs(E._retried("x", "phone"), full)


if __name__ == "__main__":
    unittest.main()
