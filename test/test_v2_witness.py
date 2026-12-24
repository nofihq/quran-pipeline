"""Second-model witness and self-check: counterexamples from the 2026-12-12 Codex review."""
import sys
import unittest
from unittest.mock import patch

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "v2"))
import engine as E  # noqa: E402
import align_phone as AP  # noqa: E402
import phonetic as PH  # noqa: E402
import phones as PN  # noqa: E402


class OwnLettersTest(unittest.TestCase):
    def test_neighbour_is_not_evidence(self):
        # 1:1 الرحيم heard must not confirm an unproven الرحمن
        self.assertLess(E._own_letters("الرحيم", "الله", "الرحمن", "الرحيم"), E.WITNESS_MIN_SIMILARITY)

    def test_fusion_credits_only_own_letters(self):
        # بسمال fuses بسم with half of الله: not evidence for all of الله
        self.assertLess(E._own_letters("بسمال", "بسم", "الله", "الرحمن"), E.WITNESS_MIN_SIMILARITY)

    def test_deleted_word_between_fused_neighbours(self):
        # «قيل لهم» heard as one word with the target between them deleted
        self.assertLess(E._own_letters("واذالهم", "واذا", "قيل", "لهم"), E.WITNESS_MIN_SIMILARITY)

    def test_word_heard(self):
        self.assertGreaterEqual(E._own_letters("منهم", "فامكن", "منهم", "والله"), E.WITNESS_MIN_SIMILARITY)
        self.assertGreaterEqual(E._own_letters("بتمنهموالله", "فامكن", "منهم", "والله"), E.WITNESS_MIN_SIMILARITY)

    def test_each_heard_word_confirms_once(self):
        cache = {"heard": [("نور", 1.0, 1.4)], "silenced": lambda a, b: []}
        still, _ = E._witness(None, [{"key": "24:35", "modelWord": 32, "start": 1.0, "end": 1.4},
                                     {"key": "24:35", "modelWord": 34, "start": 1.2, "end": 1.5}], cache)
        self.assertEqual(len(still), 1)

    def test_word_heard_without_its_audio_is_not_witnessed(self):
        # the letter model completes words from context: still "heard" with the word's
        # whole region silenced is no evidence from that audio (cut-word leaks, 16 Dec)
        path = [{"start": 0.2, "end": 0.9}, {"start": 1.0, "end": 1.1}, {"start": 1.6, "end": 2.2}]
        word = {"key": "24:35", "modelWord": 32, "start": 1.0, "end": 1.1, "pathIndex": 1}
        regions = []
        memory = {"heard": [("نور", 1.0, 1.1)], "silenced": lambda a, b: regions.append((a, b)) or [("نور", 1.0, 1.1)]}
        still, _ = E._witness(None, [word], memory, path=path)
        self.assertEqual(len(still), 1)
        self.assertEqual(regions, [(0.9, 1.6)])     # previous word's end to the next one's start
        acoustic = {"heard": [("نور", 1.0, 1.1)], "silenced": lambda a, b: []}
        still, _ = E._witness(None, [word], acoustic, path=path)
        self.assertEqual(still, [])

    def test_witness_stays_inside_the_words_region(self):
        # Astra review 4: a heard word wholly outside the region (within WITNESS_PAD,
        # beyond the next word's start) is not this word's evidence; and a genuine copy
        # of the word outside the silenced region must not veto it
        path = [{"start": 0.2, "end": 0.9}, {"start": 1.0, "end": 1.1}, {"start": 1.2, "end": 2.2}]
        word = {"key": "24:35", "modelWord": 32, "start": 1.0, "end": 1.1, "pathIndex": 1}
        outside = {"heard": [("نور", 1.25, 1.35)], "silenced": lambda a, b: []}
        still, _ = E._witness(None, [word], outside, path=path)
        self.assertEqual(len(still), 1)
        repeat = {"heard": [("نور", 1.0, 1.1)], "silenced": lambda a, b: [("نور", 1.25, 1.35)]}
        still, _ = E._witness(None, [word], repeat, path=path)
        self.assertEqual(still, [])


class LocalSelfCheckTest(unittest.TestCase):
    def test_second_occurrence_without_overlap_is_kept(self):
        # one shown word (1.6-2.3 s); the same word is heard again from 2.46 s with no subtitle over it.
        # Padding must not let the already-used word explain the second copy.
        arabic = "يَسْتَهْزِءُونَ"
        sk = PH.skeleton(arabic)
        self.assertGreaterEqual(len(sk), PH.MIN_RUN)
        words = [{"key": "2:15", "word": 1, "start": 1.6, "end": 2.3}]
        heard = [(1.6 + 0.1 * i, c) for i, c in enumerate(sk)] + [(2.46 + 0.1 * i, c) for i, c in enumerate(sk)]
        out = PH.compare(heard, 10.0, words, lambda w: arabic)
        self.assertTrue(any(f["kind"] == "heard-not-claimed" for f in out["findings"]), out)


class RestartBothSidesTest(unittest.TestCase):
    """Luhaidan 4:145 (ayats_28): «إِنَّ ٱلْمُنَـٰفِقِينَ فِى ٱلدَّرْكِ ٱلْأَسْفَلِ مِنَ ٱلنَّارِ» broken off at
    ٱلنَّار and started again; the subtitles show both copies at the right times (heard
    independently). The words under the first copy matched letters both before them (4:144's
    end) and after them (the second copy); one span across both sides covered the first copy
    itself and held the clip. The phonemes are the engine's own greedy reading of 32.5-48 s."""
    LETTERS = "مصُمقَاالَلَبِۦۦنَااءِننننَلمُنَاافِقِۦۦنَفِددَركِلءَسمَييَنننَااعءِننننَلمُنَاافِقِۦۦنَفِددَركِلءَسفَييَنن"
    TIMES = "32.56 32.72 32.8 32.96 33.12 33.16 33.2 33.32 33.44 33.52 34.2 34.24 34.4 34.44 34.52 34.64 34.76 34.8 34.88 35.04 35.68 35.72 35.92 36.08 36.2 36.48 36.52 36.68 36.8 36.84 37 37.04 37.08 37.2 37.32 37.36 37.52 37.56 37.64 37.76 37.84 37.88 38.04 38.08 38.24 38.32 38.4 38.52 38.68 38.76 38.88 39.04 39.08 39.24 39.4 39.44 39.6 39.76 39.96 40.12 40.24 40.52 40.56 40.68 40.84 42.92 43.36 43.4 43.64 43.76 43.88 44.24 44.28 44.4 44.6 44.64 44.76 44.8 44.84 44.96 45.08 45.16 45.28 45.32 45.4 45.48 45.6 45.64 45.76 45.84 45.96 46.08 46.12 46.28 46.44 46.48 46.64 46.8 46.84 46.96 47.12 47.16 47.32 47.6 47.64 47.8 47.92"
    FIRST = [("4:144", 15, 32.6, 33.56), ("4:144", 16, 33.8, 35.08), ("4:145", 0, 35.68, 36.56),
             ("4:145", 1, 36.56, 37.96), ("4:145", 2, 38.04, 38.16), ("4:145", 3, 38.16, 38.8),
             ("4:145", 4, 38.84, 39.64), ("4:145", 5, 39.64, 40.16), ("4:145", 6, 40.2, 42.96)]
    SECOND = [("4:145", 0, 43.36, 44.32), ("4:145", 1, 44.32, 45.72), ("4:145", 2, 45.75, 45.88),
              ("4:145", 3, 45.92, 46.56), ("4:145", 4, 46.6, 47.36), ("4:145", 5, 47.37, 47.84),
              ("4:145", 6, 47.88, 48.64)]

    def run_compare(self, shown):
        import present as P
        heard = list(zip(map(float, self.TIMES.split()), self.LETTERS))
        words = [{"key": k, "word": i, "modelWord": i, "start": a, "end": b} for k, i, a, b in shown]
        return PH.compare(heard, 52.87, words, P.word_arabic, spoken=True)

    def test_shown_restart_is_not_a_missed_repeat(self):
        out = self.run_compare(self.FIRST + self.SECOND)
        self.assertFalse([f for f in out["findings"] if f["kind"] == "heard-not-claimed"], out)

    def test_restart_shown_only_once_still_holds(self):
        out = self.run_compare(self.FIRST)
        self.assertTrue([f for f in out["findings"] if f["kind"] == "heard-not-claimed"], out)


class ClaimedRunRecheckTest(unittest.TestCase):
    """3:42 «وطهرك» said twice, the first copy heard as وقهك and both without ر."""
    W = ["ٱصْطَفَىٰكِ", "وَطَهَّرَكِ", "وَطَهَّرَكِ", "وَٱصْطَفَىٰكِ", "عَلَىٰ", "نِسَآءِ"]

    def run_compare(self, heard_words):
        words, heard, t = [], [], 2.0
        for i, w in enumerate(self.W):
            words.append({"key": "3:42", "word": i, "start": t, "end": t + 1.0, "text": w})
            t += 1.2
        for i, sk in heard_words:
            heard += [(words[i]["start"] + 0.1 * k, c) for k, c in enumerate(sk)]
        return PH.compare(heard, 20.0, words, lambda w: w["text"])

    def test_poorly_heard_repeat_copy_is_not_missing(self):
        # the letters the phoneme model really heard (sufyaan.quran 3:42); a global diff
        # alone reports the phantom missing run ركوطهر
        heard = [(0, "صقبك"), (1, "وقهك"), (2, "وطهحك"), (3, "وصطفك"), (4, "عل"), (5, "نسء")]
        out = self.run_compare(heard)
        self.assertFalse([f for f in out["findings"] if f["kind"] == "claimed-not-heard"], out)

    def test_invented_copy_next_to_the_real_one_is_missing(self):
        # the subtitles claim وَٱصْطَفَىٰكِ twice, the reciter said it once; the invented
        # copy sits right after the real one, so a padded window would borrow its sounds
        W = ["وَطَهَّرَكِ", "وَٱصْطَفَىٰكِ", "وَٱصْطَفَىٰكِ", "عَلَىٰ", "نِسَآءِ"]
        sk = [PH.skeleton(w) for w in W]
        self.assertGreaterEqual(len(sk[1]), PH.MIN_RUN)
        words, t = [], 2.0
        for i, w in enumerate(W):
            dur = 0.6 if i in (1, 2) else 1.0
            words.append({"key": "3:42", "word": i, "start": t, "end": t + dur, "text": w})
            t += dur + 0.05
        heard = []
        for i in (0, 1, 3, 4):
            heard += [(words[i]["start"] + 0.08 * k, c) for k, c in enumerate(sk[i])]
        out = PH.compare(heard, 20.0, words, lambda w: w["text"])
        self.assertTrue([f for f in out["findings"] if f["kind"] == "claimed-not-heard"], out)

    def test_absent_word_is_still_missing(self):
        sk = [PH.skeleton(w) for w in self.W]
        heard = [(0, sk[0]), (1, sk[1]), (2, sk[2]), (4, sk[4]), (5, sk[5])]   # واصطفاك never said
        out = self.run_compare(heard)
        self.assertTrue([f for f in out["findings"] if f["kind"] == "claimed-not-heard"], out)


class MutashabihTest(unittest.TestCase):
    sk = staticmethod(AP.word_skeleton)
    fm = staticmethod(AP.word_form)

    def test_slip_into_similar_verse(self):
        self.assertIsNotNone(AP.mutashabih(self.fm("22:56", 5), 0, "و", nxt=self.sk("22:56", 6)))

    def test_phone_table_indices(self):
        # 2:44 تتلون heard as يتلون before الكتاب (2:113 يتلون الكتاب)
        self.assertIsNotNone(AP.mutashabih(self.fm("2:44", 6), 0, "ي", nxt=self.sk("2:44", 7)))
        self.assertIsNone(AP.mutashabih(self.fm("2:44", 7), 2, "ي", prev=self.sk("2:44", 6)))

    def test_phrase_across_ayahs(self):
        # 2:13 ...يعلمون / 2:14 وإذا heard as فإذا (29:64-65 يعلمون فإذا)
        self.assertIsNotNone(AP.mutashabih(self.fm("2:14", 0), 0, "ف", prev=self.sk("2:13", 18)))

    def test_slip_that_also_changes_the_following_vowel(self):
        # 1:7 أنعمت عليهم said as عليكم (2:40 أنعمت عليكم): the vowel after the swapped
        # consonant changes with it
        self.assertIsNotNone(AP.mutashabih(self.fm("1:7", 3), 3, "ك", prev=self.sk("1:7", 2)))

    def test_consonant_coincidence_is_not_a_slip(self):
        # 34:13 اعملوا ءال داود with ع: same consonants as 38:22 على داود, a different word
        self.assertIsNone(AP.mutashabih(self.fm("34:13", 12), 0, "ع",
                                        prev=self.sk("34:13", 11), nxt=self.sk("34:13", 13)))

    def test_lone_substitution_is_not_a_slip(self):
        self.assertIsNone(AP.mutashabih(self.fm("22:56", 5), 0, "ق", nxt=self.sk("22:56", 6)))
        self.assertIsNone(AP.mutashabih(self.fm("22:56", 5), 0, "و"))      # no spoken neighbour


class RecitationSlipTest(unittest.TestCase):
    """22:56 «فالذين امنوا» with ف skipped by the path and و heard in its gap."""

    def run_slip(self, canon_p, other_p, skip):
        lat = AP.PhoneLattice(["22:56"], formulas=False)
        V = lat.emit_classes
        key, mw, a, b = lat.words[5]
        f = next(u for u in range(a, b) if AP._inverse()[int(lat.cls[u]) % V] == "ف")
        waw = PN.vocab()["و"]
        rows, states = [], []
        for u in range(lat.C):
            if lat.unit_kind[u] == 1:
                continue
            p = np.zeros(V)
            if u == f:
                p[int(lat.cls[u]) % V], p[waw] = canon_p, other_p
                rows += [p, p]
                states += [None, None] if skip else [("arc", u), ("arc", u)]
                continue
            p[int(lat.cls[u]) % V] = 1.0
            rows.append(p)
            states.append(("arc", u))
        return AP.recitation_slips(np.array(rows), 0.04, states, lat)

    def test_skipped_consonant_is_judged_on_its_gap(self):
        self.assertEqual([(x["key"], x["modelWord"]) for x in self.run_slip(0.005, 0.85, True)], [("22:56", 5)])

    def test_on_arc_substitution(self):
        self.assertEqual(len(self.run_slip(0.05, 0.9, False)), 1)

    def test_canonical_heard_is_not_a_slip(self):
        self.assertEqual(self.run_slip(0.5, 0.9, False), [])

    def test_clean_first_copy_does_not_hide_a_slip_in_the_second(self):
        lat = AP.PhoneLattice(["22:56"], formulas=False)
        V = lat.emit_classes
        _, _, a, b = lat.words[5]
        f = next(u for u in range(a, b) if AP._inverse()[int(lat.cls[u]) % V] == "ف")
        waw = PN.vocab()["و"]
        rows, states = [], []
        def say(units, slip):
            for u in units:
                if lat.unit_kind[u] == 1:
                    continue
                p = np.zeros(V)
                if u == f and slip:
                    p[int(lat.cls[u]) % V], p[waw] = 0.05, 0.9
                else:
                    p[int(lat.cls[u]) % V] = 1.0
                rows.append(p)
                states.append(("arc", u))
        say(range(lat.C), False)
        say(range(a, lat.C), True)        # the reciter goes back and says it again, with و
        found = AP.recitation_slips(np.array(rows), 0.04, states, lat)
        self.assertEqual([(x["key"], x["modelWord"]) for x in found], [("22:56", 5)])


class PreviousAyahRestartTest(unittest.TestCase):
    order = {"75:30": 0, "75:31": 1, "75:32": 2, "76:1": 3}
    length = {"75:30": 4, "75:31": 4, "75:32": 3, "76:1": 5}

    @staticmethod
    def seq(*runs):
        return [{"key": k, "word": w} for k, ws in runs for w in ws]

    def restart(self, words):
        k = next(i for i, (x, y) in enumerate(zip(words, words[1:])) if self.order[y["key"]] < self.order[x["key"]])
        return E._previous_ayah_restart(words, k, self.order, self.length)

    def test_whole_previous_ayah_said_again(self):
        self.assertTrue(self.restart(self.seq(("75:31", range(4)), ("75:32", range(3)), ("75:31", range(4)), ("75:32", range(3)))))

    def test_restart_mid_ayah_or_two_ayahs_back_holds(self):
        self.assertFalse(self.restart(self.seq(("75:32", range(3)), ("75:31", range(1, 4)))))
        self.assertFalse(self.restart(self.seq(("75:32", range(3)), ("75:30", range(4)))))

    def test_left_ayah_must_be_whole(self):
        # a passage spliced in front (9:113 words 16, 12, 13 then 9:112) starts mid-ayah
        self.assertFalse(self.restart(self.seq(("75:32", [2, 0, 1, 2]), ("75:31", range(4)))))
        self.assertFalse(self.restart(self.seq(("75:31", range(4)), ("75:32", [0]), ("75:31", range(4)), ("75:32", range(3)))))

    def test_restarted_ayah_must_be_finished(self):
        self.assertFalse(self.restart(self.seq(("75:31", range(4)), ("75:32", range(3)), ("75:31", range(2)))))

    def test_restarted_ayah_ending_on_a_cut_word_holds(self):
        words = self.seq(("75:31", range(4)), ("75:32", range(3)), ("75:31", range(4)))
        words[-1]["cut"] = "tail"
        self.assertFalse(self.restart(words))

    def test_no_restart_across_a_surah_boundary(self):
        self.assertFalse(self.restart(self.seq(("76:1", range(5)), ("75:32", range(3)))))


class CorrectedSlipTest(unittest.TestCase):
    """27:10 «إِنَّكَ إِنِّي لَا يَخَافُ»: one letter wrong, corrected at once: no repeat was missed."""
    WORDS = [dict(key="27:10", word=14, modelWord=14, start=31.68, end=33.76)]

    def told(self, letters, second="ءنكءن"):
        ids = PN.vocab()
        def stream(text):
            lp = np.full((400, max(ids.values()) + 1), -20.0)
            lp[:, 0] = 0
            for i, ch in enumerate(text):
                lp[320 + 3 * i, ids[ch]] = 5
            return lp, 0.1
        return E._slip_corrected({"words": self.WORDS}, (31.68, 33.76), (stream("ءنكءن"), stream(second)), letters)

    def test_only_a_slip_all_three_models_hear(self):
        right = [("تخف", 31.2, 31.6), ("انك", 31.84, 32.72), ("اني", 32.96, 33.52), ("لا", 33.8, 33.9)]
        self.assertTrue(self.told(right))
        self.assertFalse(self.told(right, second="ءنءن"))                                   # one phoneme model does not
        self.assertFalse(self.told(right, second="ءنكءنءن"))                                # said right twice
        self.assertFalse(self.told([("اني", 31.84, 32.72), ("اني", 32.96, 33.52)]))         # a true repeat
        self.assertFalse(self.told([("انك", 31.84, 32.72)]))                                # never corrected
        self.assertFalse(self.told([("انك", 31.8, 32.2), ("انت", 32.3, 32.8), ("اني", 32.96, 33.52)]))
        self.assertFalse(self.told([("ربك", 31.84, 32.72), ("اني", 32.96, 33.52)]))         # another word


class SlipIntoAnotherVerseTest(unittest.TestCase):
    def test_short_and_inside_one_verse(self):
        w = lambda key, a, b: dict(key=key, start=a, end=b)
        slip = [w("30:40", 7.7, 9.7), w("30:40", 14.0, 16.1)]
        self.assertTrue(E._slip_within(slip, 9.36, 14.04))
        self.assertFalse(E._slip_within(slip[1:], 9.36, 14.04))                              # nothing of it before
        self.assertFalse(E._slip_within(slip[:1], 9.36, 14.04))
        self.assertFalse(E._slip_within([w("30:39", 7.7, 9.7), slip[1]], 9.36, 14.04))       # another verse
        self.assertFalse(E._slip_within([slip[0], w("30:40", 16.0, 17.0)], 9.36, 15.9))      # too long for a slip


class WordedAsBeforeTest(unittest.TestCase):
    """8:2 «إِذَا ذُكِرَ ٱللَّهُ وَجِلَتْ قُلُوبُهُمْ», then «وَٱلَّذِينَ إِذَا تُلِيَتْ» for «وَإِذَا تُلِيَتْ» (7623457793697156373)."""
    def found(self, places=(5, 6, 7, 2, 3, 9, 10), heard="وَللَذِۦنَءِذَا", second=None, letters=("والذين", "اذا"), key="8:2", **change):
        words = [{"key": key, "word": n, "modelWord": n, "start": float(i), "end": i + .9, "coverage": 1, "support": 1}
                 for i, n in enumerate(places)]
        words[4].update(change)
        stream = lambda text: [(3 + .1 * n, c, 1.0) for n, c in enumerate(text)]
        with patch.object(E.reentry, "_events", side_effect=lambda s: s):
            return E._worded_as_before(words, ((stream(heard),), (stream(second or heard),)),
                                       lambda: [(h, 3.1 + .6 * i, 3.4 + .6 * i) for i, h in enumerate(letters)])

    def test_words_said_again_in_place_of_the_next(self):
        self.assertEqual(self.found(), [(3, 4)])
        self.assertEqual(self.found(heard="للَذِۦنَءِذَا", letters=("الذين", "اذا")), [(3, 4)])
        self.assertEqual(self.found(places=(5, 6, 7, 2, 3, 10, 11)), [])                     # two words left out
        self.assertEqual(self.found(places=(5, 6, 7, 1, 2, 9, 10)), [])                      # not worded alike
        self.assertEqual(self.found(places=(11, 12, 10, 11, 12, 14, 15), key="2:218", heard="يَرجُۥنَرَحمَتَللَاهِ",
                                    letters=("يرجون", "رحمت", "الله")), [])                  # a repeat, then a cut
        self.assertEqual(self.found(places=(5, 6, 7, 8, 9, 10, 11)), [])                     # nothing missing
        self.assertEqual(self.found(second="وَءِذَا"), [])                                   # one model hears «وَإِذَا»
        self.assertEqual(self.found(letters=("واذا",)), [])                                  # or the letter model
        self.assertEqual(self.found(letters=("والذين", "اذا", "ذكر")), [])
        self.assertEqual(self.found(coverage=.667), [])
        self.assertEqual(self.found(cut="tail"), [])


class DrawnOutTest(unittest.TestCase):
    """«دَآئِمُونَ» drawn out for 4 s at the end of 70:23 (7423175216324431137)."""
    def told(self, main="دَااَااءِمُن", second="دَااااءِمُۥۥن", span=(35.8, 37.84), letters=("دايمون",), **ref):
        def read(**more):
            words = [dict(key="70:23", modelWord=n, start=s, end=e, coverage=1, support=1, deletionMargin=50, pace=1, heardRequired=True)
                     for n, s, e in ((3, 33.4, 34.48), (4, 34.54, 38.84))]
            words[1].update(more)
            return dict(status="aligned", words=words, cutWordsNotShown=[], _path=(None, None, words))
        stream = lambda text: [(34.6 + .3 * n, c, 1.0) for n, c in enumerate(text)]
        with patch.object(E.reentry, "_events", side_effect=lambda s: s), patch.object(E.foreign, "_solid", return_value=True):
            return E._drawn_out(read(), read(**ref), span, ((stream(main),), (stream(second),)),
                                lambda: [(h, 34.7 + 2 * i, 37.5 + 2 * i) for i, h in enumerate(letters)])

    def test_only_a_vowel_of_a_word_both_hear_whole(self):
        self.assertTrue(self.told())
        self.assertFalse(self.told(main="دَااءِمُندَاءِم"))                 # said again
        self.assertFalse(self.told(second="دَااءِلمُن"))                    # another sound in it
        self.assertTrue(self.told(main="دَابَاغَاءِمُن"))                    # ornaments of the vowel (86:7)
        self.assertFalse(self.told(main="دَابَاغَاءِمُن", letters=("دايمون", "دايمون")))
        self.assertFalse(self.told(main="دَابَاغَاءِمُن", letters=("قايمون",)))
        self.assertFalse(self.told(main="بَدَاغَاءِمُن"))                    # before the word, not in it
        with patch.object(E, "_consonants", side_effect=("له",) * 3 + ("لهله", "له")), patch.object(E.PN, "_collapse", return_value=""):
            self.assertFalse(self.told())                                    # a short word said twice
        self.assertFalse(self.told(main="دَاامُن"))
        self.assertFalse(self.told(span=(34.0, 36.0)))                      # reaches into the word before
        self.assertFalse(self.told(span=(37.0, 39.5)))                      # or past the word
        self.assertFalse(self.told(end=37.9))
        self.assertFalse(self.told(coverage=.75))


class WordBrokenOffTest(unittest.TestCase):
    """«فَلَـ... فَلَهُمْ جَنَّـٰتُ» (32:19): choked on, then said whole."""
    WORDS = [dict(key="32:19", word=4, modelWord=4, start=55.24, end=56.56, coverage=1.0),
             dict(key="32:19", word=5, modelWord=5, start=57.88, end=58.48, coverage=1.0)]

    def told(self, first, second=None, letters=(), start=57.88, end=58.48):
        def stream(text):
            inv = AP._inverse()
            code = {c: i for i, c in inv.items()}
            lp = np.full((1500, max(inv) + 1), -20.0)
            lp[:, 0] = 0
            for n, c in enumerate(text):
                lp[1420 + 3 * n, 0], lp[1420 + 3 * n, code[c]] = -20.0, 0
            return lp, 0.04
        words = [self.WORDS[0], {**self.WORDS[1], "start": start}]
        return E._broken_off({"words": words}, (start, end), (stream(first), stream(second or first)), list(letters))

    def test_only_the_beginning_of_the_same_word(self):
        self.assertTrue(self.told("فَلَو", "فَلَوُ"))
        self.assertTrue(self.told("فَلَ"))
        self.assertFalse(self.told("فَلَهُم"))                 # said whole: a repeat to show
        self.assertFalse(self.told("فَلَهُن"))                 # or nearly whole
        self.assertFalse(self.told("فَلَو", "فَ"))             # one model hears no beginning of it
        self.assertFalse(self.told("جَنَن"))                   # another word
        for close in (.16, .12, .08, .04):                     # whole, its last letter right before the second copy
            self.assertFalse(self.told("فَلَهُم", start=(1420 + 3 * 6) * .04 + close), close)

    def test_a_whole_word_said_past_the_second_copys_start(self):
        """refine_onsets can start the second copy before the first one's last letter (Astra)."""
        self.assertFalse(self.told("فَلَهُمفَلَهُم", start=57.36))
        for key, n, said in (("1:2", 1, "لِلَاهِ"), ("113:1", 2, "بِرَبِ")):
            words = [{**self.WORDS[0], "key": key, "word": n - 1, "modelWord": n - 1},
                     {**self.WORDS[1], "key": key, "word": n, "modelWord": n, "start": 57.36, "end": 59.0}]
            with patch.object(self, "WORDS", words):
                self.assertFalse(self.told(said * 2, start=57.36, end=59.0), key)

    def test_a_whole_word_said_as_at_a_stop(self):
        words = [{**self.WORDS[0], "key": "18:2", "word": 12, "modelWord": 12},
                 {**self.WORDS[1], "key": "18:2", "word": 13, "modelWord": 13}]
        with patch.object(self, "WORDS", words):
            self.assertFalse(self.told("ءَجڇرَا" + "ءَجڇرَن", start=57.6, end=59.0))
            self.assertFalse(self.told("ءَجڇ", letters=[("اجرا", 57.4, 58.0), ("اجرا", 58.1, 58.4)], start=57.88))

    def test_a_silent_word_only_the_letter_model_placed(self):
        word = {"key": "2:255", "word": 8, "start": 8.0, "end": 8.64}
        self.assertFalse(E._soft_words([word], {"_second": lambda: None, "words": [word]}, [word] * 9, None, .04, None, 0.0))

    def test_a_word_only_the_letter_model_placed_is_no_anchor(self):
        first = {k: v for k, v in self.WORDS[0].items() if k != "modelWord"}
        self.assertFalse(E._broken_off({"words": [first, self.WORDS[1]]}, (57.88, 58.48), (), []))

    def test_other_words_are_not_a_broken_off_one(self):
        self.assertFalse(self.told("فَلَوكَن"))                # more than a broken-off word
        self.assertFalse(self.told("فَلَو", letters=[("فلهم", 56.8, 57.3)]))
        self.assertFalse(self.told("فَلَو", letters=[("ولكن", 56.8, 57.3)]))


class ReturnToRecitedTextTest(unittest.TestCase):
    order, length, seq = PreviousAyahRestartTest.order, PreviousAyahRestartTest.length, staticmethod(PreviousAyahRestartTest.seq)
    def back(self, *runs, cut=None):
        words = self.seq(*runs)
        for i, side in (cut or {}).items():
            words[i]["cut"] = side
        k = next(i for i, (x, y) in enumerate(zip(words, words[1:])) if self.order[y["key"]] < self.order[x["key"]])
        return E._rerecited_restart(words, k, self.order, self.length)

    def test_up_to_the_word_it_left(self):
        self.assertTrue(self.back(("75:31", range(4)), ("75:32", range(2)), ("75:31", range(4)), ("75:32", range(3))))

    def test_the_clip_ends_first(self):
        # 32:16-17, then 32:16 again to its end
        self.assertTrue(self.back(("75:31", range(4)), ("75:32", range(2)), ("75:31", range(4))))
        self.assertTrue(self.back(("75:31", range(4)), ("75:32", range(2)), ("75:31", range(4)), cut={0: "head", -1: "tail"}))
        self.assertFalse(self.back(("75:31", range(4)), ("75:32", range(2)), ("75:31", range(1))))        # one unsure word
        words = self.seq(("109:3", range(5)), ("109:4", range(4)), ("109:3", range(3)))      # or 109:5, after a skipped word
        keys = [f"109:{n}" for n in range(1, 7)]
        order, length = {k: i for i, k in enumerate(keys)}, dict(zip(keys, (3, 4, 5, 5, 5, 4)))
        self.assertFalse(E._rerecited_restart(words, 8, order, length))
        words = self.seq(("109:3", range(5)), ("109:4", range(4)), ("109:3", [0, 1, 0, 1, 2, 3, 4]))
        self.assertFalse(E._rerecited_restart(words, 8, order, length))
        self.assertTrue(self.back(("75:31", range(4)), ("75:32", range(2)), ("75:31", range(2))))
        self.assertFalse(self.back(("75:31", range(1, 4)), ("75:32", range(2)), ("75:31", range(4))))     # lands on new text
        self.assertFalse(self.back(("75:31", range(4)), ("75:32", range(2)), ("75:31", [0, 1, 3])))       # skips a word
        self.assertFalse(self.back(("75:31", range(4)), ("75:32", range(2)), ("75:31", range(4)), cut={7: "tail"}))


class OpeningPreviewTest(unittest.TestCase):
    order = {"99:1": 0, "99:2": 1, "99:3": 2, "99:4": 3, "99:5": 4}
    length = {"99:1": 4, "99:2": 3, "99:3": 4, "99:4": 3, "99:5": 4}
    seq = staticmethod(PreviousAyahRestartTest.seq)

    def preview(self, words):
        k = next(i for i, (x, y) in enumerate(zip(words, words[1:])) if self.order[y["key"]] < self.order[x["key"]])
        return E._opening_preview(words, k, self.order, self.length)

    def full(self):
        return self.seq(*[(k, range(n)) for k, n in self.length.items()])

    def test_hook_recited_again_later(self):
        self.assertTrue(self.preview(self.seq(("99:4", [2]), ("99:5", range(4))) + self.full()))

    def test_hook_never_recited_again_holds(self):
        # a passage spliced in front, or the recitation's halves swapped
        self.assertFalse(self.preview(self.seq(("99:4", [2]), ("99:5", range(4))) + self.full()[:7]))

    def test_hook_must_run_in_order(self):
        self.assertFalse(self.preview(self.seq(("99:4", [0]), ("99:5", range(4))) + self.full()))

    def test_return_inside_the_hook_must_be_a_repeat(self):
        # 99:5 words 2 then 0: a backward jump over word 1, not a repeat (Codex review 19)
        self.assertFalse(self.preview(self.seq(("99:5", [2, 0])) + self.full()))
        self.assertTrue(self.preview(self.seq(("99:5", [0, 1, 0, 1, 2, 3])) + self.full()))

    def test_only_the_first_return(self):
        words = self.seq(("99:2", range(3)), ("99:1", range(4))) + self.full()
        k = next(i for i in range(len(words) - 1) if i > 3 and words[i + 1]["key"] == "99:1")
        self.assertFalse(E._opening_preview(words, k, self.order, self.length))

    def test_hook_cut_inside_holds(self):
        words = self.seq(("99:5", range(4))) + self.full()
        words[1]["cut"] = "tail"
        self.assertFalse(self.preview(words))
        words = self.seq(("99:5", range(4))) + self.full()
        words[0]["cut"] = "head"        # the clip's own start may cut the first word
        self.assertTrue(self.preview(words))


class SilentWordTest(unittest.TestCase):
    """A word claimed over near-silence between two spoken words holds."""
    def words(self):
        return [{"key": "33:33", "word": i, "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(4)]

    def env(self, gap_db):
        env = np.full(300, -20.0)
        env[50:90] = -20.0 - gap_db        # word 1 spans 0.5-0.9 s
        return env

    def test_word_over_background_is_flagged(self):
        self.assertEqual([w["word"] for w in E._silent_words(self.words(), self.env(15.0))], [1])

    def test_soft_spoken_word_passes(self):
        self.assertEqual(E._silent_words(self.words(), self.env(9.0)), [])

    def test_adjacent_filled_words_cannot_vouch_for_each_other(self):
        env = self.env(15.0)
        env[100:140] = -35.0               # word 2 is filled in too
        self.assertEqual([w["word"] for w in E._silent_words(self.words() + [
            {"key": "33:33", "word": 4, "start": 2.0, "end": 2.4}], env)], [1, 2])

    def test_a_run_of_filled_words_holds_against_the_clip_level(self):
        env = np.full(500, -60.0)
        env[0:40] = env[350:390] = -20.0   # only the first and last of 8 words are spoken
        env[400:] = -20.0                  # speech after the passage sets the clip level
        words = [{"key": "33:33", "word": i, "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(8)]
        self.assertEqual([w["word"] for w in E._silent_words(words, env)], [1, 2, 3, 4, 5, 6])
        local = E.PRESENCE_CLIP_DB
        try:
            E.PRESENCE_CLIP_DB = 1000.0    # without the clip floor the middle of the run shields itself
            self.assertEqual(E._silent_words(words, env), [])
        finally:
            E.PRESENCE_CLIP_DB = local

    def test_edge_words_and_formulas_are_not_judged(self):
        ws = self.words()
        ws[0]["key"] = "formula:basmala"
        self.assertEqual(E._silent_words(ws, self.env(15.0)), [])


class MisownedEnglishTest(unittest.TestCase):
    """A clip edge may show English the ownership table gave to an unheard word
    only when the table plainly misplaced it."""
    P = __import__("present")

    def check(self, key, k, t, o):
        e = self.P.verse_english(key)
        W = self.P.verses()[key]["words"]
        cut = e.cut(k)[0]
        return e.misowned(t, o, range(cut, len(e.spans)), [w["english"] for w in W[k:]],
                          [w["english"] for w in W[:k]])

    def test_repeated_word_far_from_its_owner_is_misowned(self):
        self.assertTrue(self.check("4:29", 15, 39, 14))      # "... mercy upon you." given to «منكم»

    def test_close_reordering_keeps_its_meaning(self):
        self.assertFalse(self.check("6:6", 1, 2, 0))         # "Have they not seen": «أَلَمْ»
        self.assertFalse(self.check("109:2", 1, 2, 0))       # "I do not worship": «لَآ»

    def test_duplicate_closed_class_copy_among_heard_words_is_misowned(self):
        # 25:74 from «وَٱجْعَلْنَا»: "the ones who were mindful" was given to «وَٱلَّذِينَ»,
        # whose own "who" opens the verse
        self.assertFalse(self.P.edge_leak("25:74", 10, 12, "start"))
        # 3:160 ending at «غَالِبَ» ("then there is none who can overcome…"): its "who" was
        # given to the unheard «فَمَن» ("then who is it who…"), which owns its own "who"
        self.assertFalse(self.P.edge_leak("3:160", 0, 4, "stop"))
        # cut before «إِمَامًا»: "a good example" is its meaning ("a" is its own, not a duplicate)
        self.assertTrue(self.P.edge_leak("25:74", 0, 11, "stop"))
        # 5:93 from «ٱلصَّـٰلِحَـٰتِ» opens with the unowned "have done" of «وَعَمِلُوا۟»
        self.assertTrue(self.P.edge_leak("5:93", 5, 23, "start"))
        # 7:75 from word 1: "said" is the fronted «قَالَ» itself, not a duplicate
        self.assertTrue(self.P.edge_leak("7:75", 1, 22, "start"))

    def test_quantifier_shared_with_an_unheard_word_must_close(self):
        # 55:39 merges «إِنسٌ» "any man" and «جَآنٌّ» "any jinn" into "neither any human nor
        # unseen being"; ending at «وَلَا» shows "unseen being", the unheard «جَآنٌّ»'s meaning,
        # so the one "any" (given to «جَآنٌّ») is not excused by the heard "any man"
        self.assertTrue(self.P.edge_leak("55:39", 0, 6, "stop"))

    def test_unheard_meaning_must_be_rendered_outside_the_clip(self):
        # 9:54 from word 1: "nothing has prevented them" renders the unheard «وَمَا»
        e = self.P.verse_english("9:54")
        t = next(t for t, o in e.raw if o == 0 and e.token(t) == "not")
        self.assertFalse(self.check("9:54", 1, t, 0))


class EdgeNegationTest(unittest.TestCase):
    """A clip edge never shows the English negation of an unheard Arabic word."""
    P = __import__("present")

    def head(self, key, k):
        """Clip starting at word k (0-based) and running to the ayah's end."""
        W = self.P.verses()[key]["words"]
        e = self.P.verse_english(key)
        cut = e.cut(k)[0]
        return e.negation_unheard([self.P._gloss(w) for w in W], range(k, len(W)), range(cut, len(e.spans)))

    def test_unheard_negations_hold(self):
        for key in ("89:17", "2:48", "5:19", "24:29", "9:6", "68:42", "26:202"):
            W = self.P.verses()[key]["words"]
            hits = [k for k in range(1, len(W)) if self.head(key, k)]
            with self.subTest(key=key):
                self.assertTrue(hits)
        # 26:167 ending at «لَئِن» shows "Unless" for the unheard «لَّمْ»
        e, W = self.P.verse_english("26:167"), self.P.verses()["26:167"]["words"]
        self.assertTrue(e.negation_unheard([self.P._gloss(w) for w in W], range(0, 2), range(0, e.cut(2)[0])))
        self.assertTrue(self.head("89:17", 3))         # "you do not honor", «لَا» unheard
        # "neither" is placed at the heard «وَلَا», but its ordered window is the unheard «لَا»
        self.assertTrue(self.head("48:22", 9))


class EdgeTrimTest(unittest.TestCase):
    """Unowned English at a clip edge stays on the unheard side when it is the unheard
    word's (`edge_trim`); the gate also checks the untrimmed cut, so it never releases."""
    P = __import__("present")

    def test_unheard_unowned_english_is_not_shown(self):
        # 20:114 from «ٱللَّهُ»: "above all" is the unheard «فَتَعَـٰلَى»; "is" is «(is) Allah»'s
        self.assertTrue(self.P.english_for("20:114", 1, 16).startswith("above all"))
        self.assertTrue(self.P.english_for("20:114", 1, 16, head_edge=True).startswith("is Allah"))
        # 87:13 from «يَحْيَىٰ»: the "nor" of the unheard «وَلَا»
        self.assertEqual(self.P.english_for("87:13", 5, 5, head_edge=True), "lives.")

    def test_heard_unowned_english_stays(self):
        # 2:262 from «وَلَا»: the heard negation is never dropped
        self.assertEqual(self.P.english_for("2:262", 21, 23, head_edge=True), "nor shall they grieve.")
        # 2:6 ending at «عَلَيْهِمْ»: "have denied" is the heard «كَفَرُوا۟»'s
        self.assertTrue(self.P.english_for("2:6", 0, 4, tail_edge=True).endswith("who have denied…"))

    def test_untrimmed_unheard_meaning_still_holds(self):
        # 9:126 from «وَلَا»: the trimmed cut hides "neither", but "repent" (the unheard
        # «يَتُوبُونَ», given by the table to «يَذَّكَّرُونَ») is next to it
        self.assertTrue(self.P.edge_leak("9:126", 13, 15, "start"))
        self.assertFalse(self.P.edge_leak("20:114", 1, 16, "start"))

    def test_trim_to_the_edge_words_own_english_passes(self):
        # prayer clips from al-Fatiha's last word: the "nor" of the unheard «وَلَا» is cut
        # away and the English begins with «ٱلضَّآلِّينَ»'s own "those who have gone astray"
        self.assertEqual(self.P.english_for("1:7", 8, 8, head_edge=True), "those who have gone astray.")
        self.assertFalse(self.P.edge_leak("1:7", 8, 8, "start"))

    def test_unowned_pronoun_word_is_located_by_its_gloss(self):
        # 23:103 from «خَسِرُوٓا۟»: "who" locates the unheard «ٱلَّذِينَ» "they [who]"
        self.assertEqual(self.P.english_for("23:103", 5, 9, head_edge=True), "have lost themselves; in Hell they abide.")
        self.assertFalse(self.P.edge_leak("23:103", 5, 9, "start"))
        self.assertEqual(self.P.english_for("23:35", 8, 8, head_edge=True), "will be brought out?")
        self.assertFalse(self.P.edge_leak("23:35", 8, 8, "start"))
        # "Us" of the unheard «لَنَا» follows the heard "reverent": it locates nothing
        self.assertEqual(self.P.english_for("21:90", 18, 18, head_edge=True), "reverent towards Us.")
        # a silent content word may have its English, still shown, on the heard side
        self.assertTrue(self.P.edge_leak("43:74", 5, 5, "start"))  # "Hell"
        self.assertTrue(self.P.edge_leak("40:29", 25, 25, "start"))  # "the way of prudence"


class EdgeTableErrorTest(unittest.TestCase):
    """Ownership-table errors at clip edges that must not hold a correct clip, and the
    real reorderings next to them that must still hold."""
    P = __import__("present")

    def test_only_shown_english_is_checked(self):
        # 9:3 from «فَإِن» to «ٱللَّهِ»: "renounces" (given to the unheard «كَفَرُوا۟») is before the clip
        self.assertFalse(self.P.edge_leak("9:3", 15, 26, "stop"))

    def test_far_stray_inside_one_heard_words_english(self):
        # 9:40: "and aided him" is «وَأَيَّدَهُۥ»'s; the table gives "aided" to the opening «ٱللَّهُ»
        self.assertFalse(self.P.edge_leak("9:40", 16, 22, "start"))
        self.assertFalse(self.P.edge_leak("13:5", 0, 10, "stop"))  # "(resurrected)"
        # real long reorderings: the unheard verb placed after its long subject
        self.assertTrue(self.P.edge_leak("2:109", 1, 32, "start"))  # "would love to turn you back"
        self.assertTrue(self.P.edge_leak("14:23", 1, 16, "start"))  # "were entered into gardens"
        # 2:178 ending at «عُفِىَ»: "is somewhat pardoned" — "somewhat" may be the unheard
        # «شَىْءٌ» "anything", which owns no English; heard, it is excused
        self.assertTrue(self.P.edge_leak("2:178", 0, 15, "stop"))
        self.assertFalse(self.P.edge_leak("2:178", 0, 20, "stop"))

    def test_negation_pairs_with_a_near_unit(self):
        # 4:77 from «قُلْ»: "you will not be dealt with unjustly" is the closing «وَلَا»'s
        self.assertFalse(self.P.edge_leak("4:77", 37, 47, "start"))
        self.assertTrue(self.P.edge_leak("4:82", 1, 12, "start"))  # "not" of «أَفَلَا»

    def test_auxiliary_before_a_heard_participle(self):
        self.assertFalse(self.P.edge_leak("87:14", 2, 3, "start"))  # "who has purified himself"
        # "has always been" is the unheard «وَكَانَ» itself
        self.assertTrue(self.P.edge_leak("4:96", 5, 7, "start"))


class MediaTimelineTest(unittest.TestCase):
    """The declared audio length used to detect a truncated file."""

    def make(self, name, *args):
        import subprocess, tempfile
        tmp = tempfile.TemporaryDirectory(prefix="qp-tl-")
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=6",
                        *args, str(d / name)], check=True)
        return d / name

    def test_matroska_reports_its_container_length_and_packet_end(self):
        t = E.A.media_timeline(self.make("a.mka"))
        self.assertIsNone(t["audio"]["duration"])
        self.assertAlmostEqual(t["container"]["duration"], 6.0, delta=0.1)
        self.assertAlmostEqual(t["container"]["end"], 6.0, delta=0.1)

    def test_bitrate_estimate_is_not_a_declaration(self):
        t = E.A.media_timeline(self.make("a.mp3", "-c:a", "libmp3lame", "-q:a", "4", "-write_xing", "0"))
        self.assertTrue(t["audio"]["estimated"])


class WitnessOwnSpanTest(unittest.TestCase):
    """Codex review 19: the second model's margin uses a three-word window; a word
    it hears nothing of inside its own span must not be confirmed."""

    def test_silent_span_is_not_confirmed(self):
        voc = PN.vocab()
        rows = []

        def frame(c):
            p = np.full(len(voc), 1e-4)
            p[c] = 1.0
            rows.append(np.log(p / p.sum()))
        for _ in range(8):
            frame(0)
        for w, r in enumerate(PN.table()["ayahs"]["112:1"]):
            prev = None
            for ch in (r["start"] if w == 0 else r["wasl"]):
                if ch == prev:
                    frame(0)
                frame(voc[ch])
                frame(voc[ch])
                prev = ch
            for _ in range(3):
                frame(0)
        for _ in range(8):
            frame(0)
        lp = np.array(rows)
        res = AP.align_logprobs(lp, 0.04)
        path = res["_path"]
        i = next(k for k, o in enumerate(path[2]) if (o["key"], o["modelWord"]) == ("112:1", 1))
        o = path[2][i]
        w = [{"key": "112:1", "modelWord": 1, "pathIndex": i}]
        self.assertGreater(AP.second_margins(lp, path, w)[0], 0)
        silent = lp.copy()
        t0, t1 = int(round((o["start"] - AP.OWN_PAD) / 0.04)), int(round((o["end"] + AP.OWN_PAD) / 0.04)) + 1
        silent[t0:t1] = lp[0]          # blank only
        self.assertEqual(AP.second_margins(silent, path, w)[0], -99.0)


class FaintRepeatTest(unittest.TestCase):
    """Codex reviews 19-20: a phrase said twice, the second copy faint (one frame per
    phone at p over blank p-.01 or .32): the decoder shows it once and the pronounced
    self-check must still report the unshown copy."""

    @staticmethod
    def findings(ayahs, after, words, p=.34, blank=.32, pad=8):
        voc = PN.vocab()
        V = len(voc)
        rows = []

        def frame(c, prob=1.0, bl=None):
            q = np.full(V, 1e-4)
            q[c] = prob
            if bl is not None:
                q[0] = bl
                q[q == 1e-4] = (1 - prob - bl) / (V - 2)
            rows.append(np.log(q / q.sum()))

        def word(r, weak=False):
            prev = None
            for ch in r:
                if weak:
                    frame(voc[ch], p, blank)
                    continue
                if ch == prev:
                    frame(0)
                frame(voc[ch])
                frame(voc[ch])
                prev = ch
            for _ in range(3):
                frame(0)
        for _ in range(pad):
            frame(0)
        first = True
        for key in ayahs:
            ayah = PN.table()["ayahs"][key]
            for w, r in enumerate(ayah):
                word(r["start"] if first else r["wasl"])
                first = False
                if (key, w) == after:
                    for k in words:
                        word((ayah[k]["start"] if k == 0 else ayah[k]["wasl"]), weak=True)
        for _ in range(pad):
            frame(0)
        lp = np.array(rows)
        res = AP.align_logprobs(lp, 0.04)
        heard = [(t * 0.04, AP._inverse()[i]) for t, i in AP.greedy(lp)]
        import present as P
        return res, [PH.compare(heard, len(lp) * 0.04, res["words"], P.word_arabic, spoken=spoken)["findings"]
                     for spoken in (False, True)]

    def test_unshown_copy_is_reported(self):
        # 98:1 «ٱلَّذِينَ كَفَرُوا» (words 2-3) twice
        _, both = self.findings(["98:1"], ("98:1", 3), [2, 3])
        for found in both:
            self.assertTrue(any(f["kind"] == "heard-not-claimed" and 2.9 <= f["start"] <= 3.1 for f in found), found)

    def test_glottal_stop_still_counts_toward_run_length(self):
        # 113:1 «قُلْ أَعُوذُ» (words 0-1) twice: without «ء» only five letters are left
        for p in (.23, .3, .39):
            res, (written, spoken) = self.findings(["113:1", "113:2", "113:3"], ("113:1", 1), [0, 1],
                                                   p=p, blank=p - .01, pad=40)
            shown = [(w["key"], w["word"]) for w in res["words"]]
            if shown.count(("113:1", 0)) == 1:     # the decoder showed it once
                self.assertTrue(any(f["kind"] == "heard-not-claimed" for f in spoken), (p, spoken))


class WentOn(unittest.TestCase):
    """25:60: the main model shows «لِلرَّحْمَـٰنِ» again where the others read «وَمَا ٱلرَّحْمَـٰنُ»."""

    def found(self, letters, heard, shown=(4, 5, 4, 5), key="25:60", since=5.3):
        times = [(2.9, 4.5), (4.56, 5.24), (5.4, 7.12), (9.18, 9.96)]
        ayah = [dict(key=key, word=w, start=a, end=b) for w, (a, b) in zip(shown, times)]
        events = [(since + .1 * n, c, 1.0) for n, c in enumerate(heard)]
        with patch.object(E.reentry, "_events", return_value=events):
            return [(x["word"], y["word"]) for x, y in E._went_on(ayah, (None, None), lambda: letters)]

    def test_both_others_must_read_the_ayah_going_on(self):
        on, back = [("وما", 5.6, 5.7), ("الرحمن", 6.4, 6.6)], [("للرحمن", 5.5, 6.6)]
        self.assertEqual(self.found(on, "وَمَررَحمَاان"), [(5, 4)])
        self.assertEqual(self.found([("قالوا", 5.24, 5.32), *on], "وَمَررَحمَاان"), [(5, 4)])      # a late letter
        self.assertEqual(self.found([("وماالرحمن", 5.6, 6.6)], "وَمَررَحمَاان"), [(5, 4)])         # joined
        self.assertEqual(self.found(back, "لِررَحمَاان"), [])           # a real return
        self.assertEqual(self.found(on, "لِررَحمَاان"), [])             # the second model hears it too
        self.assertEqual(self.found(back, "وَمَررَحمَاان"), [])         # the letter model writes it
        self.assertEqual(self.found(on[:1], "وَمَررَحمَاان"), [])       # one word is too little
        self.assertEqual(self.found(on, "وَمَررَحمَاان", (4, 5, 6, 7)), [])

    def test_the_first_word_may_be_shared(self):
        # 2:185 «يُرِيدُ (32) بِكُمُ ٱلْعُسْرَ», shown as «بِكُمُ ٱلْيُسْرَ» (29-30)
        text = [E._shown_text("2:185", n) for n in range(29, 36)]
        two = lambda n: [(text[n - 29], 5.5, 6.2), (text[n - 28], 6.4, 7.0)]
        at = next(n for n in (33, 34) if text[n - 29] == text[0])
        shown = (at - 2, at - 1, 29, 30)
        self.assertEqual(self.found(two(at), "بِكُمُلعُسر", shown, "2:185"), [(at - 1, 29)])
        self.assertEqual(self.found(two(29), "بِكُمُليُسر", shown, "2:185"), [])
        self.assertEqual(self.found(two(at), "بِكُمُليُسر", shown, "2:185"), [])

    def test_letters_are_compared_across_the_whole_phrase(self):
        def case(key, on, back, real):
            says = lambda run: [ch for n in run for ch in E.PN._collapse(E.PN.table()["ayahs"][key][n]["wasl"])]
            text = lambda run: [(E._shown_text(key, n), 5.4 + .5 * i, 5.8 + .5 * i) for i, n in enumerate(run)]
            shown = (on[0] - 2, on[0] - 1, *back[:2])
            return bool(self.found(text(on), says(back if real else on), shown, key, 5.3))
        word = lambda key, text: [n for n in range(len(E.P.verses()[key]["words"])) if E._shown_text(key, n) == text]
        x = word("2:26", "كثيرا")[0]                                     # said twice, dropped by the letter model
        self.assertFalse(case("2:26", (x + 1, x + 2), (x, x + 1), True))
        a, b = word("2:221", "مشركه")[0], word("2:221", "مشرك")[0]
        self.assertTrue(case("2:221", (b, b + 1), (a, a + 1), False))
        # the same two words again, told apart only by the third (40:67 «ثُمَّ مِن نُّطْفَةٍ ثُمَّ مِنْ عَلَقَةٍ»)
        self.assertFalse(case("40:67", (8, 9), (5, 6), True))
        a, b = word("2:134", "كسبت")[0], word("2:134", "كسبتم")[0]
        self.assertTrue(case("2:134", (b - 1, b), (a - 1, a), False))


class LostReturn(unittest.TestCase):
    """Two words of another verse at the clip's end decode as a jump back (edge attack, 22 Dec 2026)."""
    def tail(self, places, said, cut=False):
        words = [{"key": k, "word": n, "start": float(i), "end": i + .9} for i, (k, n) in enumerate(places)]
        words[-1]["cut"] = "tail" if cut else None
        letters = lambda: [(h, len(words) - len(said) + i + .1, len(words) - len(said) + i + .5) for i, h in enumerate(said)]
        return [(w["key"], w["word"]) for w in E._lost_return(words, letters)]

    def test_only_a_return_the_letter_model_wrote_is_shown(self):
        back = [("2:255", 46), ("2:255", 47), ("2:255", 48), ("2:255", 49), ("2:255", 0), ("2:255", 1)]
        self.assertEqual(self.tail(back, ("هداهم", "الله")), back[4:])
        self.assertEqual(self.tail(back, ("الله", "لا")), [])
        self.assertEqual(self.tail(back, ("لا", "الله")), back[4:])
        self.assertEqual(self.tail(back, ("لا", "الله", "الصمد")), back[4:])      # «لا» is the word before's

    def test_the_last_word_again_is_not_the_next_one(self):
        words = [{"key": "24:28", "word": n, "start": n - 4.0, "end": n - 3.12} for n in range(4, 14)]
        for heard, found in (("ارجعوا", []), ("فارجعوا", [14])):
            with patch.object(E, "_letters", return_value=[("ارجعوا", 9.12, 9.76), (heard, 10.16, 11.28)]):
                got = E._recover_edges(np.zeros(int(11.52 * 16000)), {"words": words, "unexplainedSpeech": ["9.24-11.52 s"]}, {})
            self.assertEqual([w["word"] for w in got], found)

    def test_an_earlier_word_again_is_not_the_next_one(self):
        """64:3 left at «فَأَحْسَنَ», then «وَصَوَّرَكُمْ» again; 3:4 opened «إِنَّ إِنَّ» (Astra)."""
        def found(key, words, letters, length, span):
            with patch.object(E, "_letters", return_value=letters):
                got = E._recover_edges(np.zeros(int(length * 16000)), {"unexplainedSpeech": [span], "words": [
                    {"key": key, "word": n, "start": s, "end": e} for n, s, e in words]}, {})
            return [w["word"] for w in got]
        left = [(n, n + .2, n + 1.1) for n in range(5)] + [(5, 5.68, 6.6)]
        self.assertEqual(found("64:3", left, [("فاحسن", 5.92, 6.56), ("وصوركم", 6.96, 7.84)], 8, "5.68-8.00 s"), [])
        opened = [(6, .96, 1.76)] + [(n, n - 5, n - 4.1) for n in range(7, 12)]
        self.assertEqual(found("3:4", opened, [("ان", .08, .64), ("ان", 1.2, 1.6)], 8.64, "0.00-2.08 s"), [])

    def test_a_beginning_that_shares_a_letter_with_the_whole_word(self):
        said = lambda text, t: [(round(t + .08 * n, 2), c) for n, c in enumerate(text)]
        for whole, first, second, copies in (("مقم", "مَقَا", "مَقَامُ", 1), ("مقم", "مَقَام", "مَقَامُ", 2),
                                             ("حدد", "حُدُۥ", "حُدُۥدُ", 1), ("حدد", "حُدُۥد", "حُدُۥدُ", 2)):
            self.assertEqual(E._whole_copies(said(first, 4.88) + said(second, 6.12), {whole}, .5), copies, first)
        self.assertEqual(E._whole_copies(said("بِرَبِرَبِ", 4.0), {"برب"}, .25), 2)      # one ب for both
        self.assertEqual(E._consonants("رَبببِ"), "رب")

        for breath, copies in ((.5, 2), (.25, 1)):                                  # .44 s between them
            self.assertEqual(E._whole_copies(said("مَقَا", 5.44) + said("مَقَامُ", 6.12), {"مقم"}, breath), copies)

    def test_a_return_before_a_cut_takbir_or_spelled_another_way(self):
        ikhlas = [("112:2", 0), ("112:2", 1)] + [("112:3", n) for n in range(4)] + [("112:2", 0), ("112:2", 1)]
        words = [{"key": k, "word": n, "start": i * .8, "end": i * .8 + .7} for i, (k, n) in enumerate(ikhlas)]
        end = words[-1]["end"]
        for said, lost in ((("الله", "الصمد"), 0), (("الله", "الاحد"), 2)):
            letters = [(said[0], 4.9, 5.4), (said[1], 5.7, 6.2), ("الله", end + .02, end + .3)]
            self.assertEqual(len(E._lost_return(words, lambda: letters)), lost)
            self.assertEqual(len(E._lost_return(words, lambda: [("".join(said), 4.9, 6.2)])), lost)     # written as one
        # the word before run into it
        for last, lost in (("الصمد", 0), ("الاحد", 2)):
            for start in (4.0, 4.08):
                self.assertEqual(len(E._lost_return(words, lambda: [("يولدالله", start, 5.36), (last, 5.68, 6.16)])), lost)
        # the first word written a frame before the word before it ends
        until, near = words[-3]["end"], words[-2]["start"]
        for first, lost in (("الله", 0), ("الرب", 2)):
            letters = [("يولد", until - .6, until - .2), (first, until - .1, until - .01), ("الصمد", 5.68, 6.16)]
            self.assertEqual(len(E._lost_return(words, lambda: letters)), lost, first)
            for late in (0, .08):
                letters = [("يولد", until - .6, until - .2), (first, until - .22 + late, until + .14 + late), ("الصمد", 5.68, 6.16)]
                self.assertLess(near - until, .2)
                self.assertEqual(len(E._lost_return(words, lambda: letters)), lost, (first, late))
        # «الٓمٓصٓ» (7:1) after 2:2 is not 2:1 again
        opening = [("2:1", 0)] + [("2:2", n) for n in range(7)] + [("2:1", 0)]
        self.assertEqual(self.tail(opening, ("المص",)), [("2:1", 0)])
        self.assertEqual(self.tail(opening, ("الم",)), [])
        # «وَإِنَّهُمْ» (26:55) sounds like «وَإِنْ هُمْ» (2:78)
        back = [("2:78", n) for n in (*range(10), 7, 8)]
        self.assertEqual(self.tail(back, ("وانهم",)), back[-2:])
        self.assertEqual(self.tail(back, ("وان", "هم")), [])
        # 103:1 said again and cut just into «إِنَّ»: only the cut word goes
        back = [("103:1", 0)] + [("103:2", n) for n in range(4)] + [("103:1", 0), ("103:2", 0)]
        self.assertEqual(self.tail(back, ("والعصر", "ا"), cut=True), back[-1:])
        self.assertEqual(self.tail(back, ("والقصر", "ا"), cut=True), back[-2:])
        self.assertEqual(self.tail(back, ("والعصر", "لقد"), cut=True), back[-2:])
        self.assertEqual(self.tail(back, ("هو", "والعصر"), cut=True), back[-2:])
        self.assertEqual(self.tail(back, ("والعصرا",), cut=True), back[-1:])
        self.assertEqual(self.tail(back, ("والقصرا",), cut=True), back[-2:])
        self.assertEqual(self.tail(back, ("والعصرل",), cut=True), back[-2:])
        # «عَلِيمًا» is not «عَلَىٰ مَا», the word before it run in or not (4:54)
        words = [{"key": "4:54", "word": n, "start": i * .8, "end": i * .8 + .7} for i, n in enumerate((0, 1, 2, 3, 4, 5, 6, 3, 4))]
        for letters, lost in (([("الله", 4.88, 5.45), ("عليما", 5.68, 7.0)], 2), ([("اللهعليما", 4.88, 7.0)], 2),
                              ([("اللهعلي", 4.88, 6.2), ("ما", 6.45, 7.0)], 0)):
            self.assertEqual(len(E._lost_return(words, lambda: letters)), lost, letters)
        # the letter model's verse opens with a sign that spells nothing (2:26)
        back = [("2:26", n) for n in (*range(8), 0, 1)]
        self.assertEqual(self.tail(back, ("من", "الله")), back[-2:])
        self.assertEqual(self.tail(back, ("ان", "الله")), [])
        # «مَا لَهُۥ» (52:8) sounds like «مَالَهُۥٓ» (104:3)
        self.assertEqual(self.tail([("104:3", n) for n in (0, 1, 2, 3, 2)], ("ما", "له")), [("104:3", 2)])
        jam = [("104:2", n) for n in range(4)] + [("104:3", n) for n in (0, 1, 2, 3, 2)]
        words = [{"key": k, "word": n, "start": i * .8, "end": i * .8 + .72} for i, (k, n) in enumerate(jam)]
        for letters, lost in (([("ما", 6.48, 6.72), ("له", 6.88, 7.1)], 1), ([("ماله", 6.48, 7.1)], 0)):
            self.assertEqual(len(E._lost_return(words, lambda: letters)), lost, letters)
        back = [("8:6", n) for n in (2, 3, 4, 5, 3, 4)]
        self.assertEqual(self.tail(back, ("بعدما", "تبين")), [])
        self.assertEqual(self.tail(back, ("بعدما", "كانما")), back[4:])
        self.assertEqual(self.tail([("12:41", n) for n in (0, 1, 2, 3, 0, 1)], ("يصيحبي", "السجن")), [])

    def test_a_short_repeated_ayah_cut_in_a_repeat(self):
        for places in ([0, 0, 1, 2, 0], [0, 1, 2, 0, 1, 2, 0]):
            self.assertEqual(self.tail([("1:4", n) for n in places], ("مل",)), [])

    def test_a_pause_sign_leaves_no_space(self):
        self.assertEqual(E._shown_text("30:40", 8), E._word_text("30:40", 8))
        # 2:2 «لَا رَيْبَ ۛ فِيهِ ۛ» left for its own beginning
        back = [("2:2", n) for n in range(7)] + [("2:2", 3)]
        self.assertEqual(self.tail(back, ("ريب",)), [])

    def test_a_return_the_clip_cuts_off(self):
        """108:1 «إِنَّآ أَعْطَيْنَـٰكَ» again, ending before its last letter (Astra)."""
        words = [{"key": "108:1", "word": n, "modelWord": n, "start": i + .2, "end": i + 1.1} for i, n in enumerate((0, 1, 2, 0, 1))]
        words[-1]["cut"] = "tail"
        self.assertEqual(E._lost_return(words, lambda: []), [])         # too little is left without it
        more = [{**w, "key": "108:3", "start": w["start"] + 5, "end": w["end"] + 5} for w in words]
        more = [{**more[0], "key": "108:2", "word": 2, "modelWord": 2, "start": 4.0, "end": 4.9}] + more
        for last, lost in (("شاني", 0), ("شا", 0), ("الحمد", 2)):
            self.assertEqual(len(E._lost_return(more, lambda: [("ان", 8.3, 8.6), (last, 9.3, 9.95)])), lost, last)

    def test_a_word_the_models_count_differently_is_compared_with_itself(self):
        back = [("2:181", n) for n in range(6, 13)] + [("2:181", 11)]
        self.assertEqual(self.tail(back, (E.A.norm(E.P.verses()["2:181"]["words"][11]["arabic"]),)), [])

    def test_a_phrase_said_again_to_where_it_was_left_stays(self):
        self.assertEqual(self.tail([("69:33", 4), ("69:33", 5), ("69:33", 4), ("69:33", 5)], ()), [])
        self.assertEqual(self.tail([("69:33", 3), ("69:33", 4), ("69:33", 5)], ()), [])


if __name__ == "__main__":
    unittest.main()
