"""v2 aligner text handling: basmala prefix, superscript alef, fixed formulas."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/v2"))

import align as A  # noqa: E402
import present as P  # noqa: E402


class BasmalaTest(unittest.TestCase):
    def test_basmala_is_not_part_of_ayah_one(self):
        text = A.assets()[1]
        self.assertEqual(text["99:1"][0], "اذا")
        self.assertEqual(text["1:1"], A.BASMALA)            # the basmala as an ayah
        self.assertEqual(text["27:30"][-4:], A.BASMALA)     # basmala inside an ayah
        self.assertEqual([k for k in A.assets()[3] if k.endswith(":1") and text[k][:4] == A.BASMALA], ["1:1"])

    def test_model_and_display_words_stay_in_step(self):
        text = A.assets()[1]
        for key in A.assets()[3]:
            self.assertEqual(len(A.model_to_corpus(key)), len(text[key]), key)
            self.assertEqual(len(A.ibtida_points()[key]), len(text[key]), key)


class SuperscriptAlefTest(unittest.TestCase):
    def test_positions_follow_the_uthmani_spelling(self):
        self.assertEqual(A.dagger_alefs("3:194")[9], (4,))      # ٱلْقِيَٰمَةِ -> القي|مه
        self.assertEqual(A.dagger_alefs("13:29")[3], (3, 5))    # ٱلصَّٰلِحَٰتِ
        self.assertEqual(A.dagger_alefs("99:1"), ((),) * 4)

    def test_full_alef_spelling_is_accepted_only_there(self):
        lat = A.Lattice(["3:194"], formulas=False)
        index = A.classes()[2]
        word = next(i for i, (k, w, *_) in enumerate(lat.words) if w == 9)
        spans = {(int(s), int(e)) for s, e, c, wi in zip(lat.start, lat.end, lat.cls, lat.word)
                 if wi == word and c == index.get("القيام")}
        a = lat.words[word][2]
        self.assertIn((a, a + 5), spans)                      # القيام spells canonical القيم (of القيمه)
        self.assertNotIn(index.get("القيام"), set(lat.cls[lat.word != word]))


class FormulaTest(unittest.TestCase):
    def test_formulas_have_no_ayah_identity_and_vetted_english(self):
        lat = A.Lattice(["99:1", "99:2"])
        keys = [k for k, *_ in lat.words]
        self.assertEqual(keys[0], "formula:takbir")
        self.assertEqual(keys[-1], "formula:takbir_end")
        self.assertEqual(list(dict.fromkeys(keys))[1], "formula:istiadhah")
        self.assertNotIn("formula:amin", keys)                # only after al-Fatiha
        self.assertEqual([k for k, *_ in A.Lattice(["1:6", "1:7"]).words][-1], "formula:amin")
        self.assertTrue(all(A.is_formula(k) for k in keys if not k[0].isdigit()))
        for key, (arabic, english) in P.FORMULAS.items():
            words = A.FORMULAS_BEFORE.get(key) or A.FORMULAS_AFTER[key]
            self.assertEqual(len(arabic), len(words), key)
            self.assertEqual(len(english), len(words), key)
        self.assertNotIn("formula:bismillah", [k for k, *_ in A.Lattice(["1:1", "1:2"]).words])

    def test_formula_cards_never_carry_an_ayah_marker(self):
        words = [{"key": "formula:bismillah", "word": i, "start": i * 0.8, "end": i * 0.8 + 0.7} for i in range(4)]
        import numpy as np
        env = np.full(1000, -80.0)
        cards = P.formula_cards(words, env, None, {id(w): w["end"] + 0.1 for w in words})
        self.assertTrue(cards)
        self.assertFalse(any(c.marker for c in cards))
        self.assertEqual(" ".join(c.english for c in cards),
                         "In the name of Allah, the Most Compassionate, the Most Merciful.")


class FormulaPlacementTest(unittest.TestCase):
    """Codex review 19: the decoder's unit closure can skip ayah units into a
    formula; placement is checked on the decoded path (synthetic posteriors that
    say each phoneme of the given forms twice)."""

    @staticmethod
    def align(seq, prayer=False):
        import numpy as np
        import align_phone as AP
        import phones as PN
        voc = PN.vocab()
        rows = []

        def frame(c):
            p = np.full(len(voc), 1e-4)
            p[c] = 1.0
            rows.append(np.log(p / p.sum()))
        for _ in range(8):
            frame(0)
        for key, w, form in seq:
            prev = None
            text = w if key == "raw" else \
                (PN.table()["formulas"] if A.is_formula(key) else PN.table()["ayahs"])[key][w][form]
            for ch in text:
                if ch == prev:
                    frame(0)
                frame(voc[ch])
                frame(voc[ch])
                prev = ch
            for _ in range(3):
                frame(0)
        for _ in range(8):
            frame(0)
        return AP.align_logprobs(np.array(rows), 0.04, prayer=prayer)

    @staticmethod
    def ayah(key, words=None):
        import phones as PN
        return [(key, w, "wasl") for w in (words or range(len(PN.table()["ayahs"][key])))]

    def test_prayer_al_fatiha_amin_then_another_surah(self):
        import present as P
        amin = [("formula:amin", 0, "stop")]
        n17 = len(__import__("phones").table()["ayahs"]["1:7"])
        body = self.ayah("2:54", range(8))
        keys = lambda res: [(w["key"], w["word"]) for w in res["words"]]
        # the imam ends al-Fatiha, Āmīn, then 2:54: shown as said, no gap, no hold
        res = self.align(self.ayah("1:7", range(n17 - 3, n17)) + amin + body, prayer=True)
        self.assertEqual(keys(res)[:5], [("1:7", n17 - 3), ("1:7", n17 - 2), ("1:7", n17 - 1),
                                         ("formula:amin", 0), ("2:54", 0)])
        self.assertFalse(res["incompleteFormulas"])
        ayah_words = [w for w in res["words"] if not w["key"].startswith("formula")]
        after = frozenset(id(w) for x, w in zip(res["words"], res["words"][1:]) if x["key"] == "formula:amin")
        self.assertEqual(P.runs(ayah_words, after)[1], [])
        # a clip opening on Āmīn, cut just after al-Fatiha
        res = self.align(amin + body, prayer=True)
        self.assertEqual(keys(res)[:2], [("formula:amin", 0), ("2:54", 0)])
        self.assertFalse(res["incompleteFormulas"])
        # without Āmīn, al-Fatiha's end straight into 2:54 is a gap
        res = self.align(self.ayah("1:7", range(n17 - 3, n17)) + body, prayer=True)
        ayah_words = [w for w in res["words"] if not w["key"].startswith("formula")]
        if ayah_words[0]["key"] == "1:7":
            self.assertTrue(P.runs(ayah_words)[1])
        # no passage starts with Āmīn in the middle of an ayah
        res = self.align(amin + self.ayah("2:54", range(3, 10)), prayer=True)
        if res["words"] and res["words"][0]["key"] == "formula:amin":
            self.assertTrue(res["incompleteFormulas"])

    def test_takbir_repeated_by_a_second_voice(self):
        takbir = [("formula:takbir", 0, "start"), ("formula:takbir", 1, "stop")]
        res = self.align(takbir + takbir + self.ayah("32:16", range(6)))
        keys = [(w["key"], w["word"]) for w in res["words"]]
        self.assertEqual(keys[:5], [("formula:takbir", 0), ("formula:takbir", 1), ("formula:takbir", 0),
                                    ("formula:takbir", 1), ("32:16", 0)])
        self.assertFalse(res["incompleteFormulas"])

    def test_amin_only_right_after_al_fatiha(self):
        amin = [("formula:amin", 0, "stop")]
        good = self.align(self.ayah("1:6") + self.ayah("1:7") + amin)
        self.assertEqual(good["words"][-1]["key"], "formula:amin")
        self.assertEqual(good["incompleteFormulas"], [])
        self.assertTrue(self.align(self.ayah("1:6") + amin)["incompleteFormulas"])
        # «ٱلضَّآلِّينَ» with its ending skipped, then Āmīn (Codex review 20)
        import phones as PN
        last = PN.table()["ayahs"]["1:7"][-1]["wasl"]
        for n in (1, 2, 3):
            seq = self.ayah("1:6") + self.ayah("1:7", range(len(PN.table()["ayahs"]["1:7"]) - 1))
            res = self.align(seq + [("raw", last[:-n], None)] + amin)
            if res["words"] and res["words"][-1]["key"] == "formula:amin":
                self.assertTrue(res["incompleteFormulas"], n)

    def test_takbir_never_inside_an_ayah(self):
        # 29:45 «وَلَذِكْرُ ٱللَّهِ أَكْبَرُ»: a cut after it must not become a takbir
        takbir_end = [("formula:takbir_end", 0, "start"), ("formula:takbir_end", 1, "stop")]
        self.assertTrue(self.align(self.ayah("29:45", range(8, 15)) + takbir_end)["incompleteFormulas"])
        takbir = [("formula:takbir", 0, "start"), ("formula:takbir", 1, "wasl")]
        self.assertTrue(self.align(takbir + self.ayah("29:45", range(17, 21)))["incompleteFormulas"])
        self.assertEqual(self.align(self.ayah("29:44") + takbir_end)["incompleteFormulas"], [])


class RetryKeepsBodyTest(unittest.TestCase):
    """Codex review 22: a retry may replace only the original's unexplained opening."""
    def setUp(self):
        import engine as E
        self.keeps = E._keeps_body
        w = lambda k, n, a, b: {"key": k, "word": n, "modelWord": n, "start": a, "end": b}
        self.w = w
        self.original = {"unexplainedSpeech": ["0.00-0.90 s"],
                         "words": [w("23:83", 3, 1.0, 1.5), w("23:84", 0, 2.0, 2.4), w("23:84", 1, 2.5, 3.0)]}

    def test_dropping_an_original_word_is_refused(self):
        alt = {"words": [self.w("23:89", 0, 0.1, 0.8), self.w("23:84", 0, 2.0, 2.4), self.w("23:84", 1, 2.5, 3.0)]}
        self.assertFalse(self.keeps(alt, self.original))

    def test_moving_a_kept_word_is_refused(self):
        alt = {"words": [self.w("23:89", 0, 0.1, 0.8), self.w("23:83", 3, 1.0, 1.5),
                         self.w("23:84", 0, 2.0, 2.4), self.w("23:84", 1, 3.5, 4.0)]}
        self.assertFalse(self.keeps(alt, self.original))

    def test_replacing_only_the_opening_is_kept(self):
        alt = {"words": [self.w("23:89", 0, 0.1, 0.8)] + self.original["words"]}
        self.assertTrue(self.keeps(alt, self.original))


class DetourTest(unittest.TestCase):
    """A short stretch from elsewhere, left again for the line the reciter was on."""

    @staticmethod
    def words(spec):
        t, out = 0.0, []
        for key, word in spec:
            out.append({"key": key, "word": word, "start": t, "end": t + 0.5})
            t += 0.5
        return out

    def test_early_next_opening_then_back_is_a_detour(self):
        import engine as E
        w = self.words([("23:88", i) for i in range(11)] + [("23:85", 0), ("23:85", 1)]
                       + [("23:88", i) for i in range(6, 14)])
        self.assertEqual(E._detours(w), [(11, 12)])

    def test_restart_that_continues_is_not_a_detour(self):
        import engine as E
        w = self.words([("23:88", i) for i in range(11)] + [("23:85", i) for i in range(5)]
                       + [("23:86", i) for i in range(4)])
        self.assertEqual(E._detours(w), [])

    def test_repeat_inside_the_line_is_not_a_detour(self):
        import engine as E
        w = self.words([("23:88", i) for i in range(11)] + [("23:88", i) for i in range(6, 14)])
        self.assertEqual(E._detours(w), [])

    def test_verse_said_again_after_one_word_of_the_next_is_a_repeat(self):
        import engine as E
        verse = [("69:31", i) for i in range(3)]
        w = self.words(verse + [("69:32", 0)] + verse + [("69:32", i) for i in range(4)])
        self.assertEqual(E._detours(w), [])

    def test_a_clip_opening_inside_a_verse_it_then_repeats(self):
        import engine as E
        w = self.words([("75:31", 2), ("75:31", 3)] + [("75:32", i) for i in range(3)]
                       + [("75:31", i) for i in range(4)] + [("75:32", i) for i in range(3)])
        self.assertEqual(E._detours(w), [])

    def test_earlier_verse_said_by_mistake_is_still_a_detour(self):
        import engine as E
        w = self.words([("23:85", i) for i in range(5)] + [("23:88", i) for i in range(11)]
                       + [("23:85", 0), ("23:85", 1)] + [("23:88", i) for i in range(6, 14)])
        self.assertEqual(E._detours(w), [(16, 17)])

    def test_long_stretch_is_not_a_detour(self):
        import engine as E
        w = self.words([("23:88", i) for i in range(11)] + [("2:255", i) for i in range(8)]
                       + [("23:88", i) for i in range(6, 14)])
        self.assertEqual(E._detours(w), [])

    def test_single_word_is_not_a_detour(self):
        import engine as E
        w = self.words([("23:88", i) for i in range(11)] + [("23:85", 0)]
                       + [("23:88", i) for i in range(6, 14)])
        self.assertEqual(E._detours(w), [])


class GapSafetyTest(unittest.TestCase):
    """Review 15 Dec (Astra): a gap excuses only what it provably holds."""

    words = staticmethod(DetourTest.words)

    def test_run_breaks_at_a_gap(self):
        import engine as E
        w = self.words([("1:2", i) for i in range(4)])   # 0-2 s
        self.assertEqual(E._longest_run(w), 4)
        self.assertEqual(E._longest_run(w, [(1.0, 1.0)]), 2)

    def test_gap_excuses_only_words_it_removed(self):
        import engine as E
        w = [{"key": "1:2", "word": 0, "start": 0.0, "end": 0.5},
             {"key": "1:3", "word": 1, "start": 3.0, "end": 3.5}]
        gaps = [(0.6, 2.9)]
        # 1:2:1, 1:2:2, 1:2:3 and 1:3:0 lie between: excused only when all were decoded there
        hidden = {("1:2", 1), ("1:2", 2), ("1:2", 3), ("1:3", 0)}
        inside = lambda ids, t=1.5: frozenset((k, n, t, t + 0.3) for k, n in ids)
        self.assertEqual(E._skips(w, gaps, inside(hidden)), [])
        self.assertEqual(len(E._skips(w, gaps, inside(hidden - {("1:2", 2)}))), 1)
        self.assertEqual(len(E._skips(w, gaps)), 1)
        # the same words left untitled in another gap (after y) do not excuse this jump
        self.assertEqual(len(E._skips(w, gaps + [(4.0, 6.0)], inside(hidden, 5.0))), 1)

    def test_unheard_voice_never_proves_words_unsaid(self):
        # Review 15 Dec (Astra): 2.5 s of voiced audio the phoneme model hears as blank
        # (a sung «نُورٍ») between x and y may be the missing words: no skip is proven.
        import engine as E
        import numpy as np
        frame, n = 0.04, 100                       # 4 s
        lp = np.full((n, 5), np.log(0.01)); lp[:, 0] = np.log(0.96)   # blank everywhere
        env = np.full(400, -60.0); env[:40] = -10.0; env[100:350] = -12.0   # loud 0-0.4 s, 1-3.5 s
        self.assertAlmostEqual(E._unheard_voiced(lp, frame, env, 1.0, 3.5), 2.5, places=1)
        self.assertEqual(E._unheard_voiced(lp, frame, env, 0.5, 0.9), 0.0)    # quiet: a pause
        x = {"key": "1:2", "modelWord": 0, "start": 0.0, "end": 1.0}
        y = {"key": "1:2", "modelWord": 2, "start": 3.5, "end": 4.0}
        self.assertFalse(E._left_out(lp, frame, x, y, env))

    def test_between_lists_canonical_words_in_order(self):
        import engine as E
        import phones as PN
        last = len(PN.table()["ayahs"]["1:2"]) - 1
        got = E._between({"key": "1:2", "modelWord": last - 1}, {"key": "1:3", "modelWord": 1})
        self.assertEqual(got, [("1:2", last), ("1:3", 0)])
        self.assertIsNone(E._between({"key": "1:3", "modelWord": 1}, {"key": "1:2", "modelWord": 0}))
        self.assertIsNone(E._between({"key": "1:7", "modelWord": 0}, {"key": "2:1", "modelWord": 0}))


if __name__ == "__main__":
    unittest.main()
