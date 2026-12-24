"""One-model (muaalem phoneme) aligner: decoding and gates, without audio."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v2"))
import align_phone as AP  # noqa: E402
import phones as PN  # noqa: E402


def ideal_logprobs(lat, units, hold=3, gap=2):
    """Frames that say exactly these lattice units, separated by blanks."""
    V = lat.emit_classes
    rows = []
    for u in units:
        rows += [int(lat.cls[u]) % V] * hold + [0] * gap
    lp = np.full((len(rows) + 10, V), -30.0)
    lp[:5, 0] = lp[-5:, 0] = 0.0
    for t, c in enumerate(rows):
        lp[t + 5, c] = 0.0
    return lp


def word_units(lat, key, w):
    return [u for u in range(len(lat.cls)) if lat.words[int(lat.word[u])][:2] == (key, w) and lat.unit_kind[u] != 1]  # the connected (wasl) form


class DecodeTest(unittest.TestCase):
    def test_repeat_is_a_separate_occurrence(self):
        key = "112:1"
        lat = AP.PhoneLattice([key], formulas=False)
        n = len(PN.table()["ayahs"][key])
        said = list(range(n)) + list(range(n - 2, n))       # whole ayah, then its last two words again
        units = [u for w in said for u in word_units(lat, key, w)]
        r = AP.align_logprobs(ideal_logprobs(lat, units), 0.04)
        self.assertEqual(r["status"], "aligned")
        got = [(w["key"], w["word"]) for w in r["words"]]
        display = [(key, j) for w in said for j in PN.corpus_map(key)[w]]
        self.assertEqual(got, display)
        self.assertEqual(r["unexplainedSpeech"], [])


class LocalEvidenceTest(unittest.TestCase):
    def test_forced_score_prefers_the_spoken_units(self):
        cl = np.full((9, 4), -30.0)
        cl[0:3, 1] = cl[3:6, 0] = cl[6:9, 2] = 0.0          # says unit 1, pause, unit 2
        self.assertGreater(AP._forced_score(cl, [1, 2]), AP._forced_score(cl, [1]) + 20)
        self.assertGreater(AP._forced_score(cl, [1, 2]), AP._forced_score(cl, [1, 2, 2]) + 20)

    def test_spoken_words_are_proven_and_not_doubled(self):
        key = "112:1"
        lat = AP.PhoneLattice([key], formulas=False)
        n = len(PN.table()["ayahs"][key])
        units = [u for w in range(n) for u in word_units(lat, key, w)]
        r = AP.align_logprobs(ideal_logprobs(lat, units), 0.04)
        self.assertEqual((r["unprovenWords"], r["hiddenRepeats"]), ([], []))


class GateTest(unittest.TestCase):
    def test_identical_ayah_text_elsewhere_is_ambiguous(self):
        t = PN.table()["ayahs"]
        lone = [{"key": "55:13", "modelWord": w} for w in range(len(t["55:13"]))]
        self.assertIn("55:16", AP.duplicate_span(lone))
        both = lone + [{"key": "55:14", "modelWord": w} for w in range(len(t["55:14"]))]
        self.assertEqual(AP.duplicate_span(both), [])

    def test_speech_the_path_does_not_explain_is_reported(self):
        lat = AP.PhoneLattice(["112:1"], formulas=False)
        lp = np.full((200, lat.emit_classes), -30.0)
        lp[:, 0] = 0.0
        states = [("blank",)] * 200
        occs = [{"start": 0.0, "end": 1.0}, {"start": 7.0, "end": 8.0}]
        self.assertEqual(AP.unexplained_speech(lp, 0.04, states, lat, occs), [])     # silence
        lp[30:120, 0] = np.log(0.7)
        lp[30:120, 5] = np.log(0.3)                                                  # mumbling
        self.assertEqual(len(AP.unexplained_speech(lp, 0.04, states, lat, occs)), 1)

    def test_merged_display_word_keeps_the_weaker_half(self):
        key = "2:181"
        cmap = PN.corpus_map(key)
        i = next(i for i in range(len(cmap) - 1) if set(cmap[i]) & set(cmap[i + 1]))
        half = lambda m, a, b, c, v, h: {"key": key, "modelWord": m, "start": a, "end": b, "confidence": c,
                                         "coverage": v, "support": v, "heardRequired": h}
        occs = [half(i, 1.0, 1.4, 0.9, 1.0, True), half(i + 1, 1.4, 1.8, 0.01, 0.0, False)]
        merged = [w for w in AP.to_corpus_words(occs) if w["word"] in set(cmap[i]) & set(cmap[i + 1])]
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0]["confidence"], merged[0]["coverage"], merged[0]["heardRequired"]),
                         (0.01, 0.0, False))
        # the clip ends after the first half: the display word is cut, not whole
        alone = AP.to_corpus_words([half(i, 1.0, 1.4, 0.9, 1.0, True)])
        self.assertEqual(alone[-1].get("cut"), "tail")

    def test_an_edge_word_nobody_can_hear_is_not_shown(self):
        """28:18 «فَأَصْبَحَ» after 28:17: the next verse faded to 47 dB below the voice."""
        env = np.full(600, -15.0)
        env[400:] = -62
        word = lambda a, b: dict(key="28:18", modelWord=0, start=a, end=b)
        self.assertTrue(AP.inaudible(word(5.0, 5.8), env))
        self.assertFalse(AP.inaudible(word(3.0, 3.8), env))
        self.assertFalse(AP.inaudible(word(3.8, 5.0), env))     # its first part is heard
        env[400:] = -42
        self.assertFalse(AP.inaudible(word(5.0, 5.8), env))     # the softest real edge words: 27 dB below
        self.assertFalse(AP.inaudible(word(5.0, 5.8), None))


class TableTest(unittest.TestCase):
    def test_every_ayah_has_phonemes_in_the_model_vocabulary(self):
        t = PN.table()["ayahs"]
        self.assertEqual(len(t), 6236)
        vocab = set(PN.vocab())
        for words in t.values():
            for w in words:
                self.assertTrue(w["wasl"] and set(w["wasl"]) <= vocab)


if __name__ == "__main__":
    unittest.main()
