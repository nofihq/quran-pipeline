import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v2"))
import rasm_witness as RW  # noqa: E402


def peaks(labels, frames_each=2, floor=-12.0):
    """Log-probabilities whose best path reads `labels` (0 = blank) frame by frame."""
    rows = []
    for c in labels:
        for _ in range(frames_each):
            r = np.full(31, floor)
            r[c] = 0.0
            rows.append(r)
    return np.array(rows)


class RasmWitnessTest(unittest.TestCase):
    def test_uthmani_word_becomes_the_models_bare_letters(self):
        decode = lambda ids: "".join(RW.LETTERS[i - 1] for i in ids)
        self.assertEqual(decode(RW.letters("ٱلصَّلَوٰةَ")), "الصلوه")
        self.assertEqual(decode(RW.letters("لِلْإِسْلَـٰمِ")), "للاسلم")

    def test_word_in_the_best_reading_costs_nothing(self):
        word = RW.letters("قُلُوبُهُم")
        lp = peaks([RW.TOKEN["ف"], RW.SEP] + word + [RW.SEP, RW.TOKEN["م"]])
        self.assertAlmostEqual(RW.forced_cost(lp, word), 0.0, places=6)
        self.assertAlmostEqual(RW.forced_cost(peaks([0] + word + [0]), word), 0.0, places=6)

    def test_part_of_another_word_is_not_the_word(self):
        """Codex review 22: «قَالَ» must not be read inside a heard «قالوا»."""
        heard = peaks([RW.TOKEN["م"], RW.SEP] + RW.letters("قَالُوا۟") + [RW.SEP, RW.TOKEN["ن"]])
        self.assertAlmostEqual(RW.forced_cost(heard, RW.letters("قَالُوا۟")), 0.0, places=6)
        self.assertLess(RW.forced_cost(heard, RW.letters("قَالَ")), -RW.MAX_COST)
        self.assertLess(RW.forced_cost(peaks(RW.letters("قَالُوا۟")), RW.letters("قَالَ")), -RW.MAX_COST)

    def test_absent_word_costs_a_lot(self):
        lp = peaks([RW.TOKEN["ف"], 0, RW.TOKEN["م"], 0, RW.TOKEN["ن"]])
        self.assertLess(RW.forced_cost(lp, RW.letters("قُلُوبُهُم")), -10)

    def test_doubled_letter_needs_a_blank_between(self):
        lam = RW.TOKEN["ل"]
        self.assertLess(RW.forced_cost(peaks([lam]), [lam, lam]), -5)
        self.assertAlmostEqual(RW.forced_cost(peaks([lam, 0, lam]), [lam, lam]), 0.0, places=6)

    def test_short_word_needs_the_phoneme_witness_to_agree(self):
        words = [{"key": "1:1", "modelWord": 0, "start": 0.0, "end": 0.2}]
        real = RW.logprobs
        self.addCleanup(setattr, RW, "logprobs", real)
        RW.logprobs = lambda audio: (peaks([RW.TOKEN["ف"], 0, RW.TOKEN["ي"]]), 0.04)
        audio, text = np.zeros(16000, np.float32), (lambda k, w: "فِى")
        for second, held in ((None, True), ([RW.AGREE_MARGIN - 5], True), ([RW.AGREE_MARGIN + 5], False)):
            still, receipt = RW.confirm(audio, words, text, second)
            self.assertEqual(still == words, held, second)
        self.assertEqual(receipt["judged"][0]["confirmedBy"], "rasm+qpw2v")

    def test_agreement_never_rescues_a_word_this_model_cannot_read(self):
        words = [{"key": "1:1", "modelWord": 0, "start": 0.0, "end": 0.2}]
        real = RW.logprobs
        self.addCleanup(setattr, RW, "logprobs", real)
        RW.logprobs = lambda audio: (peaks([RW.TOKEN["م"], 0, RW.TOKEN["ن"]]), 0.04)
        still, _ = RW.confirm(np.zeros(16000, np.float32), words, lambda k, w: "فِى", [99.0])
        self.assertEqual(still, words)

    def _stub(self, labels):
        real = RW.logprobs
        self.addCleanup(setattr, RW, "logprobs", real)
        RW.logprobs = lambda audio: (peaks(labels, frames_each=1), RW.FRAME)

    def test_one_heard_word_confirms_one_claim(self):
        """Codex review 22: one «الذين» cannot prove two subtitle occurrences."""
        word = RW.letters("ٱلَّذِينَ")
        self._stub([0] * 10 + [RW.SEP] + word + [RW.SEP] + [0] * 10)
        a = {"key": "2:3", "modelWord": 0, "start": 0.46, "end": 0.52}
        b = {"key": "2:3", "modelWord": 0, "start": 0.58, "end": 0.65}
        still, receipt = RW.confirm(np.zeros(16000, np.float32), [a, b], lambda k, w: "ٱلَّذِينَ",
                                    shown=[a, b])
        self.assertEqual(len(still), 1, receipt)

    def test_a_claim_cannot_borrow_a_proved_occurrence(self):
        word = RW.letters("ٱلَّذِينَ")
        self._stub([0] * 10 + [RW.SEP] + word + [RW.SEP] + [0] * 10)
        heard_at = (RW.frame_time(11), RW.frame_time(10 + len(word)))
        proved = {"key": "2:3", "modelWord": 0, "start": heard_at[0] - 0.02, "end": heard_at[1] + 0.02}
        claim = {"key": "2:3", "modelWord": 0, "start": proved["end"] + 0.01, "end": proved["end"] + 0.09}
        still, receipt = RW.confirm(np.zeros(16000, np.float32), [claim], lambda k, w: "ٱلَّذِينَ",
                                    shown=[proved, claim])
        self.assertEqual(still, [claim], receipt)

    def test_part_of_another_word_cannot_confirm_alone(self):
        """«قَالَ» inside a heard «قالوا» with qpw2v disagreeing stays unproven (Codex review 22)."""
        self._stub([0, RW.SEP] + RW.letters("قَالُوا۟") + [RW.SEP, 0])
        w = {"key": "2:54", "modelWord": 0, "start": 0.0, "end": 0.3}
        still, _ = RW.confirm(np.zeros(16000, np.float32), [w], lambda k, m: "قَالَ", [-99.0], shown=[w])
        self.assertEqual(still, [w])

    def test_fused_short_word_passes_only_with_agreement(self):
        self._stub([0] + RW.letters("يَحْسَبُ") + RW.letters("أَنَّ") + [RW.SEP, 0])
        w = {"key": "104:3", "modelWord": 1, "start": 0.15, "end": 0.3}
        for q, held in ((None, True), (RW.AGREE_MARGIN - 1, True), (RW.AGREE_MARGIN + 1, False)):
            still, _ = RW.confirm(np.zeros(16000, np.float32), [w], lambda k, m: "أَنَّ",
                                  None if q is None else [q], shown=[w])
            self.assertEqual(still == [w], held, q)

    def test_frame_grid_is_fixed(self):
        self.assertEqual(RW.frames_out((16320 + 80) // 160), 24)        # 1.02 s, as the model gives
        self.assertEqual(RW._window(0.699, 10.0, 100)[0], 17)           # frame 16 is centred at 0.675 s


if __name__ == "__main__":
    unittest.main()
