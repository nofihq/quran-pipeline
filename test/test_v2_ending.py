"""Astra's submerged-ending recovery (ending.py) and audience replies (foreign.py), 21 Dec 2026."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v2"))
import ending as EN  # noqa: E402
import foreign as F  # noqa: E402
import tails as T  # noqa: E402


class SubmergedEnding(unittest.TestCase):
    """66:6 «وَيَفْعَلُونَ مَا يُؤْمَرُونَ»: words 19-21, of which 20 and 21 are new."""

    def setUp(self):
        n = len(EN.PN.table()["ayahs"]["66:6"])
        self.words = [dict(key="66:6", modelWord=n - 3 + i, start=10. + i, end=10.8 + i, deletionMargin=5.) for i in range(3)]
        self.line = [(EN._text(w), w["start"] + .1, w["end"] - .1) for w in self.words]

    def proof(self, *streams, free=lambda a, b: "", first_new=1):
        return EN._proof(self.words, list(streams), first_new, free, 13.)

    def test_every_word_needs_two_timed_free_readings(self):
        self.assertEqual(len(self.proof(self.line, self.line)), 3)
        self.assertIsNone(self.proof(self.line))                              # one reading is not enough
        self.assertIsNone(self.proof(self.line[:2], self.line[:2]))           # the last word was not heard
        late = self.line[:1] + [(s, a + 1, b + 1) for s, a, b in self.line[1:]]
        self.assertIsNone(self.proof(late, late))                             # heard, but not in its place

    def test_an_extra_or_repeated_word_blocks(self):
        extra = self.line + [self.line[-1]]
        self.assertIsNone(self.proof(extra, extra))

    def test_a_new_word_is_never_completed_from_a_near_spelling(self):
        text = self.line[2][0]
        near = self.line[:2] + [("x" + text[1:], *self.line[2][1:])]
        self.assertIsNone(self.proof(near, near, free=lambda a, b: text))


class AudienceReply(unittest.TestCase):
    def test_starts_where_a_held_note_breaks_up(self):
        voice = np.full(400, .95)
        self.assertIsNone(F._response_start(voice, 1.))                       # one voice throughout
        voice[150:] = .3
        self.assertAlmostEqual(F._response_start(voice, 1.), 150 * T.HOP + .04, delta=.06)


if __name__ == "__main__":
    unittest.main()
