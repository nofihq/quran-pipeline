"""Occurrence-local tests with synthetic token identities and free emissions."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v2"))
import numpy as np
import turns as T
import reentry as R


def word(n, t):
    return dict(
        key="line",
        word=n,
        modelWord=n,
        start=t,
        end=t + 1,
        pace=1,
        heardRequired=True,
        support=1,
        coverage=1,
        deletionMargin=T.AP.MIN_DELETION_MARGIN + 1,
    )


NEXT = lambda x, y: y["key"] == x["key"] and y["word"] == x["word"] + 1


def result(ws):
    return dict(status="aligned", words=ws, _path=(None, None, ws, None), unprovenWords=[], absentWords=[])


class Turns(unittest.TestCase):
    def test_collapsed_repeat_needs_three_independent_pairs(self):
        words = [dict(word(n, t), key="91:10") for t, n in enumerate((1, 2, 2, 3))]
        single = result([words[0], dict(words[1], end=3, repeatMargin=2), words[3]])
        sounds = [(t + k * .04, c, .99) for t in (1.1, 2.1)
                  for k, c in enumerate(T.AP.word_form("91:10", 2))]
        tokens = [("من", t, t) for t in (1.1, 2.1)]

        def recover(main=sounds, second=sounds, letters=tokens, other=words):
            with patch.object(T, "_events", side_effect=lambda x, f: x), \
                    patch.object(T.AP, "align_logprobs", side_effect=[result(other), result(words)]):
                return T.collapsed(single, main, .04, None, lambda: second, lambda: letters, -4)

        self.assertIsNotNone(recover())
        self.assertIsNone(recover(main=sounds[:3]))
        self.assertIsNone(recover(second=sounds[3:]))
        self.assertIsNone(recover(letters=tokens[:1]))
        self.assertIsNone(recover(other=single["words"]))

    def test_readings_may_differ_only_at_the_clip_ends(self):
        """8:72: the second model adds two faint words at the start and lacks the last one."""
        path = [word(n, t) for t, n in enumerate([2, 3, 4, 5, 4, 5, 6], 2)]
        other = [word(0, 0), word(1, 1), *path[:-1]]
        self.assertEqual(T._same_reading(path, other, 0.3, 3, NEXT), [*path[:-1], None])
        self.assertIs(T._same_reading(path, path, 0.3, 3, NEXT), path)
        self.assertIsNone(T._same_reading(path, other, 0.3, 1, NEXT))                          # too many
        self.assertIsNone(T._same_reading(path, [*path[:3], *path[4:]], 0.3, 3, NEXT))         # inside
        self.assertIsNone(T._same_reading(path, path[:4] + [word(9, 6)] + path[4:], 0.3, 3, NEXT))
        tail = [*path, *(word(n, n) for n in range(9, 13))]
        self.assertIsNone(T._same_reading(path, tail, 0.3, 3, NEXT))                           # too long an end
        again = [*path, word(5, 9), word(6, 10)]
        self.assertIsNone(T._same_reading(again, path, 0.3, 3, NEXT))                    # a repeat is no clip end
        late = [dict(w, start=w["start"] + 1) for w in other]
        self.assertIsNone(T._same_reading(path, late, 0.3, 3, NEXT))                           # another moment

    def test_a_word_beside_a_turn_or_at_the_start_is_added_only_when_both_others_hear_it(self):
        """8:72 and 3:173: a long faint word before a restart. 59:22: the clip's first word."""
        lp, q, env = np.zeros((200, 2)), np.ones((200, 2)), np.zeros(2000)
        hid = lambda ws, *hidden: dict(result(ws), cutWordsNotShown=[dict(start=w["start"]) for w in hidden])
        turn = [word(n, t) for n, t in ((1, 0), (2, 1), (1, 4), (2, 5), (3, 6))]
        whole, said = [*turn[:2], word(3, 2), *turn[2:]], [(3, 2.1, 2.9)]
        start = [word(n, t) for n, t in ((1, 1), (2, 2), (3, 3))]
        opened, first = [word(0, 0), *start], [(0, 0.1, 0.9)]

        def run(main, second, after, letters=said, hidden=(), env=env, **found):
            with patch.object(T.AP, "align_logprobs", side_effect=[hid(second), dict(hid(after), **found)]), \
                    patch.object(T, "exact", lambda w, letters: letters[0][0] == w["word"]):
                return T.left_out(hid(main, *hidden), lp, 0.1, env, lambda: q, lambda: letters, NEXT, 20, 0.3)

        alt, mixed = run(turn, whole, whole)
        self.assertEqual(alt["witness"]["leftOut"], [dict(key="line", modelWord=3, start=2)])
        self.assertEqual((mixed[:, 0].sum(), mixed[20:30].all(), lp.sum()), (10, True, 0))   # only there
        self.assertIsNotNone(run(start, opened, opened, first))
        self.assertIsNotNone(run(opened, opened, opened, first, hidden=opened[:1]))     # found, then hidden as a fragment
        self.assertIsNone(run(turn, whole, whole, []))                                  # the letter model does not
        self.assertIsNone(run(turn, whole, whole, [(3, 4.0, 4.1)]))                     # the restart's own sound
        self.assertIsNone(run(turn, whole, whole, [*said, (9, 3.1, 3.5)]))              # a takbir: more was said
        weak = [dict(w, deletionMargin=1) if w["word"] == 3 else w for w in whole]
        self.assertIsNone(run(turn, weak, whole))                                       # the second barely does
        self.assertIsNone(run(turn, whole[:3] + whole[5:], whole))                      # it does not hear the restart
        shifted = [whole[0], word(7, 1), *whole[2:]]
        self.assertIsNone(run(turn, shifted, whole))                                    # nor the word before it
        self.assertIsNone(run(start, [word(0, 0), word(0, 0.5), *start], [word(0, 0.5), *start], [(0, 0.6, 0.9)]))    # more than one
        other = [*turn[:2], dict(word(3, 2), key="next"), *turn[2:]]
        with patch(__name__ + ".NEXT", lambda x, y: y["word"] == x["word"] + 1):
            self.assertIsNone(run(turn, other, other))                                  # the next verse
        self.assertIsNone(run(turn, whole, turn))                                       # it does not hold in the reading
        self.assertIsNone(run(turn, whole, [*whole[:-1], word(3, 7)]))                  # another word moved
        self.assertIsNone(run(turn, [*turn[:2], word(5, 2), *turn[2:]], whole, [(5, 2.1, 2.9)]))      # not the next word
        self.assertIsNone(run(turn, whole, whole, hiddenRepeats=["line:1"]))            # a new doubt
        self.assertIsNone(run(start, opened, opened, first, env=np.r_[np.full(100, -90), np.zeros(1900)]))    # silence
        cut = np.r_[np.full(30, -90), np.zeros(1970)]
        self.assertIsNone(run(start, opened, opened, first, env=cut))                   # its first letter is in silence (72:7)
        self.assertIsNotNone(run(start, opened, opened, first, env=np.r_[np.full(10, -90), np.zeros(1990)]))      # 59:22
        verse = [word(n, n) for n in range(4)]
        for path in ([], verse, [*verse, *(dict(word(n, n + 4), key="next") for n in range(2))]):       # nowhere to look
            self.assertIsNone(T.left_out(hid(path), lp, 0.1, env, self.fail, self.fail, NEXT, 20, 0.3))

    def test_no_anchor_borrowed_from_other_copy(self):
        ws = [word(n, t) for t, n in enumerate([0, 1, 2, 0, 1, 2])]

        def eligible(*solid):
            return T.boundary_indices(ws, solid, lambda x, y: y["word"] == x["word"] + 1, 1)

        self.assertEqual(eligible(1, 4), {0, 2, 3, 5})
        self.assertEqual(eligible(1), {0})
        self.assertEqual(eligible(0, 1, 3, 4, 5), {2})
        ws[3]["modelWord"] = ws[3]["word"] = 5
        self.assertFalse(eligible(1, 4))

    @patch.object(T.AP, "word_skeleton", return_value="بت")
    def test_independent_sound_and_deletion_advantage(self, _):
        w = word(0, 0)
        sounds = [(0.2, "ب", 1), (0.5, "ت", 1)]
        self.assertTrue(T.edge_proof(w, w, sounds[:1], sounds))
        self.assertFalse(T.edge_proof(w, w, [], sounds))
        self.assertFalse(T.edge_proof(w, w, sounds, sounds[:1]))
        self.assertFalse(T.edge_proof(w, dict(w, deletionMargin=0), sounds, sounds))
        self.assertIsNone(T.match(w, [w, w.copy()], 1))
        self.assertIsNone(T.match(w, [word(0, 1)], 1))

    @patch.object(T.PN, "table", return_value={"ayahs": {"line": [{"text": "بت"}]}})
    @patch.object(T.AP, "word_skeleton", return_value="بت")
    def test_extra_copy_requires_two_separate_onsets(self, *_):
        a = result([word(0, 0), word(1, 2)])
        b = result([word(0, 0), word(0, 1), word(1, 2)])
        phones = [(0.2, "ب", 1), (1.2, "ب", 1)]
        letters = [("بت", 0.3, 0.5), ("بت", 1.3, 1.6)]
        self.assertTrue(T.extra_copies(a, b, phones, letters))
        self.assertFalse(T.extra_copies(a, b, phones[:1], letters))
        self.assertFalse(T.extra_copies(a, b, phones, letters[1:]))
        self.assertFalse(T.extra_copies(b, a, phones, letters))
        b["hiddenRepeats"] = ["dispute"]
        self.assertFalse(T.extra_copies(a, b, phones, letters))

    @patch.object(R.AP, "word_skeleton", side_effect=lambda k, n: ["س", "نم", "ص"][n])
    @patch.object(R, "_forms", return_value={"كتب": {"كَتَبَ"}})
    def test_contrast_needs_corrective_replay_and_whole_other_stem(self, *_):
        ws = [word(n, t) for t, n in enumerate([0, 1, 2, 0, 1, 2])]
        ws[1]["coverage"] = 0

        def resolve(phones, letters, words=ws):
            stream = [(1.1 + 0.1 * i, c, 1) for i, c in enumerate(phones)] + [(4.1, "ن", 1), (4.3, "م", 1)]
            with patch.object(R, "_events", return_value=stream):
                return R.contrast(result(words), None, 0.04, lambda: letters, 5)

        letters = [("كتب", 1.1, 1.6)]
        self.assertEqual(resolve("كَتَب", letters)[0][:2], (1, 2))
        self.assertFalse(resolve("كَتَب", letters, ws[:3]))
        self.assertFalse(resolve("كَتَب", []))
        self.assertFalse(resolve("", letters))
        self.assertFalse(resolve("كُتِب", letters))
        self.assertTrue(R._one_edit("كتب", "كتبت"))
        self.assertTrue(R._one_edit("كتب", "كتف"))
