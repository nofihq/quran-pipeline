"""The trust rule: barely heard words of a certain passage come from the Quran's text."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v2"))
import engine as E  # noqa: E402
import phones as PN  # noqa: E402


def recite(keys, gap=0.04, each=0.5):
    """A path of whole ayahs, every word heard, 0.5 s each."""
    path, at = [], 0.5
    for key in keys:
        for m in range(len(PN.table()["ayahs"][key])):
            path.append({"key": key, "modelWord": m, "start": round(at, 3), "end": round(at + each, 3),
                         "pace": 2.0, "heardRequired": True})
            at += each + gap
    return path


def loud(path):
    return np.zeros(int((path[-1]["end"] + 1) * 100))


def doubt(path, *index):
    return {"unprovenWords": [{"pathIndex": i} for i in index]}


class Trust(unittest.TestCase):
    def setUp(self):
        self.path = recite(["102:5", "102:6", "102:7", "102:8"])
        self.at = {(w["key"], w["modelWord"]): i for i, w in enumerate(self.path)}

    def trusted(self, result, path=None, env=None, findings=()):
        path = path or self.path
        return E._trusted(result, path, loud(path) if env is None else env, findings)

    def test_one_faint_word_between_heard_ones(self):
        i = self.at["102:8", 2]
        self.assertEqual(set(self.trusted(doubt(self.path, i))[0]), {i})

    def test_context_can_supply_three_unclear_words_but_never_four(self):
        path = recite(["2:255"])
        self.assertEqual(set(self.trusted(doubt(path, 2, 3, 4), path)[0]), {2, 3, 4})
        self.assertEqual(self.trusted(doubt(path, 2, 3, 4, 5), path)[0], {})

    def test_first_word_of_the_next_ayah(self):
        i = self.at["102:8", 0]
        self.assertEqual(set(self.trusted(doubt(self.path, i))[0]), {i})

    def test_a_whole_ayah_is_never_assumed(self):
        path = recite(["55:62", "55:63", "55:64", "55:65"])   # 55:64 is one word
        i = next(n for n, w in enumerate(path) if w["key"] == "55:64")
        self.assertEqual(self.trusted(doubt(path, i), path)[0], {})

    def test_a_skipped_phrase_is_not_trusted(self):
        i = self.at["102:8", 1]
        self.assertEqual(set(self.trusted(doubt(self.path, i, i + 1))[0]), {i, i + 1})
        self.path[i]["absenceMargin"] = 15.0          # one dropped word: accepted
        self.assertEqual(set(self.trusted(doubt(self.path, i, i + 1))[0]), {i, i + 1})
        self.path[i + 1]["absenceMargin"] = 15.0      # the audio fits better without both
        self.assertEqual(self.trusted(doubt(self.path, i, i + 1))[0], {})

    def test_a_jump_or_a_repeat_is_not_trusted(self):
        i = self.at["102:7", 1]
        skipped = [w for n, w in enumerate(self.path) if n != i - 1]       # a word missing before it
        self.assertEqual(self.trusted(doubt(skipped, i - 1), skipped)[0], {})
        again = self.path + recite(["102:8"])                               # 102:8 said again
        self.assertEqual(self.trusted(doubt(again, len(self.path)), again)[0], {})

    def test_a_word_proven_at_a_turn_is_a_heard_neighbour(self):
        """8:72 «ءاووا ونصروا», said twice: the second word is proven by the second model, so
        the unclear one before it stands between two heard words."""
        path = recite(["102:5", "102:6", "102:7"])
        path += [dict(w, start=w["start"] + 20, end=w["end"] + 20) for w in path[-4:]]
        i = len(path) - 6                             # the last two words before the turn
        result = {**doubt(path, i, i + 1), "_second": lambda: None}
        ask = lambda: E._trusted(result, path, loud(path), [], (None, None, 0.04))[0]
        with patch.object(E.turns, "edges", return_value={i + 1: {"key": "102:7", "modelWord": 3}}):
            self.assertEqual(set(ask()), {i, i + 1})
        with patch.object(E.turns, "edges", return_value={}):
            self.assertEqual(ask(), {})
        result.update(doubt(path, i - 1, i, i + 1))   # it vouches for one word, not two
        with patch.object(E.turns, "edges", return_value={i + 1: {"key": "102:7", "modelWord": 3}}):
            self.assertEqual(set(ask()), {i + 1})

    def test_no_time_for_the_word(self):
        i = self.at["102:8", 2]
        cut = [dict(w) for w in self.path]
        cut[i]["end"] = cut[i]["start"] + 0.04
        shift = cut[i + 1]["start"] - cut[i]["end"] - 0.02
        for w in cut[i + 1:]:
            w["start"], w["end"] = w["start"] - shift, w["end"] - shift
        self.assertEqual(self.trusted(doubt(cut, i), cut)[0], {})

    def test_silence_where_the_word_should_be(self):
        i = self.at["102:8", 2]
        env = loud(self.path)
        env[int(self.path[i]["start"] * 100):int(self.path[i]["end"] * 100)] = -60
        self.assertEqual(self.trusted(doubt(self.path, i), env=env)[0], {})

    def test_an_uncertain_passage_trusts_nothing(self):
        i = self.at["102:8", 2]
        self.assertEqual(self.trusted({**doubt(self.path, i), "ambiguousWith": ["2:1"]})[0], {})
        many = range(0, len(self.path), 2)                                  # half the words unheard
        self.assertEqual(self.trusted(doubt(self.path, *many))[0], {})

    def test_letters_missed_by_the_free_reading(self):
        w = self.path[self.at["102:8", 2]]
        f = {"kind": "claimed-not-heard", "at": w["start"], "words": [[w["key"], 2, w["start"], w["end"]]]}
        self.assertEqual(self.trusted({}, findings=[f])[1], [f])
        self.assertEqual(self.trusted({}, findings=[{**f, "kind": "heard-not-claimed"}])[1], [])


class NotSilenceTest(unittest.TestCase):
    def test_a_soft_word_far_above_the_background_is_not_silence(self):
        """28:15: a quick «مِنْ» 12.8 dB below its neighbours, 44 dB above the clip's background."""
        words = [dict(key="28:15", word=i, start=i * 0.5, end=i * 0.5 + 0.4) for i in range(4)]

        def flagged(level, background):
            env = np.full(400, -14.0)
            env[50:90], env[300:] = level, background
            return [w["word"] for w in E._silent_words(words, env)]

        self.assertEqual(flagged(-27, -70), [])
        self.assertEqual(flagged(-27, -30), [1])        # the background itself: a cut word
        self.assertEqual(flagged(-27, -200), [1])       # digital silence elsewhere says nothing about it
        self.assertEqual(flagged(-30, -70), [1])        # too far below the voice for any soft word
        env = np.full(400, -14.0)
        env[50:90] = env[100:140] = -27
        env[300:] = -70
        self.assertEqual([w["word"] for w in E._silent_words(words, env)], [1, 2])      # two: a phrase is gone

    def test_a_video_that_starts_frames_after_its_sound_is_in_sync(self):
        self.assertIsNone(E._late_video(-0.066))        # two frames (33:33)
        self.assertIsNone(E._late_video(1.0 - 1.1001))  # three at 29.97 frames a second
        self.assertIsNone(E._late_video(0.4))
        self.assertIn("0.15 s", E._late_video(-0.15))


if __name__ == "__main__":
    unittest.main()
