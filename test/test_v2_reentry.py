"""Synthetic occurrence tests. No recordings, checkpoints or fitted scores."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v2"))
import engine as E
import reentry as R

AP = R.AP


def word(n, t):
    return dict(key="112:1", word=n, modelWord=n, start=t, end=t+1,
                coverage=1, support=1, heardRequired=True, pace=1,
                deletionMargin=AP.MIN_DELETION_MARGIN+1, repeatMargin=0)


def events(text, t):
    return [(t+i*.04, c, .99) for i,c in enumerate(text)]


class Reentry(unittest.TestCase):
    def test_letter_emission_ownership_uses_its_native_grid(self):
        def letters(audio, cache):
            cache["frame"] = .08
            return [("أ", .96, 1.04), ("ب", 1.04, 1.28)]
        with patch.object(E, "_letters", side_effect=letters):
            self.assertEqual(E._letter_centers(None), [("أ", 1., 1.), ("ب", 1.08, 1.24)])

    def test_replace_only_with_two_free_forms_and_letter_word(self):
        x, y = word(0, 0), word(2, 1.2)
        onset = events("ل", 1.24)
        sound = events("فِۦ", 1.04) + onset
        letters = lambda: [("في", 1.05, 1.17)]
        def try_word(second=sound, transcript=letters):
            return R._replacement(x, y, [sound, second], transcript)
        self.assertEqual(try_word(), (1.24, "في"))
        self.assertIsNone(try_word(onset))  # deletion
        self.assertIsNone(try_word(events("فَ", 1.04) + onset))
        self.assertIsNone(try_word([(t,c,.1) for t,c,p in sound]))
        self.assertIsNone(try_word(transcript=lambda: [("في", 0, .3)]))  # different copy
        self.assertIsNone(try_word(transcript=lambda: [("في", 1.2, 1.3)]))  # overlaps neighbour

    def test_correction_required_and_bound_to_the_original_edge(self):
        x, y = word(0, 0), word(2, 1.2)
        path = [x, y]
        def resolve():
            r = dict(_path=(None,None,path,None), words=path, hiddenRepeats=[])
            stream = events("فِۦ", 1.04) + events("ل", 1.24)
            with patch.object(R, "_events", return_value=stream):
                return R.resolve(r, None, .04, lambda: None, lambda: [("في",1.05,1.17)], None, 5)
        self.assertEqual(resolve(), [])
        path.extend(word(n, 3+n) for n in range(3))
        a,b,reason,edge = resolve()[0]
        self.assertEqual((a,b), (1,1.24))
        self.assertFalse(E._skips([x,y], [(a,b)], substitutions={edge}))
        self.assertTrue(E._skips([x,y], [(a,b-.01)], substitutions={edge}))
        self.assertTrue(E._skips([x,dict(y)], [(a,b)], substitutions={edge}))
        y["word"] += 1
        self.assertTrue(E._skips([x,y], [(a,b)], substitutions={edge}))

    @patch.object(AP, "absence_margin", return_value=AP.ABSENCE_MIN+1)
    def test_deletion_then_complete_replay_is_insufficient(self, margin):
        path = [word(i%4, i) for i in range(8)]
        path[1].update(support=0, heardRequired=False, pace=0, absenceMargin=AP.ABSENCE_MIN+1)
        stream = events("قل", .6)+events("له", 2.1)
        self.assertIsNone(R._omission(path, 0, 4, (stream,stream), None,None,.04, lambda *_: True))
        margin.assert_called_once()

    def test_omission_needs_an_abandoned_prefix_and_a_solid_replay(self):
        # Left, phantom, right, suffix. Then the first word, broken
        # second word, restart, and the complete phrase.
        path = [word(n, t) for t,n in enumerate([0,1,2,3,0,0,1,2,3])]
        path[1].update(support=0, heardRequired=False, pace=0, absenceMargin=AP.ABSENCE_MIN+1)
        forms = ["قل", "كتب", "له", "حد"]
        def attempt(part, direct=True):
            stream = events("قل", .6)+events("له", 2.1)+events("قل",4.1)+events(part,5)+events("قل",5.3)
            with patch.object(AP, "word_skeleton", side_effect=lambda key,n: tuple(forms[n])), \
                 patch.object(AP, "absence_margin", side_effect=[AP.ABSENCE_MIN+1]+[-AP.MIN_DELETION_MARGIN]*2):
                return R._omission(path,0,5,(stream,stream),None,None,.04,lambda *_: direct)
        self.assertEqual(attempt("كت"), (4,5.3,"كت"))
        for part in ("", "ك", "كتب", "مز"):
            self.assertIsNone(attempt(part))
        self.assertIsNone(attempt("كت", False))
        path[5]["support"] = 0
        self.assertIsNone(attempt("كت"))

    def test_reentry_needs_incompatible_sound_and_agreement(self):
        path = [word(0, 0), word(0, 2), word(1, 3)]
        def check(s, other=None, text=None):
            def read(v):
                return events(v, 1.1)+events("قل", 2)
            return R._restart(path, 0, (read(s),read(other or s)),
                              lambda: [(text or s,1.1,1.4)], 5)
        self.assertEqual(check("كتب"), (1,2,"كتب"))
        self.assertIsNone(check(""))
        self.assertIsNone(check("قل"))
        self.assertIsNone(check("هو"))
        self.assertIsNone(check("كتب", "كسر"))
        self.assertIsNone(check("كتب", text="كسر"))
        path[-1]["support"] = 0
        self.assertIsNone(check("كتب"))

    def test_hook_requires_independent_choice_and_unchanged_body(self):
        wrong = [dict(word(n,n), key="111:3") for n in range(2)]
        body = [word(n,n+2) for n in range(3)]
        old = dict(words=wrong+body, unprovenWords=[dict(pathIndex=0)], score=0)
        hook = [word(1,0),word(2,1)]
        alt = dict(status="aligned", words=hook+body, score=0)
        sound = events("هو",.1)+events("له",1.1)
        def propose(witness, candidate=alt):
            with patch.object(AP, "align_logprobs", side_effect=[candidate,witness]), \
                 patch.object(R, "_events", return_value=sound):
                return R.preview(old, None, .04, None, lambda: None, .1)
        self.assertIs(propose(alt), alt)
        self.assertIsNone(propose(dict(alt, words=wrong+body)))
        self.assertIsNone(propose(dict(alt, ambiguousWith=["tie"])))
        shifted = [dict(body[0],start=2.1)] + body[1:]
        self.assertIsNone(propose(alt, dict(alt, words=hook+shifted)))

    def test_short_repeat_needs_two_complete_attacks_in_each_stream(self):
        def w(n, t):
            return dict(word(n,t), key="104:4", end=t+.4)
        original = [w(1,0), w(2,1), dict(w(3,2), end=3)]
        split = [*original[:2], w(2,1.7), dict(original[-1], start=2.2)]
        alt = dict(status="aligned", words=split, _path=(None, None, split))
        r = dict(words=original, hiddenRepeatSpans=[(1,1.4)])
        both = events("فِ",1.1) + events("فِ",1.8)
        with patch.object(AP, "align_logprobs", return_value=alt), \
                patch.object(R, "_events", side_effect=lambda stream, _: stream):
            self.assertIs(R.double(r, both, .04, None, lambda: both, -4), alt)
            for missing in (both[:2], both[1:], both[:-1], both[:2]+events("فَ",1.8)):
                self.assertIsNone(R.double(r, both, .04, None, lambda: missing, -4))
                self.assertIsNone(R.double(r, missing, .04, None, lambda: both, -4))
            split[-1]["end"] += .2
            self.assertIsNone(R.double(r, both, .04, None, lambda: both, -4))

    def test_slip_removes_only_the_damaged_copy(self):
        copies = [word(0,t) for t in (0,2,4)]
        slips = [dict(key="112:1", modelWord=0, copy="0.1", copySpan=(2.1,2.9), start=t)
                 for t in (2.12,2.32)]
        self.assertEqual(E._slipped_words(copies, slips), [copies[1]])
        self.assertIsNone(E._slipped_words(copies[:1], slips))
        self.assertEqual(E._slipped_words(copies, slips[:1]), [])

    def test_double_requires_both_copies_in_the_witness(self):
        w = word(0,0)
        w["end"] = 2
        r = dict(words=[w], region=["112:1"], hiddenRepeatSpans=[(0,2)])
        proposal = dict(region=r["region"], words=[word(0,0),word(0,1)])
        both = events("قل", .1)+events("قل", 1.1)
        with patch.object(AP, "align_logprobs", return_value=proposal), \
             patch.object(R, "_events", side_effect=lambda stream, _: stream):
            self.assertIsNone(R.double(r, both, .04, None, lambda: both[:2], -4))
            self.assertIs(R.double(r, both, .04, None, lambda: both, -4), proposal)

    def test_a_copy_the_main_model_half_hears_needs_the_second_models_two(self):
        """«وَعَنْ وَعَنْ أَيْمَـٰنِهِمْ» (7:17): the main model hears the second ع as ء."""
        def copy(t, end, support=1, coverage=1):
            return dict(word(7, t), key="7:17", end=end, support=support, coverage=coverage)
        r = dict(words=[copy(0, 2)], region=["7:17"], hiddenRepeatSpans=[(0, 2)])
        proposal = dict(status="aligned", region=r["region"], words=[copy(0, 1), copy(1, 2, support=.667, coverage=.667)])
        main, witness = events("وعن", .1) + events("وءن", 1.1), events("وعن", .1) + events("وعن", 1.1)
        for there, ok in (([copy(.08, .96), copy(1.04, 1.9)], True), ([copy(0, 1), copy(1, 2, coverage=.667)], False),
                          ([copy(0, 1), copy(1.3, 2)], False), ([copy(0, 2)], False)):
            ref = dict(status="aligned", words=there)
            with patch.object(AP, "align_logprobs", side_effect=lambda lp, *_: proposal if lp is main else ref), \
                 patch.object(R, "_events", side_effect=lambda stream, _: stream):
                self.assertIs(R.double(r, main, .04, None, lambda: witness, -4), proposal if ok else None, there)


if __name__ == "__main__":
    unittest.main()
