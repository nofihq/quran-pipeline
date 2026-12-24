"""The second reading of repeats (agree), on synthetic paths and frames."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v2"))
import align_phone as AP
import engine as E
import phones as PN
import agree as G
import repeat_reading as R


def line(indices):
    return [dict(key="2:255", modelWord=n, start=float(i), end=i + 0.96, confidence=1.,
                 support=1., coverage=1., heardRequired=True, pace=2., deletionMargin=40.)
            for i, n in enumerate(indices)]


def path(words):
    return dict(status="aligned", words=words, _path=(None, None, words, .04))


def frames(words):
    lp = np.full((25 * len(words), len(PN.vocab())), -12.)
    lp[:, 0] = 0.
    for i, w in enumerate(words):
        form = PN.table()["formulas" if w["key"].startswith("formula:") else "ayahs"][w["key"]][w["modelWord"]]
        for t, c in enumerate(PN._collapse(form["wasl"])):
            k = 25 * i + 2 * t + 1
            lp[k, 0], lp[k, PN.vocab()[c]] = -12., 0.
    return lp


def read(main, words, *, odd=(), q=None, m=None, free=lambda a, b: "", retry=None, **kwargs):
    ears = SimpleNamespace(letter=lambda w: False, restarts=lambda w: 1, free=free, letters=[],
                           main=m, voiced=lambda *a: True, follows=E._follows, unexplained=lambda a, b: b - a)
    vars(ears).update(kwargs)
    results = [path(words)] + ([path(retry)] if retry else [])
    with patch.object(AP, "align_logprobs", side_effect=results):
        return G.second_reading(dict(path(main), unexplainedSpeech=odd), q, .04, None, ears, 3)


class Repeat(unittest.TestCase):
    def test_rate_change_does_not_round_into_the_previous_word(self):
        ws = [dict(start=0., end=.432, emitEnd=.432), dict(start=.432, end=.72, emitEnd=.72)]
        with patch.object(E.A, "speech_mask", return_value=np.zeros(100, dtype=bool)):
            E.A.refine_onsets(ws, np.zeros(100))
        self.assertEqual(ws[1]["start"], ws[0]["end"])

    def test_window_retry_changes_only_a_single_adjacent_count(self):
        words = line([7, 8, 8, 8, 9])
        for w in words:
            w["start"] += 27
            w["end"] += 27
        base = [words[0], dict(words[1], end=29.96), *words[3:]]
        span = R._suspect(path(base))
        self.assertEqual(span, (1, 3))
        self.assertEqual(R._agree(base, words, words, span, .3), range(1, 4))
        for other in (base, words[:-1] + [dict(words[-1], modelWord=10)],
                      words[:2] + [dict(words[2], start=29.5)] + words[3:]):
            self.assertIsNone(R._agree(base, words, other, span, .3))
        self.assertIsNone(R._suspect(dict(path(base), unexplainedSpeech=["1.00-2.00 s"])))

    def test_edge_word_needs_timed_whole_letters_and_free_phones(self):
        words = [dict(w, key="47:15", start=w["start"]+18, end=w["end"]+18) for w in line(range(35, 44))]
        audio = np.zeros(27*16000, np.float32)
        ears = SimpleNamespace(letter=lambda w: False, restarts=lambda w: 1, free=lambda a, b: "",
                               letters=[], main=None, voiced=lambda *a: True, follows=E._follows)
        receipt = dict(wholeWord=True, heard=[9.05, 9.9])

        def verify(sound="ءَمعَاءَهُم", **changes):
            record = dict(judged=[dict(receipt, **changes)])
            with patch.object(E.RW, "confirm", return_value=([], record)), patch.object(E.RW, "device", return_value="cpu"), \
                    patch.object(R, "_view", return_value=(None, .044)), patch.object(E.foreign, "_heard", return_value=sound):
                return E._corroborated_edges(audio, path(words[:-1]), path(words), None, .04, ears)

        self.assertTrue(verify()["witness"]["edgeLetters"]["words"])
        self.assertIsNone(verify(sound=""))
        self.assertIsNone(verify(wholeWord=False))
        self.assertIsNone(verify(heard=[8., 8.9]))  # belongs to the neighbouring word
        with patch.dict(words[-1], cut="tail"):
            self.assertIsNone(verify())

    def test_restart_after_stray_needs_both_attacks_and_no_other_alert(self):
        words = [dict(w, key="6:99") for w in line([18, 18, 19])]
        tokens = [("ومن", .2), ("ومن", 1.2)]

        def verify(copies=tokens, last="وَمِن", spans=((0., .96),)):
            with patch.object(E.PH, "logprobs", return_value=(None, .04)), \
                    patch.object(E.foreign, "_heard", side_effect=["وَمِن", "وَمِں", "وَمِن", last]):
                return E._verified_return(np.zeros(48000), None, .04, -1., 0., words, spans, copies)

        self.assertTrue(verify())
        self.assertFalse(verify(copies=tokens[1:]))
        self.assertFalse(verify(last=""))
        self.assertFalse(verify(spans=[(0., .96), (2., 2.96)]))

    def test_interrupted_next_ayah_requires_both_readings_and_both_endings(self):
        ids = [("5:88", n) for n in range(6, 12)]
        words = [dict(key=k, word=w, modelWord=w, start=float(i), end=i+.5, coverage=1., support=1.)
                 for i, (k, w) in enumerate(ids + [("5:89", 0), ("5:89", 1)] + ids)]
        words[7]["coverage"] = .5

        def confirmed(main="لَايُءَاخ", witness="لَايُءَاخ"):
            with patch.object(E.foreign, "_heard", side_effect=[main, witness]):
                return E._interrupted_next_ayah(words, 6, 7, (None, .04), lambda: (None, .04))

        self.assertTrue(confirmed())
        self.assertFalse(confirmed(witness="لا"))
        self.assertFalse(confirmed("لَايُءَاخِذُكُم", "لَايُءَاخِذُكُم"))
        for index, field, value in [(0, "support", .5), (8, "coverage", .5), (8, "start", 7.6),
                                    (7, "coverage", 1.)]:
            with patch.dict(words[index], {field: value}):
                self.assertFalse(confirmed())

    def test_internal_skip_needs_independent_speech_and_a_stable_retry(self):
        words = [dict(w, key="48:29", word=w["modelWord"], absenceMargin=-20.)
                 for w in line([13, 14, 15, 16, 17, 18, 19, 20, 19, 20])]
        before = words[:4] + words[5:]
        issues = ["canonical words skipped with no sign the reciter left them out"]

        def check(sound):
            with patch.object(E.foreign, "_heard", return_value=sound):
                return E._confirmed_skip(before, issues, lambda: (None, .04))

        self.assertEqual(check("وَرِضڇوَانَا"), 4)
        self.assertIsNone(check("رَسُۥَا"))
        self.assertIsNone(check(""))
        issues.append("a repeat may be hidden")
        self.assertIsNone(check("وَرِضڇوَانَا"))

        def valid(after):
            return E._restored_skip(dict(alignment=dict(words=before)), dict(alignment=dict(words=after)), 4)

        self.assertTrue(valid(words))
        self.assertFalse(valid(words[:-2]))
        self.assertFalse(valid(words[:-2] + words[-4:-2]))
        with patch.dict(words[4], absenceMargin=0):
            self.assertFalse(valid(words))

    def test_cut_opening_preserves_every_later_copy(self):
        words = [dict(w, word=w["modelWord"]) for w in line([0, 1, 2, 3, 2, 3])]
        words[0]["cut"] = "head"
        original = dict(alignment=dict(words=[dict(words[1], start=.1, coverage=.25), *words[2:]]),
                        quality=dict(issues=["unexplained speech: ['0.00-2.56 s']"]))
        self.assertTrue(E._unclear_opening(original))
        original["quality"]["issues"].append("a repeat may be hidden")
        self.assertFalse(E._unclear_opening(original))

        def recovered(xs):
            return E._restored_opening(original, dict(alignment=dict(words=xs)))
        self.assertTrue(recovered(words))
        self.assertFalse(recovered([dict(words[0], cut=None), *words[1:]]))
        self.assertFalse(recovered([dict(words[0], coverage=0.), *words[1:]]))
        self.assertFalse(recovered(words[:-2]))
        self.assertFalse(recovered(words[:4] + words[2:4]))  # same text at the wrong time
        self.assertFalse(recovered(words[:-1] + [dict(words[-1], word=4)]))

    def test_matching_suffix_must_have_its_own_emission(self):
        ws = [dict(w, key="4:143") for w in line([0, 1, 2])]
        q = frames(ws)
        hit = [("بين", 1.2, 1.4)]
        self.assertEqual(E._suffix_emission(ws[1], hit, {}, q, .04), 0)
        self.assertIsNone(E._suffix_emission(ws[1], hit, {0: "used"}, q, .04))
        self.assertIsNone(E._suffix_emission(ws[1], [("بين", .8, 1.1)], {}, q, .04))
        self.assertIsNone(E._suffix_emission(ws[1], hit, {}, np.zeros_like(q), .04))

    def test_sustained_consonant_at_shared_ayah_opening(self):
        ws = [dict(w, key="102:8" if i == 4 else "102:7")
              for i, w in enumerate(line([0, 1, 2, 3, 0, 0, 1, 2]))]
        q = frames(ws)
        ears = SimpleNamespace(letters=[("ثم", 4.3, 4.7)], voiced=lambda *a: True, follows=E._follows,
                               free=lambda a, b: "ثممم" if a == 4 else "مم")
        heard = [True] * len(ws)
        heard[5] = False
        self.assertIs(G._shared_restart(ws, heard, ears, q, .04), False)  # second attack
        q[125:150] = -12
        q[125:150, 0] = 0
        q[128, PN.vocab()["م"]] = 1
        self.assertEqual(G._shared_restart(ws, heard, ears, q, .04), 4)
        heard[5] = True
        self.assertIsNone(G._shared_restart(ws, heard, ears, q, .04))

    def test_a_long_vowel_cannot_supply_a_copy(self):
        words = line([7, 8, 8, 8, 9])
        run = range(1, 4)
        events = [(i + j * .04, c) for i in run for j, c in enumerate(AP.word_form("2:255", 8))]
        ears = SimpleNamespace(letters=[("تأخذه", i, i+.3) for i in run],
                               voiced=lambda *a: True, free=lambda a, b: "")
        def accept(other):
            return R._attacks(words, words, run, ears, [events, other])
        self.assertTrue(accept(events))
        self.assertFalse(accept([(t, "ا" if 2 <= t < 3 else c) for t, c in events]))
        ears.letters.pop()
        self.assertFalse(accept(events))

    def test_repeat_recovery_without_a_window_crossing(self):
        # The same logic applies away from a window edge when the witness
        # reports unexplained audio inside an existing repeated word.
        words = line([*range(9), 8, 8, 9, 10])
        main = words[:8] + [dict(words[8], end=9.96)] + words[10:]
        base = dict(path(main), unexplainedSpeech=["9.00-9.90 s"])
        q = frames(words)
        ears = G.Ears(lambda w: False, lambda w: 1, lambda a, b: "", lambda *args: True,
                      E._follows, lambda a, b: 0., [("تأخذه", i, i+.4) for i in range(8, 11)])
        with patch.object(R, "_view", return_value=(q, .04)), \
                patch.object(AP, "align_logprobs", side_effect=[path(words), path(words)]):
            r, _, _ = R.retry(np.zeros(13*16000), path(main), base, None, ears, "test", 3, .3, None, 22, (q, .04))
        self.assertEqual(len(r["words"]), len(words))
        self.assertEqual(r["witness"]["repeatReading"]["starts"], [8.04, 9.04, 10.04])

    def test_distinct_positions_and_local_limit(self):
        words = line(list(range(8)) + [4, 5, 6] * 5 + [7])
        main = [dict(w, coverage=0.) if i >= 8 and w["modelWord"] in (5, 6) else w for i, w in enumerate(words)]
        self.assertIsNotNone(read(main, words, q=frames(words)))
        self.assertIsNone(read(line([4, 5] * 3), line([4, 5] * 3)))
        long = line(list(range(12)) * 2)
        self.assertIsNone(read([dict(w, coverage=0.) if 13 <= i < 17 else w for i, w in enumerate(long)], long))

    def test_realign_keeps_both_streams_without_new_words(self):
        full = line(range(12))
        q = frames(full)
        other = full[:5] + full[6:]
        self.assertIsNotNone(read(full, other, q=q, m=q.copy(), retry=full))
        extra = full + [dict(full[-1], start=12., end=13.)]
        self.assertIsNone(read(full, other, q=q, m=q.copy(), retry=extra))

    def test_two_word_repeat_needs_local_sound_and_a_winning_text(self):
        words = line([*range(7), *range(5, 12)])
        main = words[:5] + words[7:]
        q = frames(words)
        options = dict(m=q.copy(), q=q, odd=["5.0-7.0 s"], free=lambda a, b: "ل" if 5 <= a < 7 else "")
        self.assertIsNotNone(read(main, words, **options))
        for attack in (dict(odd=[]), dict(free=lambda a, b: ""), dict(free=lambda a, b: "زب"),
                       dict(q=np.zeros_like(q)), dict(voiced=lambda *a: False)):
            self.assertIsNone(read(main, words, **(options | attack)))

    def test_a_phrase_the_models_time_differently_is_not_two_copies(self):
        """Review 16 Dec, case 1: each model hears «al-hayyu al-qayyum» once."""
        twice = line([*range(5), 5, 6, 5, 6, *range(7, 12)])
        once, late = twice[:7] + twice[9:], twice[:4] + twice[7:]
        q = frames(twice)
        self.assertIsNone(read(once, late, q=q, m=q.copy(), retry=twice, letter=lambda w: w["start"] in (7, 8)))

    def test_other_words_both_witnesses_hear_are_not_a_repeat(self):
        """Case 2: the main and letter models both hear «bismi rabbika» where a repeat is claimed."""
        words = line([*range(7), *range(5, 12)])
        main = words[:5] + words[7:]
        q = frames(words)
        options = dict(m=q.copy(), q=q, odd=["5.0-7.0 s"])
        self.assertIsNotNone(read(main, words, **options, free=lambda a, b: "ل" if 5 <= a < 7 else ""))
        other = lambda a, b: "بسملربك" if a == 5 and b > 6 else "بسمل" if a == 5 else "ربكل" if a == 6 else ""
        self.assertIsNone(read(main, words, **options, free=other, letters=[("بسمل", 5.1, 5.8), ("ربك", 6.1, 6.8)]))

    def test_a_one_word_verse_is_never_split(self):
        """Case 3: «alif lam mim» drawn out is still one verse."""
        words = line([0])
        words[0].update(key="2:1", end=3.)
        q = np.full((75, len(PN.vocab())), -12.)
        q[:, 0] = 0.
        q[42, 0], q[42, PN.vocab()["ل"]] = -12., 0.
        ears = SimpleNamespace(voiced=lambda *a: True, restarts=lambda w: 2, free=lambda a, b: "ل",
                               letters=[("الم", 0., .3), ("الم", 1.6, 1.9)])
        self.assertIsNone(G._split(words, ears, q, .04))

    def test_an_absence_alarm_the_second_model_answers_does_not_count(self):
        """2:45: the main model fits better without «illa 'ala»; the second hears «illa» clearly."""
        words = line(range(12))
        main = [dict(w, coverage=0., absenceMargin=20.) if i in (5, 6) else w for i, w in enumerate(words)]
        q = frames(words)
        faint = [dict(w, deletionMargin=1.) if i in (5, 6) else w for i, w in enumerate(words)]
        one = [dict(w, deletionMargin=1.) if i == 6 else w for i, w in enumerate(words)]
        self.assertIsNotNone(read(main, one, q=q, m=q.copy()))
        self.assertIsNone(read(main, faint, q=q, m=q.copy()))

    def test_opening_needs_anchors_and_all_five_local_spellings(self):
        words = line(range(13))
        for w in words[:5]:
            w["key"] = "formula:istiadhah"
        main = words[5:]
        q = frames(words)
        options = dict(q=q, odd=["0-5 s"], letter=lambda w: w["start"] in (2, 3))
        self.assertIsNotNone(read(main, words, **options))
        self.assertIsNone(read(main, words, **(options | dict(letter=lambda w: w["start"] == 3))))
        q[:25] = 0
        self.assertIsNone(read(main, words, **options))

    def test_split_requires_a_fresh_attack(self):
        words = line([*range(6), *range(5, 11)])
        words[5].update(end=6.95)
        del words[6]
        q = frames(line([*range(6), *range(5, 11)]))
        options = dict(restarts=lambda w: 2 if w["modelWord"] == 5 else 1,
                       letters=[("الحي", 5.0, 5.3), ("الحي", 6.0, 6.3)], q=q,
                       free=lambda a, b: "ح" if a <= 6 < b else "")
        out = read(words, words, **options)
        self.assertIsNotNone(out)
        self.assertEqual([w["start"] for w in out["words"] if w["modelWord"] == 5], [5., 6.])
        self.assertIsNone(read(words, words, **(options | dict(free=lambda a, b: "ا"))))


if __name__ == "__main__":
    unittest.main()
