"""Invariants of the v2 presentation layer on synthetic word timings (no audio model)."""
import re
import sys
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/v2"))
import present as P  # noqa: E402

READY = P.OWNERS.exists() and P.BRIDGES.exists()


def words(spec, t0=0.5, dur=0.5, gap=0.15):
    """spec: [(verseKey, word index)] -> timed words in order."""
    out, t = [], t0
    for key, w in spec:
        arabic = P.verses()[key]["words"][w]["arabic"]
        out.append({"key": key, "word": w, "arabic": arabic, "start": round(t, 3), "end": round(t + dur, 3)})
        t += dur + gap
    return out


def envelope(ws, duration):
    """Speech energy exactly where the words are, silence elsewhere (10 ms frames)."""
    env = np.full(int(duration * 100) + 1, -80.0)
    for w in ws:
        env[int(w["start"] * 100):int(w["end"] * 100)] = -20.0
    return env


@unittest.skipUnless(READY, "needs the local corpus and translation-owners table")
class PresentTest(unittest.TestCase):
    def build(self, spec, mode=None):
        ws = words(spec)
        duration = ws[-1]["end"] + 1.5
        if mode:
            P.style()["layout"]["repeat_mode"] = mode
        try:
            cards, issues = P.build_cards(ws, envelope(ws, duration), None, duration)
        finally:
            P.style()["layout"].pop("repeat_mode", None)
        P.time_cards(cards, duration)
        return cards, issues, duration

    def test_fade_uses_only_the_lead_left_by_the_previous_tail(self):
        cards, _, _ = self.build([("112:1", i) for i in range(4)])
        c = cards[0]
        c.speech_start, c.end = 2.0, 4.0
        for lead, ms in ((.25, 250), (.06, 200), (0, 200)):   # never a pop: `cross_fade_ms` at least
            c.start = c.speech_start - lead
            events = [l for l in P.to_ass([c]).splitlines() if l.startswith("Dialogue:")]
            self.assertEqual(len(events), 2)
            for line in events:
                self.assertIn(r"\fade(255,0,255,0," + str(ms) + ",", line)

    def test_every_hand_over_cross_fades_after_the_tail(self):
        cards, _, duration = self.build([("112:1", i) for i in range(4)] + [("112:2", 0), ("112:2", 1)]
                                        + [("112:3", i) for i in range(4)])
        self.assertGreater(len(cards), 2)
        for joined in (True, False):         # continuous recitation, and the pauses as built
            if joined:
                for a, b in zip(cards, cards[1:]):
                    a.end = a.speech_end = b.start = b.speech_start
            rows = [l.split(",", 9) for l in P.to_ass(cards).splitlines() if ",Arabic," in l and l.startswith("Dialogue")]
            secs = lambda t: sum(float(x) * m for x, m in zip(t.split(":"), (3600, 60, 1)))
            for (a, b), (x, y) in zip(zip(cards, cards[1:]), zip(rows, rows[1:])):
                if b.start - a.end >= .02:
                    continue
                fade = lambda r: list(map(int, r[9].split("\\fade(")[1].split(")")[0].split(",")))
                out, into = fade(x), fade(y)
                self.assertAlmostEqual(secs(x[1]) + out[5] / 1000, a.end, delta=.011)     # whole through its tail
                self.assertGreaterEqual(a.end + 1e-6, a.speech_end)
                self.assertEqual(out[6] - out[5], into[4])                                  # one shared cross-fade
                self.assertGreaterEqual(into[4], 200)
                self.assertNotEqual(x[0], y[0])                                             # separate layers
            cards, _, duration = self.build([("112:1", i) for i in range(4)] + [("112:2", 0), ("112:2", 1)])

    def test_glued_words_get_their_space_back(self):
        self.assertIn("we have become lost into the earth", P.tidy(P.verses()["32:10"]["english"]))
        letters = lambda t: re.sub(r"\s", "", t).replace("bequether", "bequeather")  # noqa: E731
        changed = 0
        for key, verse in P.verses().items():
            for text in (verse["english"], verse["partialEnglish"]):
                tidy = P.tidy(text)
                self.assertEqual(letters(tidy), letters(text), key)
                self.assertEqual(P.tidy(tidy), tidy, key)
                changed += tidy != text
        self.assertLess(changed, 220)
        self.assertIn("darkness(es)", P.tidy(P.verses()["2:257"]["english"]))
        self.assertIn("(and)", P.tidy(P.verses()["2:152"]["english"]))

    def test_english_pieces_rejoin_to_the_translation(self):
        key = "9:77"
        n = len(P.verses()[key]["words"])
        for cuts in ([4], [3, 7], [2, 6, 11]):
            bounds = [0, *cuts, n]
            joined = " ".join(P.english_for(key, a, b - 1) for a, b in zip(bounds, bounds[1:]))
            letters = lambda t: re.sub(r"[^A-Za-z0-9]", "", t)
            self.assertEqual(letters(joined), letters(P.verses()[key]["english"]))

    def test_repeat_is_its_own_occurrence_and_timing_is_valid(self):
        spec = [("9:77", w) for w in range(0, 7)] + [("9:77", w) for w in range(4, 15)]
        cards, issues, duration = self.build(spec)
        self.assertEqual(issues, [])
        repeats = [c for c in cards if c.repeat]
        self.assertTrue(repeats and repeats[0].first == 4)
        self.assertEqual(P.check(cards, duration, issues), [])
        for a, b in zip(cards, cards[1:]):
            self.assertLessEqual(a.end, b.start + 1e-6)
        for c in cards:
            self.assertGreaterEqual(c.end + 1e-6, c.speech_end, "card must stay through its acoustic tail")
            if c.fade_out:  # the fade starts after the tail, never during it
                self.assertGreaterEqual(c.end - P.style()["transition"]["fade_out_ms"] / 1000 + 1e-6, c.speech_end)
        self.assertEqual(sum(c.marker for c in cards), 1)  # one completed ayah occurrence ends the clip

    def test_partial_tail_has_no_marker(self):
        cards, _, _ = self.build([("9:77", w) for w in range(0, 5)])
        self.assertTrue(cards[-1].partial_tail)
        self.assertFalse(any(c.marker for c in cards))
        self.assertTrue(cards[-1].english.endswith("…"))

    def test_skipped_canonical_words_are_noted_not_held(self):
        # no human in the loop: what was said is shown, the skip is a quality note (owner, 2026-12-15)
        cards, issues, duration = self.build([("9:77", 0), ("9:77", 1), ("9:77", 5), ("9:77", 6)])
        self.assertFalse([i for i in P.check(cards, duration, issues) if "unrecited" in i])
        self.assertTrue(any("unrecited" in n for c in cards for n in c.quality_notes))

    def test_two_english_lines_form_a_balanced_block(self):
        width, _ = P.line_budget("english")
        for key in ("9:77", "2:255", "24:35", "3:140"):
            text = P.verses()[key]["english"]
            words = text.split()
            # the longest prefix that the layout could put on one card's two lines
            while words and P.lines_needed(words, "english") > 2:
                words.pop()
            lines = P.balanced_lines(" ".join(words))
            self.assertLessEqual(len(lines), 2)
            if len(lines) == 2:
                w1, w2 = (P.text_width(x, "english") for x in lines)
                self.assertLessEqual(max(w1, w2), width)
                self.assertGreater(min(w1, w2) / max(w1, w2), 0.6, lines)  # no stray word line

    def test_english_stays_on_one_line_when_a_split_allows_it(self):
        for key in ("2:255", "24:35", "9:77"):
            spec = [(key, i) for i in range(len(P.verses()[key]["words"]))]
            cards, issues, _ = self.build(spec)
            self.assertFalse(issues)
            for c in cards:
                if c.last > c.first:  # a single word cannot be split further
                    self.assertEqual(P.lines_needed(c.english.split(), "english"), 1, c.english)

    def test_hold_mode_keeps_the_card_through_a_contained_repeat(self):
        spec = [("1:2", 0), ("1:2", 1), ("1:2", 2), ("1:2", 3), ("1:2", 2), ("1:2", 3)]
        reshow, _, _ = self.build(spec)
        hold, _, _ = self.build(spec, "hold")
        self.assertTrue(any(c.repeat for c in reshow))
        self.assertLess(len(hold), len(reshow))


@unittest.skipUnless(READY, "needs the local corpus and translation-owners table")
class GapTest(unittest.TestCase):
    """An untitled gap (a reciter's mistake cut out by the engine) is a clip edge on both sides."""

    @staticmethod
    def build(before, after, gap=(5.4, 7.0), stray_energy=True):
        ws = words(before) + words(after, t0=gap[1] + 0.1)
        duration = ws[-1]["end"] + 1.5
        env = envelope(ws, duration)
        if stray_energy:   # the cut-out stray is speech too: no tail may run into it
            env[int(gap[0] * 100):int(gap[1] * 100)] = -20.0
        cards, issues = P.build_cards(ws, env, None, duration, gaps=[gap])
        P.time_cards(cards, duration)
        return cards, P.check(cards, duration, issues), duration

    def spec(self, n):  # words 0..n-1 of 9:77, timed from 0.5 s (word 6 ends at 4.9 s)
        return [("9:77", w) for w in range(n)]

    def test_gap_preserves_the_final_spoken_noun(self):
        cards, problems, _ = self.build([("27:17", n) for n in range(6)], [("27:17", 7), ("27:17", 8)])
        self.assertFalse(problems)
        english = " ".join(c.english for c in cards)
        self.assertIn("men", english)
        self.assertNotIn("birds", english)

    def test_no_card_in_or_across_a_gap(self):
        gap = (5.4, 7.0)
        cards, problems, _ = self.build(self.spec(7), [("9:77", w) for w in range(7, 15)], gap)
        self.assertFalse(problems)
        for c in cards:
            self.assertTrue(c.end <= gap[0] + 1e-6 or c.start >= gap[1] - 1e-6, (c.start, c.end))
            self.assertTrue(all(w["start"] < gap[0] for w in c.words) or all(w["start"] > gap[1] for w in c.words))

    def test_card_before_a_gap_ends_like_a_clip_end(self):
        gap = (5.4, 7.0)
        cards, _, _ = self.build(self.spec(7), [("9:77", w) for w in range(7, 15)], gap)
        before = max((c for c in cards if c.end <= gap[0] + 1e-6), key=lambda c: c.end)
        self.assertTrue(before.partial_tail)
        self.assertFalse(before.marker)
        self.assertLessEqual(before.speech_end, gap[0] + 1e-6)   # its tail stops at the stray
        self.assertGreaterEqual(before.end + 1e-6, before.speech_end)
        self.assertTrue(before.english.endswith("…"))
        self.assertTrue(before.fade_out)   # room before the gap: it fades out after its tail

    def test_tail_never_runs_into_the_cut_out_stray(self):
        gap = (5.0, 7.0)   # the stray starts right after word 6
        cards, problems, _ = self.build(self.spec(7), [("9:77", w) for w in range(7, 15)], gap)
        self.assertFalse(problems)
        before = max((c for c in cards if c.end <= gap[0] + 1e-6), key=lambda c: c.end)
        self.assertLessEqual(before.end, gap[0] + 1e-6)
        self.assertGreaterEqual(before.end + 1e-6, before.speech_end)

    def test_card_after_a_gap_starts_like_a_clip_start(self):
        gap = (5.4, 7.0)
        cards, problems, _ = self.build(self.spec(7), [("9:77", w) for w in range(4, 15)], gap)   # a restart
        self.assertFalse(problems)
        after = min((c for c in cards if c.start >= gap[1] - 1e-6), key=lambda c: c.start)
        self.assertTrue(after.partial_head)
        self.assertEqual(after.first, 4)
        self.assertGreaterEqual(after.start, gap[1] - 1e-6)
        self.assertEqual(sum(c.marker for c in cards), 1)   # only the completed ayah after the gap

    def test_skip_over_a_gap_is_a_note(self):
        cards, problems, _ = self.build(self.spec(5), [("9:77", w) for w in range(9, 15)])
        self.assertFalse(problems)
        self.assertTrue(any("unrecited" in n for c in cards for n in c.quality_notes))


class EnglishEdgeTest(unittest.TestCase):
    """A clip that stops inside an ayah shows English for unheard words only as a noted last resort."""

    @staticmethod
    def english_issues(key, last, first=0):
        ws = [{"key": key, "word": i, "start": 1 + 0.5 * j, "end": 1.4 + 0.5 * j, "confidence": 1.0,
               "coverage": 1.0, "support": 1.0, "heardRequired": True}
              for j, i in enumerate(range(first, last + 1))]
        dur = ws[-1]["end"] + 1.5
        env, voice = np.full(int(dur * 100), -60.0), np.zeros(int(dur * 100))
        for w in ws:
            env[int(w["start"] * 100):int(w["end"] * 100)] = -20.0
            voice[int(w["start"] * 100):int(w["end"] * 100)] = 1.0
        cards, issues = P.build_cards(ws, env, voice, dur)
        return [i for i in issues if "English" in i] + [n for c in cards for n in c.english_notes]

    def test_unheard_meaning_is_noted_never_held(self):
        # English at a clip edge never holds (owner, 2026-12-15): a note, never an issue
        for key, last in (("10:49", 9),     # "except as Allah wills" without ٱللَّهُ
                          ("32:29", 5)):    # "belief" without إِيمَـٰنُهُمْ
            notes = self.english_issues(key, last)
            self.assertTrue(notes)
            self.assertFalse([n for n in notes if "unheard" not in n and "Saheeh" not in n])

    @staticmethod
    def cards(spec):
        ws = [{"key": k, "word": i, "start": 1 + 0.6 * j, "end": 1.5 + 0.6 * j, "confidence": 1.0,
               "coverage": 1.0, "support": 1.0, "heardRequired": True} for j, (k, i) in enumerate(spec)]
        dur = ws[-1]["end"] + 1.5
        env, voice = np.full(int(dur * 100), -60.0), np.zeros(int(dur * 100))
        for w in ws:
            env[int(w["start"] * 100):int(w["end"] * 100)] = -20.0
            voice[int(w["start"] * 100):int(w["end"] * 100)] = 1.0
        cards, issues = P.build_cards(ws, env, voice, dur)
        P.time_cards(cards, dur)
        return cards, P.check(cards, dur, issues)

    def test_saheeh_when_bridges_cannot_be_cut_honestly(self):
        # 2:216 from «وَعَسَىٰٓ»: Bridges opens "even though you dislike it", the unheard «كُرْهٌ»
        cards, problems = self.cards([("2:216", i) for i in range(6, 25)])
        self.assertFalse(problems)
        self.assertEqual({c.translation for c in cards}, {"sahih"})   # one verse, one translation
        self.assertTrue(cards[0].english.startswith("But perhaps you hate a thing"))
        self.assertEqual(sum(len(c.english_notes) for c in cards), 1)

    def test_nearest_bridges_span_when_neither_can(self):
        # 7:27 ending at «يَفْتِنَنَّكُمُ»: both translations name the unheard «ٱلشَّيْطَـٰنُ»
        cards, problems = self.cards([("7:27", i) for i in range(4)])
        self.assertFalse(problems)
        self.assertEqual(cards[-1].translation, "bridges")
        self.assertIn("Satan", cards[-1].english)
        self.assertTrue(any("unheard" in n for n in cards[-1].english_notes))

    def test_lone_repeat_gets_english(self):
        # 4:75: a lone «ٱلظَّالِمِ» before the restart has no Bridges English of its own
        spec = [("4:75", i) for i in range(14, 22)] + [("4:75", 19)] + [("4:75", i) for i in range(19, 25)]
        cards, problems = self.cards(spec)
        self.assertFalse(problems)
        self.assertTrue(all(c.english for c in cards))

    def test_missing_translation_still_holds(self):
        with mock.patch.object(P, "verse_english", lambda key, source=None: None):
            _, problems = self.cards([("2:216", i) for i in range(6, 10)])
        self.assertTrue([p for p in problems if "no English" in p])

    def test_honest_cuts_pass(self):
        self.assertFalse(self.english_issues("10:49", 10))
        self.assertFalse(self.english_issues("3:190", 6))   # only the emphasis "surely" crosses


if __name__ == "__main__":
    unittest.main()
