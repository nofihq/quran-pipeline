#!/usr/bin/env python3
"""Subtitle presentation for the v2 engine: spoken words -> bilingual cards -> ASS.

Everything layout-dependent is read from config/subtitle_style.json, so a
different font, size or line budget changes the chunking without code edits.

1. Runs. The aligned spoken words are split into runs of consecutive canonical
   words. A backward jump (the reciter repeating) starts a new run; each run's
   cards are separate occurrences with their own fade-in, hold and fade-out.
   A forward jump inside the clip (canonical words never recited) is reported
   as a quality failure.
2. Chunking. Inside each ayah piece of a run, a dynamic programme chooses card
   boundaries. A card must fit the configured Arabic and English line budgets
   (measured with the real fonts). Boundaries are preferred where the reciter
   pauses, at waqf marks, and where the English translation can be cut cleanly
   at the same Arabic word (English tokens own Arabic words via the precomputed
   ownership table). Very short and very long cards are penalised.
3. Timing. A card appears just before its first word's onset and stays fully
   visible through the last audible energy of its last word (tails.py); it is
   held into the next card when the pause is short and cross-fades with it,
   otherwise it fades out after the acoustic tail.
4. Quality. Missing translation, unrecited canonical words, non-monotonic or
   too-short timing and layout overflow make the job fail closed.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# The v2 style (centred block measured from followed accounts); QP_SUBTITLE_STYLE
# selects another style file, e.g. config/subtitle_style.json (v1 lower band).
STYLE_PATH = Path(os.environ.get("QP_SUBTITLE_STYLE", ROOT / "config/subtitle_style_v2.json"))
BRIDGES = ROOT / "models/quran-corpus/quran-uthmani-bridges.json"
OWNERS = ROOT / "models/quranpipeline-aligner/translation-owners.json"
FONT_DIR = ROOT / "assets/fonts/ttf"
WAQF = set("ۖۗۘۚۛۜ")
# Distance (in English tokens) outside its owner's anchor bracket beyond which a
# glossed token is treated as misowned. True reorderings measured: at most 6
# (50:12, 32:29); table errors released: 14 (4:29), 65 (14:22).
STRAY_TOKENS = 8
# Negation in the translation, function words and the lexical forms it uses for
# «لا، ما، لم، غير» ("are unaware" for «لَا يَشْعُرُونَ», "undoubtedly" for «لَا جَرَمَ»):
# words found where a verse's English had fewer negations than its Arabic glosses.
# Not "lest": "I fear lest they kill me" (28:33) negates nothing.
NEGATION = {"not", "no", "nothing", "never", "nor", "none", "neither", "nobody", "naught", "cannot",
            "nay", "unable", "unaware", "unless", "without", "barely", "undoubtedly", "incapable",
            "unfailing", "uninhabited", "untouched"}
# Relative pronouns: they only link a clause to its noun and carry no meaning of
# their own (unlike quantifiers "all", "any" or prepositions "before").
RELATIVE = {"who", "whom", "whose", "which"}
# Auxiliaries: tense and voice of the verb they precede, not meaning of their own.
AUXILIARY = {"am", "is", "are", "was", "were", "be", "been", "being", "has", "have", "had"}
# A participle after an auxiliary ("has purified", "were given", "had sent"): the
# auxiliary is that verb's tense or voice.
PARTICIPLE = re.compile(r"(?:[^e]ed|en|wn|ne)$|^(?:sent|left|caught|taught|made|brought|thought|told|held|kept|found|put|"
                        r"set|let|come|become|struck|spent|lost|won|sought|laid|paid|said|heard|met|led|fed|built|"
                        r"born|borne|sworn|torn|slain|stood|sat|bought|fought|run|hit|cast|split|shut|read)$")
LINKS = {"and", "so", "then", "but", "or", "indeed", "surely", "not"}
# Pronouns and relatives: a gloss made only of these carries no content of its own.
PRONOUN = {"i", "me", "my", "we", "us", "our", "you", "your", "he", "him", "his", "she", "her", "it",
           "its", "they", "them", "their", "this", "that", "these", "those"} | RELATIVE
# Quantifiers: closed-class words that carry meaning of their own, like negation.
QUANTIFIER = {"any", "all", "every", "each", "some", "both", "whole", "entire"}
_family = lambda w: "not" if w in NEGATION or w.endswith(("n't", "n’t")) else w


def _gloss(word: dict) -> str:
    """A word's English gloss, with "Nay" kept as a negation only for «لا» words
    (كَلَّا، فَلَا): for «بَلْ» and «بَلَىٰ» it means "rather" and "yes"."""
    g = word.get("english", "")
    if "لا" not in re.sub(r"[^\u0621-\u064a]", "", word.get("arabic", "")):
        g = re.sub(r"\b[Nn]ay\b", "rather", g)
    return g


def _distinct(glosses: list[str]) -> list[str]:
    """Glosses with consecutive repeats dropped: a phrase gloss split over two Arabic
    words ("which you did not see" on both in 9:40) is one meaning."""
    return [g for i, g in enumerate(glosses) if i == 0 or g != glosses[i - 1]]

TOKEN = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")

# Chunking weights (nats-like units). Structural preferences, not clip-specific.
CARD_COST = 1.0          # each extra card
PAUSE_BONUS = 2.5        # per second of pause at a boundary (capped at 1 s)
WAQF_BONUS = 1.0         # boundary after a stop mark
ENGLISH_CROSS = 1.5      # per English anchor on the wrong side of a cut
ENGLISH_GAP = 0.5        # per unowned English token whose side of the cut is a guess
ENGLISH_PUNCT = 0.5      # cut falls after English punctuation
SHORT_CARD = 4.0         # per second below the minimum readable time
MIN_VISIBLE = 0.6        # a card shown for less is a flash: the quality check holds it
FLASH_CARD = 50.0        # so the chunker avoids one whenever any other layout fits
LONG_CARD = 0.8          # per second above the soft maximum
EXTRA_LINE = 4.0         # per English line beyond layout.preferred_english_lines:
                         # dearer than one or two stray anchors (often a repeated word
                         # anchored ambiguously) but cheaper than a split that moves a
                         # reordered phrase's meaning (3+ anchors) to the wrong card.
                         # 8 -> 4 on 2026-12-12: crossings 49 -> 39 on 84 clips.
LEAD = 0.15              # card appears this long before the first onset
HOLD_GAP = 1.2           # pauses up to this long keep the card until the next one
TAIL_MARGIN = 0.2        # extra fully-visible time after the acoustic tail
FIT_SAFETY = 0.04        # fraction of the line width kept free (see line_budget)

# Fixed formulas (not Quran ayahs; never given a surah/ayah ID). Text and English
# are the existing pipeline's vetted source, scripts/lib/fixed_formula_source.mjs,
# with its per-word English ownership. Word indices match align.FORMULAS_*.
FORMULAS = {
    "formula:istiadhah": (["أَعُوذُ", "بِاللَّهِ", "مِنَ", "الشَّيْطَانِ", "الرَّجِيمِ"],
                          ["I seek refuge", "in Allah", "from", "Satan,", "the accursed."]),
    "formula:bismillah": (["بِسْمِ", "اللَّهِ", "الرَّحْمَٰنِ", "الرَّحِيمِ"],
                          ["In the name", "of Allah,", "the Most Compassionate,", "the Most Merciful."]),
    "formula:closing": (["صَدَقَ", "اللَّهُ", "الْعَظِيمُ"],
                        ["Allah", "the Almighty", "has spoken the truth."]),
    # said after al-Fatiha (align.FORMULA_AFTER_AYAH); a supplication, not Quran
    "formula:amin": (["آمِينَ"], ["Amen."]),
    # the takbir of a prayer recording, before or after the passage (align.FORMULAS_*)
    "formula:takbir": (["اللَّهُ", "أَكْبَرُ"], ["Allah", "is the Greatest."]),
    "formula:takbir_end": (["اللَّهُ", "أَكْبَرُ"], ["Allah", "is the Greatest."]),
}


def is_formula(key: str) -> bool:
    return key.startswith("formula:")


def word_arabic(w: dict) -> str:
    """Display Arabic of one aligned word (ayah word or formula word)."""
    if is_formula(w["key"]):
        return FORMULAS[w["key"]][0][w["word"]]
    return verses()[w["key"]]["words"][w["word"]]["arabic"]


# --------------------------------------------------------------------------- static data

@lru_cache(None)
def style() -> dict:
    return json.loads(STYLE_PATH.read_text(encoding="utf-8"))


@lru_cache(None)
def verses() -> dict[str, dict]:
    return {v["verseKey"]: v for v in json.loads(BRIDGES.read_text(encoding="utf-8"))["verses"]}


@lru_cache(None)
def owners() -> dict[str, dict]:
    return json.loads(OWNERS.read_text(encoding="utf-8"))["verses"]


@lru_cache(None)
def _font(kind: str):
    st = style()
    if kind == "arabic":
        name = st["arabic"].get("font_file")
        path = FONT_DIR / name if name else ROOT / st["typography_evidence"]["arabic_font_file"]
    else:
        path = FONT_DIR / (st["english"].get("font_file") or "DejaVuSerif.ttf")
    return _libass_font(str(path), st[kind]["font_size"])


@lru_cache(None)
def _libass_font(path: str, size: float):
    """A PIL font drawn at the scale libass uses for `\\fs size`: libass makes the
    font's ascent + descent equal to the size, PIL makes the em equal to it."""
    from PIL import ImageFont
    probe = ImageFont.truetype(path, 1000, layout_engine=ImageFont.Layout.RAQM)
    ascent, descent = probe.getmetrics()
    return ImageFont.truetype(path, max(1, int(round(size * 1000 / (ascent + descent)))),
                              layout_engine=ImageFont.Layout.RAQM)


def text_width(text: str, kind: str) -> float:
    font = _font(kind)
    kwargs = {"direction": "rtl", "language": "ar"} if kind == "arabic" else {}
    return float(font.getlength(text, **kwargs))


@lru_cache(None)
def _marker_width(ayah: int) -> float:
    """Rendered width of the ayah-number glyph plus its separating space."""
    st = style()
    m = st.get("ayah_marker", {})
    if not m.get("enabled"):
        return 0.0
    tag = marker_ass(ayah)
    size = float(re.search(r"\\fs([\d.]+)", tag).group(1))
    cp = int(m["pua_base"], 16) + ayah - 1
    if cp <= int(m["pua_max"], 16):
        font = _libass_font(str(FONT_DIR / "quran_common.ttf"), size)
        return float(font.getlength(chr(cp))) + text_width(" ", "arabic")
    return text_width("۝" + "".join(chr(0x660 + int(d)) for d in str(ayah)), "arabic") + text_width(" ", "arabic")


def arabic_fits(words: list[str], ayah: int | None) -> bool:
    """Does a card's Arabic line, as drawn (ornate brackets and ayah marker included), fit?"""
    width, lines = line_budget("arabic")
    br = style().get("ornate_brackets", {})
    extra = text_width(f"{br['open']} ", "arabic") + text_width(f" {br['close']}", "arabic") if br.get("enabled") else 0.0
    extra += _marker_width(ayah) if ayah else 0.0
    if lines > 1:
        return lines_needed(words, "arabic") <= lines and text_width(" ".join(words), "arabic") + extra <= width * lines
    return text_width(" ".join(words), "arabic") + extra <= width


def line_budget(kind: str) -> tuple[float, int]:
    st, layout = style(), style()["layout"]
    width = st["resolution"]["width"] - st[kind]["margin_left"] - st[kind]["margin_right"]
    bounds = layout.get("glyph_bounds")
    if bounds:
        width = min(width, bounds["right"] - bounds["left"])
    lines = layout.get("max_english_rendered_lines", 2) if kind == "english" else layout.get("max_arabic_rendered_lines", 1)
    # Outline, blur and shaping differences make libass need slightly more than
    # the measured advance; a line that only just fits would be re-wrapped.
    return width * (1 - FIT_SAFETY), lines


def lines_needed(words: list[str], kind: str) -> int:
    """Greedy word wrap at the configured width (libass wraps the same way)."""
    width, _ = line_budget(kind)
    space = text_width(" ", kind)
    lines, current = 1, 0.0
    for w in words:
        wl = text_width(w, kind)
        if current and current + space + wl > width:
            lines, current = lines + 1, wl
        else:
            current = current + space + wl if current else wl
    return lines


def balanced_lines(text: str, kind: str = "english") -> list[str]:
    """Break text into at most the budgeted lines as an even block.

    Greedy wrapping leaves one long line and a stray word below it. Like the
    followed accounts, a two-line card is set as a block: both lines nearly the
    same width, the top one slightly longer (a gentle taper), preferring a break
    after punctuation when it costs little balance."""
    words = text.split()
    width, budget = line_budget(kind)
    if not words or text_width(text, kind) <= width or budget < 2:
        return [text] if words else []
    best, best_cost = None, float("inf")
    for k in range(1, len(words)):
        top, bottom = " ".join(words[:k]), " ".join(words[k:])
        w1, w2 = text_width(top, kind), text_width(bottom, kind)
        if w1 > width or w2 > width:
            continue
        cost = (w1 - w2) / width if w1 >= w2 else 2.5 * (w2 - w1) / width
        if re.search(r"[,;:.!?—–]$", words[k - 1]):
            cost -= 0.06
        if cost < best_cost:
            best, best_cost = [top, bottom], cost
    return best or [text]


# --------------------------------------------------------------------------- English ownership

EMPHASIS = {"surely", "indeed", "truly", "certainly", "most", "verily"}
# Function words: a gloss made only of these names no meaning a stray token could carry.
FUNCTION = PRONOUN | LINKS | AUXILIARY | EMPHASIS | {
    "the", "a", "an", "of", "for", "with", "to", "from", "in", "on", "at", "by", "upon", "about", "as", "if",
    "when", "what", "there", "both"}   # "both" marks a dual pronoun in glosses («هُمَا» "they both")


@dataclass
class VerseEnglish:
    text: str
    spans: list[tuple[int, int]]          # character span of each token in `text`
    anchors: list[tuple[int, int]]        # (token index, owning Arabic word), monotonic subset
    raw: list[tuple[int, int]] = field(default_factory=list)  # every ownership pair

    def cut(self, k: int, edge: str | None = None, trim: frozenset = frozenset()) -> tuple[int, int]:
        """Best English token cut for an Arabic cut before word k: (token index, crossings).

        The cut position respects the monotonic anchors (so the English is never
        reordered); crossings count *all* ownership pairs left on the wrong side,
        i.e. meaning that the English expresses across this Arabic boundary.
        Between two heard cards, ties prefer punctuation, then the earliest cut. At a
        clip edge (`edge` "start": word k-1 unheard; "stop": word k unheard) the cut
        moves on, among ties, past the tokens in `trim` next to it (see `edge_trim`),
        which then stay on the unheard side, never shown."""
        n = len(self.spans)
        best, found = (0, 10 ** 9), None
        ranked = []
        for c in range(n + 1):
            if any((t < c) != (o < k) for t, o in self.anchors):
                continue
            cross = sum(1 for t, o in self.raw if (t < c) != (o < k))
            punct = 0.0
            if 0 < c < n:
                between = self.text[self.spans[c - 1][1]:self.spans[c][0]]
                punct = 1.0 if re.search(r"[,;:.!?—–]", between) else 0.0
            ranked.append((cross, -punct, c))
            if found is None or (cross, -punct, c) < found:
                found, best = (cross, -punct, c), (c, cross)
        if edge is None or not ranked:
            return best
        # only ever trim from the cut between heard cards, never show more
        ties, c = {c for cross, _, c in ranked if cross == best[1]}, best[0]
        if edge == "start":
            while c in trim and c + 1 in ties:
                c += 1
        else:
            while c - 1 in trim and c - 1 in ties:
                c -= 1
        return c, best[1]

    def emphasis(self, t: int) -> bool:
        """Token t only intensifies (the لَ / إِنَّ emphasis of a later word): it
        carries no content of its own, so showing it early misstates nothing."""
        return self.text[self.spans[t][0]:self.spans[t][1]].lower() in EMPHASIS

    def token(self, t: int) -> str:
        return self.text[self.spans[t][0]:self.spans[t][1]].lower()

    def misowned(self, t: int, o: int, shown: range, glosses: list[str], unheard: list[str],
                 heard_words: range = range(0), owner_gloss: str = "", unit: range = range(0),
                 orphans: frozenset = frozenset(), edge: int = 0) -> bool:
        """Pair (t, o) is an ownership-table error, not meaning of the unheard word o:
        token t sits far (STRAY_TOKENS or more) outside o's place among the ordered
        anchors, and its word is accounted for by the heard side (the shown English
        has no more copies of it than the heard words' glosses). The table misplaces
        repeated words ("you" at the end of 4:29 given to an early «منكم»). A real
        reordering stays close: 6:6 "Have they not seen" keeps "not" one token
        from «أَلَمْ», though a later heard «لَمْ» is glossed "not". The accounting
        counts negation words as one family ("nothing", "never", "not"), and for a
        negation the accounting must also close on the unheard side: the English
        not shown has as many negations as the unheard words' glosses. Otherwise an
        unheard negation may sit, unowned, in the shown English (9:54 from word 1
        shows "nothing has prevented them" for an unheard «وَمَا» glossed "not")."""
        if t not in shown:
            return False
        lo = max((u for u, p in self.anchors if p < o), default=-1)
        hi = min((u for u, p in self.anchors if p > o), default=len(self.spans))
        if max(lo - t, t - hi) < STRAY_TOKENS:
            return False
        word = _family(self.token(t))
        # A relative pronoun that the table gives, far away, to a word already owning
        # the same pronoun in its own place is a duplicate assignment, and when the
        # nearest tokens on both sides belong (in place) to heard words it is theirs: 25:74 "the ones who were
        # mindful" given to the opening "And those who", whose "who" is token 4, sits
        # between "the" and "mindful" of the heard «لِلْمُتَّقِينَ». Without heard
        # neighbours its true owner may be unheard too (5:93 from «ٱلصَّـٰلِحَـٰتِ»: the
        # second "have" of "have done" is «وَعَمِلُوا۟»'s). Content words are not excused
        # this way: 17:23 repeats the fronted verb ("and He has decreed excelling...").
        in_place = {u: p for u, p in self.raw if (u, p) in set(self.anchors)}
        left = [in_place[u] for u in range(t - 1, -1, -1) if u in in_place][:1]
        right = [in_place[u] for u in range(t + 1, len(self.spans)) if u in in_place][:1]
        sandwiched = bool(left and right and all(p in heard_words for p in left + right))
        if sandwiched and word in RELATIVE and any(u != t and p == o and self.token(u) == self.token(t)
                                                   and max(lo - u, u - hi) < STRAY_TOKENS for u, p in self.raw):
            return True
        # Any other far stray inside one heard word's in-place English (both neighbours
        # are that word's) is part of its rendering, when it is not the unheard owner's
        # own gloss word (the fronted verb repeated in 17:23 is) nor a negation or
        # quantifier (their accounting follows): 9:40 gives "aided" of "and aided him"
        # («وَأَيَّدَهُۥ») to the opening «ٱللَّهُ». Between two different words a far
        # stray may be a real long reordering: 14:23 "...and did righteous deeds were
        # entered into gardens" is the opening «وَأُدْخِلَ».
        if sandwiched and left == right and word != "not" and word not in QUANTIFIER and \
                word not in {_family(x) for x in TOKEN.findall(owner_gloss.lower())} and \
                any(p in unit for _, p in self.anchors) and \
                not any(min(o, edge) < j < max(o, edge) for j in orphans):
            return True
        count = lambda gs: sum(_family(x) == word for g in _distinct(gs) for x in TOKEN.findall(g.lower()))
        have = sum(1 for u in shown if _family(self.token(u)) == word)
        if have > count(glosses):
            return False
        # Free translations drop pronouns and function words, so the heard side's count
        # is enough for them. Negations and quantifiers carry meaning: when the unheard
        # owner's own gloss has the word, the copies not shown must cover the unheard
        # glosses too, or the shown copy may be the unheard word's. 55:39 merges «إِنسٌ»
        # "any man" and «جَآنٌّ» "any jinn" into "neither any human nor unseen being":
        # a clip ending before «جَآنٌّ» is not excused by "any man".
        if word != "not" and not (word in QUANTIFIER and
                                  word in {_family(x) for x in TOKEN.findall(owner_gloss.lower())}):
            return True
        hidden = sum(1 for u in range(len(self.spans)) if u not in shown and _family(self.token(u)) == word)
        return hidden >= count(unheard)

    def negations(self, shown: range) -> int:
        return sum(_family(self.token(u)) == "not" for u in shown)

    def negation_unheard(self, glosses: list[str], heard: range, shown: range) -> bool:
        """The shown English carries a negation whose Arabic was not heard. Negating
        words are the gloss units (consecutive identical glosses are one unit) with
        negation tokens. When the verse's English has exactly as many negations, the
        i-th English negation belongs to the i-th Arabic one (negation order is kept
        by the translation): a shown negation needs its whole unit heard. When the
        counts differ by d (the English merges "harm or benefit" or adds a "not" for
        «إلا»), the j-th English negation may pair with any unit from j-d to j+d in
        that direction, and all of them must be heard. Unowned negations ("no sin"
        in 24:29, "nothing" in 9:54) are caught here."""
        units = []
        for i, g in enumerate(glosses):
            if units and units[-1][0] == g:
                units[-1][1].append(i)
            else:
                units.append((g, [i]))
        arabic = [ws for g, ws in units for x in TOKEN.findall(g.lower()) if _family(x) == "not"]
        english = [u for u in range(len(self.spans)) if _family(self.token(u)) == "not"]
        whole = lambda ws: all(w in heard for w in ws)
        for j, u in enumerate(english):
            if u not in shown:
                continue
            window = self.negation_window(j, u, arabic, len(english))
            if not window or not all(whole(ws) for ws in window):
                return True
        return False

    def negation_window(self, j: int, u: int, arabic: list[list[int]], count: int) -> list[list[int]]:
        """The Arabic negation units that the j-th of `count` English negations (token
        u) may translate: by order, units j-d..j+d when the counts differ by d; of
        those, the ones whose place among the anchors is within STRAY_TOKENS of u, if
        any is (a real reordering stays close). 4:77's "you will not be dealt with
        unjustly" is the closing «وَلَا»'s, not the «لَوْلَآ» ("if only") 40 tokens back."""
        extra, fewer = max(0, count - len(arabic)), max(0, len(arabic) - count)
        window = arabic[max(0, j - extra):min(len(arabic), j + fewer + 1)]
        if len(window) < 2:
            return window

        def near(ws: list[int]) -> bool:
            lo = max((t for t, o in self.anchors if o < min(ws)), default=-1)
            hi = min((t for t, o in self.anchors if o > max(ws)), default=len(self.spans))
            return max(lo - u, u - hi) < STRAY_TOKENS
        return [ws for ws in window if near(ws)] or window

    def ambiguity(self, k: int) -> int:
        """English tokens whose side of an Arabic cut before word k is unknown (no owner)."""
        lo = max((t + 1 for t, o in self.anchors if o < k), default=0)
        hi = min((t for t, o in self.anchors if o >= k), default=len(self.spans))
        return max(0, hi - lo)

    def piece(self, a: int, b: int) -> str:
        if a >= b:
            return ""
        start = self.spans[a][0]
        end = self.spans[b - 1][1] if b < len(self.spans) else len(self.text)
        if b < len(self.spans):  # keep closing punctuation/brackets that belong to the piece
            tail = re.match(r"[^A-Za-z0-9(\[“\"]*", self.text[end:self.spans[b][0]]).group(0)
            end += len(tail.rstrip())
            # A straight quote immediately after punctuation can close the
            # quotation that began in this very piece.
            if self.text[end:end+1] == '"' and self.text[max(0, start-1):end].count('"') % 2:
                end += 1
        # leading opening punctuation belongs to this piece
        while start > 0 and self.text[start - 1] in "([“\"‘":
            start -= 1
        return tidy(self.text[start:end].strip())


# The downloaded Bridges text lost spaces where its print edition changes colour. The
# ownership tables count such a pair as one token, so the space returns only on display.
_GLUED = {x.replace(" ", ""): x for x in """
Allah for|Allah is|Enjoy your|May Allah|One Who|On it|This is|a Trustee|and a|and adversity|and said|and turned|and we|a pair
are alone|are the|are those|as to|become lost|been brought|blessing and|decorated it|deliver but|deniers is|despite what
disbelieved the|firmly and|for him|gets one|gold and|had collected|have unlocked|in exchange|is in|knows whatever|madness in
none sent|nor any|nor drink|of the|one who|only duty|pagan ignorance|preceded us|really be|sent no|should be|the Garden|the Hour
the dominion|them is|then he|they love|they used|those who|used to|will come|with My|with a|women who|you can
""".replace("\n", "|").strip("|").split("|")} | {"bequether": "bequeather"}
_GLUED_RE = re.compile(r"(?<![\w’'])(" + "|".join(sorted(_GLUED, key=len, reverse=True)) + r")(?![\w’'])")


def tidy(text: str) -> str:
    """English as printed: the lost spaces back, none inside a word or a quotation mark."""
    text = _GLUED_RE.sub(lambda m: _GLUED[m[1]], text)
    text = text.replace("befor e ", "before ").replace("revel ation", "revelation")
    text = re.sub(r"(?<=[a-z])([,:.])(?=[A-Za-z]{2})", r"\1 ", text)
    text = re.sub(r"(?<=[a-z]) \((e?s)\)", r"(\1)", text)                # "sight (s)", "darkness (es)"
    return re.sub(r"“ +", "“", re.sub(r" +(?=”)", "", text))


# English translations, each with its own token-ownership table: Bridges is primary;
# Saheeh International stands in for a verse whose Bridges English cannot be cut
# honestly at a clip edge (see `build_cards`).
TRANSLATIONS = {"bridges": "english", "sahih": "partialEnglish"}
TRANSLATION_NAMES = {"bridges": "Bridges (Fadel Soliman)", "sahih": "Saheeh International"}
_SOURCE: ContextVar[dict] = ContextVar("english_source", default={})


@contextmanager
def english_source(choice: dict[str, str]):
    """Within the block, verse_english(key) uses translation choice[key] (default Bridges)."""
    token = _SOURCE.set({**_SOURCE.get(), **choice})
    try:
        yield
    finally:
        _SOURCE.reset(token)


def verse_english(key: str, source: str | None = None) -> VerseEnglish | None:
    return _verse_english(key, source or _SOURCE.get().get(key, "bridges"))


@lru_cache(None)
def _verse_english(key: str, source: str) -> VerseEnglish | None:
    verse, table = verses().get(key), owners().get(key, {}).get(source)
    if verse is None or table is None or not verse.get(TRANSLATIONS[source]):
        return None
    text = verse[TRANSLATIONS[source]]
    norm_chars, back = [], []
    for i, ch in enumerate(text):
        for d in unicodedata.normalize("NFKD", ch):
            if unicodedata.category(d) != "Mn":
                norm_chars.append(d)
                back.append(i)
    norm = "".join(norm_chars)
    spans = [(back[m.start()], back[m.end() - 1] + 1) for m in TOKEN.finditer(norm)]
    if len(spans) != len(table["tokens"]):
        return None
    anchors = sorted((int(t), o) for t, o in table["owners"].items())
    # longest non-decreasing subsequence of owners: drop anchors that break order
    best: list[list[tuple[int, int]]] = []
    for t, o in anchors:
        cand = max((seq for seq in best if seq[-1][1] <= o), key=len, default=[])
        best.append(cand + [(t, o)])
    return VerseEnglish(text, spans, max(best, key=len, default=[]), anchors)


def edge_leak(key: str, first: int, last: int, side: str) -> bool:
    """Heard words first..last of verse `key` meet a clip edge at `side` ("start":
    word first-1 was not heard; "stop": word last+1 was not heard). True when the
    English cannot begin or end there without showing the meaning of unheard words:
    a shown token owned by an unheard word (unless it is emphasis or a table error,
    see `VerseEnglish.misowned`), a shown negation whose Arabic was not heard, or an
    unheard content word next to the cut that owns no English (its meaning may be
    absorbed into the shown side: 10:49 "except as Allah wills" ending at شَآءَ)."""
    english = verse_english(key)
    words = verses()[key]["words"]
    n = len(words)
    glosses = [_gloss(w) for w in words]
    owned = {o for _, o in english.raw}
    heard = glosses[first:last + 1]
    unheard = glosses[:first] + glosses[last + 1:]
    # particles (أَن، فِى، مِن) often own no token; content words (ٱللَّهُ) must
    content = lambda j: len(re.sub(r"[^\u0621-\u064a\u0671]", "", words[j]["arabic"])) >= 4
    heard_anchors = [t for t, o in english.anchors if first <= o <= last]
    heard_words = range(first, last + 1)
    owner_of = dict(english.raw)
    k = last + 1 if side == "stop" else first
    silent = k if side == "stop" else k - 1

    # unheard words that own no English and whose gloss has a content word outside
    # brackets ("anything", not "when" or "[for it]")
    orphans = frozenset(j for j in range(n) if j not in heard_words and j not in owned and
                        {_family(x) for x in TOKEN.findall(re.sub(r"\[[^\]]*\]|\([^)]*\)", "",
                                                                  glosses[j]).lower())} - FUNCTION)

    def unit(o: int) -> range:  # consecutive words with one gloss are one meaning
        a, b = o, o
        while a > 0 and glosses[a - 1] == glosses[o]:
            a -= 1
        while b < n - 1 and glosses[b + 1] == glosses[o]:
            b += 1
        return range(a, b + 1)

    def leaks(shown: range) -> bool:
        if side == "stop":
            crossing = lambda t, o: t in shown and o >= k
            rim = range(max(heard_anchors, default=shown.stop - 1) + 1, shown.stop)
        else:
            crossing = lambda t, o: t in shown and o < k
            rim = range(shown.start, min(heard_anchors, default=shown.start))
        # English at the cut before the first in-place token of a heard word, whose side
        # is the cut's guess. Unless all of it is owned by heard words, a duplicate excuse
        # is not trusted (see `VerseEnglish.misowned`): 5:93 from «ٱلصَّـٰلِحَـٰتِ» opens with
        # the unowned "have done" of the unheard «وَعَمِلُوا۟».
        clean = all(owner_of.get(u) in heard_words for u in rim)
        anchors = set(english.anchors)
        # An auxiliary right before a heard verb's in-place participle is that verb's tense,
        # whoever the table gives it to (87:14 "who has purified himself": "has" is given
        # to the unheard «أَفْلَحَ» "has succeeded"). Not when its owner is itself a copula:
        # 4:96 "Allah has always been Oft-Forgiving" is the unheard «وَكَانَ» "And is".
        copula = lambda o: not {_family(x) for x in TOKEN.findall(glosses[o].lower())} - AUXILIARY - PRONOUN - LINKS
        auxiliary = lambda t, o: english.token(t) in AUXILIARY and t + 1 in shown and \
            (t + 1, owner_of.get(t + 1)) in anchors and owner_of[t + 1] in heard_words and \
            PARTICIPLE.search(english.token(t + 1)) is not None and not copula(o)
        return any(crossing(t, o) and not english.emphasis(t) and not auxiliary(t, o)
                   and not english.misowned(t, o, shown, heard, unheard, heard_words if clean else range(0),
                                                 glosses[o], unit(o), orphans, k - (side == "stop"))
                   for t, o in english.raw) or \
            english.negation_unheard(glosses, heard_words, shown)

    # The English shown at a clip edge (`edge_cut`) leaves unowned English on the
    # unheard side. The cut between heard cards is checked too, as if shown: unheard
    # meaning in the unowned English it adds means the table is unreliable at this
    # edge (9:126 from «وَلَا» trims the unheard «لَا»'s "neither", but "repent" next to
    # it is the unheard «يَتُوبُونَ»'s, given by the table to «يَذَّكَّرُونَ»). Fail closed.
    trimmed = range(edge_cut(key, first, "start") if first > 0 else 0,
                    edge_cut(key, last + 1, "stop") if last < n - 1 else len(english.spans))
    between = range(english.cut(first)[0] if first > 0 else 0,
                    english.cut(last + 1)[0] if last < n - 1 else len(english.spans))
    # Unless the trimmed English begins (or ends) with the edge word's own English: then
    # what was cut away is only English `edge_trim` gives to the unheard side (1:7 from
    # «ٱلضَّآلِّينَ» shows "those who have gone astray", the "nor" of «وَلَا» cut away).
    edge_word, edge_token = (first, trimmed.start) if side == "start" else (last, trimmed.stop - 1)
    anchored = (edge_token, edge_word) in set(english.raw)
    # An unheard pronoun or relative next to the cut that owns no English is not silent
    # when English of its gloss was cut away on its side (23:103: "who" of «ٱلَّذِينَ»).
    # A content word is: the table may have given its English, still shown, to the heard
    # word (43:74 from «خَـٰلِدُونَ» would show "Hell" of the unheard «جَهَنَّمَ»).
    cut_away = set(between) - set(trimmed)
    silent_cut = 0 <= silent < n and TOKEN.findall(glosses[silent].lower()) and \
        all(x in PRONOUN for x in TOKEN.findall(glosses[silent].lower())) and \
        any(_locates(key, u, k, side) for u in cut_away)
    return leaks(trimmed) or (not anchored and leaks(between)) or \
        (silent not in owned and content(silent) and not silent_cut)


# --------------------------------------------------------------------------- cards

@dataclass
class Card:
    key: str
    first: int                 # first canonical word index (inclusive)
    last: int                  # last canonical word index (inclusive)
    words: list[dict]
    arabic: str
    english: str
    repeat: bool
    start: float = 0.0
    end: float = 0.0
    speech_start: float = 0.0
    speech_end: float = 0.0
    fade_out: bool = True
    marker: bool = False
    partial_head: bool = False
    partial_tail: bool = False
    notes: list[str] = field(default_factory=list)
    translation: str = "bridges"   # key of TRANSLATIONS the English comes from
    quality_notes: list[str] = field(default_factory=list)   # recorded findings, never a hold
    # (start, end) seconds of the stretch between gaps the card belongs to; None: the whole clip
    segment: tuple[float, float] | None = None

    @property
    def english_notes(self) -> list[str]:   # earlier name of quality_notes
        return self.quality_notes


def _forward(prev: dict, word: dict) -> bool:
    if word["key"] == prev["key"]:
        return word["word"] == prev["word"] + 1
    s, a = map(int, prev["key"].split(":"))
    s2, a2 = map(int, word["key"].split(":"))
    return s2 == s and a2 == a + 1 and word["word"] == 0 and prev["word"] == len(verses()[prev["key"]]["words"]) - 1


def runs(words: list[dict], after_amin: frozenset = frozenset()) -> tuple[list[list[dict]], list[str]]:
    """Forward runs of ayah words, and a message for each skip ahead over unrecited words.
    `after_amin`: ids of ayah words said right after Āmīn. In a prayer, al-Fatiha's
    last word, Āmīn, then the first word of any ayah is no skip."""
    out, skips = _runs(words, after_amin)
    return out, [m for m, _ in skips]


def _runs(words: list[dict], after_amin: frozenset) -> tuple[list[list[dict]], list[tuple[str, dict]]]:
    out, issues = [], []
    for w in words:
        if out and _forward(out[-1][-1], w):
            out[-1].append(w)
            continue
        if out:
            prev = out[-1][-1]
            order = lambda x: (tuple(map(int, x["key"].split(":"))), x["word"])
            prayer = id(w) in after_amin and w["word"] == 0 and prev["key"] == "1:7" \
                and prev["word"] == len(verses()["1:7"]["words"]) - 1
            if order(w) > order(prev) and not prayer:
                issues.append((f"unrecited canonical words between {prev['key']}:{prev['word']} and "
                               f"{w['key']}:{w['word']}", w))
        out.append([w])
    return out, issues


def chunk_piece(piece: list[dict], key: str, tails: list[float], next_onset: float | None) -> list[tuple[int, int]]:
    """Choose card boundaries inside one ayah piece of a run (indices into piece)."""
    layout = style()["layout"]
    min_read = layout.get("minimum_readable_seconds", 1.4)
    soft_max = layout.get("soft_max_chunk_seconds", 8.0)
    verse = verses()[key]
    arabic_words = [w["arabic"] for w in verse["words"]]
    english = verse_english(key)
    n = len(piece)
    onsets = [w["start"] for w in piece] + [next_onset if next_onset is not None else tails[-1]]
    best = [0.0] + [float("inf")] * n
    back = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            a, b = piece[i]["word"], piece[j - 1]["word"]
            ar = arabic_words[a:b + 1]
            ends_ayah = b == len(arabic_words) - 1
            if not arabic_fits(ar, int(key.split(":")[1]) if ends_ayah else None) and j - i > 1:
                break  # longer spans only get wider
            cost = CARD_COST
            if english is not None:
                head, tail = i == 0, j == n      # the piece's own ends are clip edges
                ea = 0 if a == 0 else edge_cut(key, a, "start" if head else None)
                eb = len(english.spans) if b == len(arabic_words) - 1 else \
                    edge_cut(key, b + 1, "stop" if tail else None)
                if not english.piece(ea, eb).split():
                    continue  # its meaning is expressed with a neighbour: never a card without English
                en_lines = lines_needed(english_for(key, a, b, head, tail).split(), "english")
                if en_lines > line_budget("english")[1] and j - i > 1:
                    continue
                cost += EXTRA_LINE * max(0, en_lines - layout.get("preferred_english_lines", 1))
            dur = onsets[j] - onsets[i]
            if dur < min_read:
                cost += SHORT_CARD * (min_read - dur)
            # shown from (its first onset - lead), clamped at the clip start, until
            # (the next card's onset - lead): see time_cards
            if onsets[j] - max(onsets[i], _lead()) < MIN_VISIBLE:
                cost += FLASH_CARD
            if dur > soft_max:
                cost += LONG_CARD * (dur - soft_max)
            if j < n:  # internal boundary after piece[j-1]
                pause = max(0.0, piece[j]["start"] - tails[j - 1])
                cost -= PAUSE_BONUS * min(1.0, pause)
                if any(c in WAQF for c in arabic_words[b]):
                    cost -= WAQF_BONUS
                if english is not None:
                    _, cross = english.cut(b + 1)
                    cost += ENGLISH_CROSS * cross + ENGLISH_GAP * min(4, english.ambiguity(b + 1))
                    c = english.cut(b + 1)[0]
                    if 0 < c < len(english.spans):
                        between = english.text[english.spans[c - 1][1]:english.spans[c][0]]
                        cost -= ENGLISH_PUNCT if re.search(r"[,;:.!?]", between) else 0.0
            if best[i] + cost < best[j]:
                best[j], back[j] = best[i] + cost, i
    cuts, j = [], n
    while j > 0:
        cuts.append((back[j], j))
        j = back[j]
    return cuts[::-1]


def edge_trim(key: str, k: int, edge: str) -> frozenset:
    """Unowned English that belongs to the unheard side of a clip edge before word k
    (`edge` as in `VerseEnglish.cut`): a word that the gloss of the unheard word at
    the edge has and the heard one's has not (20:114 from «ٱللَّهُ»: "above all" is the
    unheard «فَتَعَـٰلَى» "So high (above all)", "is" is «(is) Allah»'s); and a negation
    whose every Arabic unit, by the ordered pairing of `VerseEnglish.negation_unheard`,
    is unheard (87:13 from «يَحْيَىٰ» drops the "nor" of the unheard «وَلَا»; 2:262 from
    «وَلَا» keeps "nor shall they grieve"). Other unowned English may be the heard
    words' meaning ("have denied" of «كَفَرُوا۟» in 2:6) and stays."""
    english, words = verse_english(key), verses()[key]["words"]
    glosses = [_gloss(w) for w in words]
    unheard_side = (lambda w: w < k) if edge == "start" else (lambda w: w >= k)
    gloss_words = lambda j: {_family(x) for x in TOKEN.findall(glosses[j].lower())} if 0 <= j < len(words) else set()
    near_unheard, near_heard = (k - 1, k) if edge == "start" else (k, k - 1)
    units = []
    for i, g in enumerate(glosses):
        if units and units[-1][0] == g:
            units[-1][1].append(i)
        else:
            units.append((g, [i]))
    arabic = [ws for g, ws in units for x in TOKEN.findall(g.lower()) if _family(x) == "not"]
    neg = [u for u in range(len(english.spans)) if _family(english.token(u)) == "not"]
    owned = {t for t, _ in english.raw}
    trim = set()
    for u in range(len(english.spans)):
        if u in owned:
            continue
        w = _family(english.token(u))
        if w == "not":
            window = english.negation_window(neg.index(u), u, arabic, len(neg))
            if window and all(unheard_side(x) for ws in window for x in ws):
                trim.add(u)
        elif w in gloss_words(near_unheard) and w not in gloss_words(near_heard):
            trim.add(u)
    # When the unheard word at the edge owns no English, a word of its gloss that no
    # gloss on the heard side has locates its English: the unowned English between the
    # cut and that word goes with it, up to a word of the heard edge word's gloss, a
    # negation or a quantifier. 23:103 from «خَسِرُوٓا۟» drops "are the ones who" of the
    # unheard «ٱلَّذِينَ» "they [who]", 23:35 from «مُّخْرَجُونَ» the "you" of «أَنَّكُم».
    step = -1 if edge == "start" else 1
    silent = 0 <= near_unheard < len(words) and near_unheard not in {o for _, o in english.raw}
    for u in sorted(trim, reverse=step == 1) if silent else []:
        if not _locates(key, u, k, edge):
            continue
        v = u + step
        while 0 <= v < len(english.spans) and v not in owned and v not in trim and \
                _family(english.token(v)) not in gloss_words(near_heard) | {"not"} | QUANTIFIER:
            trim.add(v)
            v += step
    return frozenset(trim)


def _locates(key: str, u: int, k: int, edge: str) -> bool:
    """English token u locates the unheard edge word's English (see `edge_trim`): it is
    a word of that word's gloss that no gloss on the heard side has, and the heard
    English follows it directly (past unowned words of the heard edge word's gloss).
    21:90 from «خَـٰشِعِينَ» ends "reverent towards Us": "Us" of the unheard «لَنَا» comes
    after the heard English, so it locates nothing."""
    english, words = verse_english(key), verses()[key]["words"]
    gloss_words = lambda j: {_family(x) for x in TOKEN.findall(_gloss(words[j]).lower())} if 0 <= j < len(words) else set()
    near_unheard, near_heard = (k - 1, k) if edge == "start" else (k, k - 1)
    heard_side = range(k, len(words)) if edge == "start" else range(0, k)
    if _family(english.token(u)) not in gloss_words(near_unheard) - set().union(*map(gloss_words, heard_side)):
        return False
    owner_of, step = dict(english.raw), 1 if edge == "start" else -1
    v = u + step
    while 0 <= v < len(english.spans) and v not in owner_of and _family(english.token(v)) in gloss_words(near_heard):
        v += step
    return 0 <= v < len(english.spans) and owner_of.get(v, -1) in heard_side


def edge_cut(key: str, k: int, edge: str | None) -> int:
    english = verse_english(key)
    return english.cut(k, edge, edge_trim(key, k, edge) if edge else frozenset())[0]


def english_for(key: str, a: int, b: int, head_edge: bool = False, tail_edge: bool = False) -> str:
    """English for canonical words a..b (inclusive) of verse `key`. A head or tail
    edge is a clip edge (the word before a, or after b, is not heard there): see
    `VerseEnglish.cut`."""
    english = verse_english(key)
    if english is None:
        return ""
    n_ar = len(verses()[key]["words"])
    ea = 0 if a == 0 else edge_cut(key, a, "start" if head_edge else None)
    eb = len(english.spans) if b == n_ar - 1 else edge_cut(key, b + 1, "stop" if tail_edge else None)
    text = english.piece(ea, eb)
    if text and b < n_ar - 1 and not re.search(r'[.!?…]"?$', text):
        text = text.rstrip(",;:—–- ") + "…"
    return text


def build_cards(words: list[dict], env: np.ndarray, voice: np.ndarray | None, duration: float,
                clip_starts_mid: bool = True, gaps: list[tuple[float, float]] | None = None
                ) -> tuple[list[Card], list[str]]:
    """Cards for aligned words, and the issues that hold the clip.

    `gaps`: (start, end) seconds left untitled, where the engine cut out a reciter's
    mistake (a stray into another verse, a false start); `words` excludes what was cut.
    A gap is a clip edge on both sides: no card is shown in it, the card before it is
    held through its acoustic tail and fades out before it, the card after it fades
    in on its own speech start; a partial ayah there is an explicit partial tail or
    head without an ayah marker, and the English is cut there as at a clip edge.
    Skipping ahead over unrecited words is a quality note, never an issue: what was
    said is shown (owner, 2026-12-15).

    English at a clip edge never holds a real recitation (owner, 2026-12-15): per verse,
    1. Bridges, when it can be cut honestly at every clip edge (`edge_leak`) and every
       card has English of its own;
    2. else Saheeh International, when it can, for all of that verse's cards (one verse
       never mixes two translations);
    3. else Bridges as it is: at the edge, English that includes unrecited meaning, and
       for a card with no English of its own the nearest Bridges span (`_nearest_english`).
    Steps 2 and 3 are recorded in `Card.quality_notes`, never as issues. A verse with no
    English at all still holds (`check`: "no English for the canonical words")."""
    merged_gaps: list[tuple[float, float]] = []
    for g0, g1 in sorted((max(0.0, a), min(duration, b)) for a, b in gaps or [] if b > a):
        if merged_gaps and g0 <= merged_gaps[-1][1]:
            merged_gaps[-1] = (merged_gaps[-1][0], max(merged_gaps[-1][1], g1))
        else:
            merged_gaps.append((g0, g1))
    gaps = merged_gaps
    build = lambda: _build_cards(words, env, voice, duration, clip_starts_mid, gaps)
    cards, issues, leaks = build()
    has_english = lambda key, source="bridges": verse_english(key, source) is not None
    unfit = lambda cs, ls: {key for key, _, _ in ls} | \
        {c.key for c in cs if not is_formula(c.key) and not c.english and has_english(c.key)}
    need = unfit(cards, leaks)
    sahih = set()
    if need:
        candidates = {key for key in need if has_english(key, "sahih")}
        with english_source(dict.fromkeys(candidates, "sahih")):
            alt, _, alt_leaks = build()
        # each verse's cards and edges depend only on that verse's translation
        sahih = candidates - unfit(alt, alt_leaks)
        if sahih:
            with english_source(dict.fromkeys(sahih, "sahih")):
                cards, issues, leaks = build()
    for c in cards:
        if c.key in sahih:
            c.translation = "sahih"
    for key in sorted(sahih):   # noted once, on the verse's first card
        next(c for c in cards if c.key == key).quality_notes.append(
            f"{key}: English from {TRANSLATION_NAMES['sahih']}: {TRANSLATION_NAMES['bridges']} cannot be cut "
            f"honestly at the clip edge")
    for key, message, card in leaks:   # a merged repeat's note goes to its verse's first card
        (card if any(card is c for c in cards) else next(c for c in cards if c.key == key)).quality_notes.append(message)
    for c in cards:
        if not is_formula(c.key) and not c.english and has_english(c.key):
            c.english, (a, b) = _nearest_english(c.key, c.first, c.last)
            c.quality_notes.append(f"{c.key}:{c.first}-{c.last}: no English of its own; shows the English "
                                   f"of words {a}-{b}")
    return cards, issues


def _nearest_english(key: str, first: int, last: int) -> tuple[str, tuple[int, int]]:
    """The English of the smallest widening of words first..last that has some, and that
    word range. Ties prefer the following words: English often moves a word later
    (4:75 «ٱلظَّالِمِ» alone: "unjust" sits in "whose people are unjust", after «أَهْلُهَا»)."""
    n = len(verses()[key]["words"])
    for width in range(1, n):
        for left in range(width + 1):
            a, b = first - left, last + width - left
            if 0 <= a and b < n:
                text = english_for(key, a, b)
                if text:
                    return text, (a, b)
    return english_for(key, 0, n - 1), (0, n - 1)


def _segments(gaps: list[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    """The stretches of the clip between gaps."""
    bounds = [0.0] + [x for g in gaps for x in g] + [duration]
    return [(bounds[i], bounds[i + 1]) for i in range(0, len(bounds), 2)]


def _build_cards(words: list[dict], env: np.ndarray, voice: np.ndarray | None, duration: float,
                 clip_starts_mid: bool, gaps: list[tuple[float, float]] = ()
                 ) -> tuple[list[Card], list[str], list[tuple[str, str, Card]]]:
    from tails import tail_end
    segments = _segments(list(gaps), duration)
    segment_of = lambda t: next((sg for sg in reversed(segments) if sg[0] <= t), segments[0])
    # a word's acoustic tail ends at the next word's onset, or at a gap before it
    onsets_after = {id(w): min([words[i + 1]["start"] if i + 1 < len(words) else duration] +
                               [g0 for g0, _ in gaps if w["start"] < g0])
                    for i, w in enumerate(words)}
    formula_words = [w for w in words if is_formula(w["key"])]
    after_amin = frozenset(id(y) for x, y in zip(words, words[1:]) if x["key"] == "formula:amin" and not is_formula(y["key"]))
    words = [w for w in words if not is_formula(w["key"])]
    run_list, skips = _runs(words, after_amin)
    if gaps:   # a gap ends a run: the cards on either side meet clip edges there
        run_list = [part for run in run_list for part in _split(run, lambda w: segment_of(w["start"]))]
    issues: list[str] = []
    leaks: list[tuple[str, str, Card]] = []   # (verse key, message, edge card)
    cards: list[Card] = formula_cards(formula_words, env, voice, onsets_after)
    seen: set[tuple[str, int]] = set()
    for run in run_list:
        pieces: list[list[dict]] = []
        for w in run:
            if pieces and pieces[-1][-1]["key"] == w["key"]:
                pieces[-1].append(w)
            else:
                pieces.append([w])
        for p_index, piece in enumerate(pieces):
            tails = [tail_end(env, w["end"], onsets_after[id(w)], voice=voice) for w in piece]
            nxt = onsets_after[id(piece[-1])]
            for i, j in chunk_piece(piece, piece[0]["key"], tails, nxt if nxt < duration else None):
                ws = piece[i:j]
                key, a, b = ws[0]["key"], ws[0]["word"], ws[-1]["word"]
                verse = verses()[key]
                n_ar = len(verse["words"])
                card = Card(key=key, first=a, last=b, words=ws,
                            arabic=" ".join(w["arabic"] for w in verse["words"][a:b + 1]),
                            english=english_for(key, a, b, i == 0, j == len(piece)),
                            repeat=any((w["key"], w["word"]) in seen for w in ws))
                seen |= {(w["key"], w["word"]) for w in ws}
                card.speech_start, card.speech_end = ws[0]["start"], tails[j - 1]
                segment = segment_of(ws[0]["start"])
                first_in_segment = not any(not is_formula(x.key) and segment_of(x.speech_start) == segment
                                           for x in cards)
                card.partial_head = (a > 0 and first_in_segment and (clip_starts_mid or segment != segments[0])) \
                    or any(w.get("cut") == "head" for w in ws)
                # A word the clip cut leaves its ayah incomplete: no ayah marker.
                card.partial_tail = b < n_ar - 1 or any(w.get("cut") == "tail" or w.get("begun") for w in ws)
                card.marker = b == n_ar - 1
                cards.append(card)
    # A final card whose ayah is incomplete because the clip ends: explicit partial
    # tail, held through the last audible sound, never an ayah marker.
    for c in cards:
        if c.partial_tail:
            c.marker = False
    # Where the clip stops (or starts) inside an ayah, the English must stop with
    # the Arabic: no English owned by an unheard word may be shown (32:29 "belief"
    # without إِيمَـٰنُهُمْ), and an unheard word next to the cut must own some
    # English, otherwise its meaning may be absorbed into the shown side (10:49
    # "except as Allah wills" ending at شَآءَ). Where it cannot, the edge is reported
    # in `leaks` and `build_cards` decides what to show.
    for c in cards:
        if is_formula(c.key):
            continue
        if verse_english(c.key) is None:
            continue
        n_words = len(verses()[c.key]["words"])
        # a gap is a clip edge: only the cards between the same gaps count
        order = sorted((x for x in cards if segment_of(x.speech_start) == segment_of(c.speech_start)),
                       key=lambda x: x.speech_start)
        i = next(j for j, x in enumerate(order) if x is c)
        # A true clip edge: the next word is never shown later in the clip (or the
        # previous word never earlier). Inside a restart the English may run a
        # moment ahead of the Arabic it is about to repeat; that word is still said.
        if c.last < n_words - 1 and not any(o.key == c.key and o.first <= c.last + 1 <= o.last
                                            for o in order[i + 1:]):
            # only the words of this ayah heard in the clip and the English shown for them count
            a0 = min(o.first for o in order[:i + 1] if o.key == c.key)
            if edge_leak(c.key, a0, c.last, "stop"):
                leaks.append((c.key, f"{c.key}: the English at the audible end (word {c.last}) includes "
                                     f"the meaning of unheard words", c))
            elif gaps and i == len(order)-1 and segment_of(c.speech_start)[1] < duration:
                # A crossing can also lose the final *spoken* word. Prefer
                # the alternate translation if it preserves its content.
                en = verse_english(c.key)
                owned = [t for t, w in en.raw if w == c.last and en.token(t) not in FUNCTION]
                if owned and min(owned) >= edge_cut(c.key, c.last+1, "stop"):
                    leaks.append((c.key, f"{c.key}: English cut drops word {c.last} before a gap", c))
        if c.first > 0 and not any(o.key == c.key and o.first <= c.first - 1 <= o.last for o in order[:i]):
            b0 = max(o.last for o in order[i:] if o.key == c.key)
            if edge_leak(c.key, c.first, b0, "start"):
                leaks.append((c.key, f"{c.key}: the English at the audible start (word {c.first}) includes "
                                     f"the meaning of unheard words", c))
    cards.sort(key=lambda c: c.speech_start)
    if gaps:
        for c in cards:
            c.segment = segment_of(c.speech_start)
    if style()["layout"].get("repeat_mode", "reshow") == "hold":
        # Human-edited accounts often keep the card up while the reciter repeats
        # part of it: a repeat fully inside the previous card extends that card.
        merged: list[Card] = []
        for c in cards:
            prev = merged[-1] if merged else None
            if c.repeat and prev and prev.key == c.key and prev.first <= c.first and c.last <= prev.last \
                    and prev.segment == c.segment:
                prev.speech_end = max(prev.speech_end, c.speech_end)
                prev.words = prev.words + c.words
                prev.notes.append(f"held through repeat of words {c.first}-{c.last}")
                continue
            merged.append(c)
        cards = merged
    for message, w in skips:   # skipped ahead (or a gap removed words): shown as said, noted
        next(c for c in cards if any(x is w for x in c.words)).quality_notes.append(message)
    return cards, issues, leaks


def _split(items: list, key) -> list[list]:
    """Consecutive items with the same key(item)."""
    out: list[list] = []
    for x in items:
        if out and key(out[-1][-1]) == key(x):
            out[-1].append(x)
        else:
            out.append([x])
    return out


def formula_cards(words: list[dict], env: np.ndarray, voice, onsets_after: dict) -> list[Card]:
    """One card per spoken formula; split in two at the most even word boundary
    when its English needs more than the preferred number of lines."""
    from tails import tail_end
    groups: list[list[dict]] = []
    for w in words:
        if groups and groups[-1][-1]["key"] == w["key"] and w["word"] == groups[-1][-1]["word"] + 1:
            groups[-1].append(w)
        else:
            groups.append([w])
    preferred = style()["layout"].get("preferred_english_lines", 1)
    cards = []
    for g in groups:
        arabic, english = FORMULAS[g[0]["key"]]
        pieces = [g]
        if len(g) > 1 and lines_needed(" ".join(english[w["word"]] for w in g).split(), "english") > preferred:
            k = min(range(1, len(g)), key=lambda k: abs(len(" ".join(english[w["word"]] for w in g[:k]))
                                                       - len(" ".join(english[w["word"]] for w in g[k:]))))
            pieces = [g[:k], g[k:]]
        for ws in pieces:
            a, b = ws[0]["word"], ws[-1]["word"]
            card = Card(key=ws[0]["key"], first=a, last=b, words=ws, arabic=" ".join(arabic[a:b + 1]),
                        english=" ".join(english[a:b + 1]), repeat=False)
            card.speech_start = ws[0]["start"]
            card.speech_end = tail_end(env, ws[-1]["end"], onsets_after[id(ws[-1])], voice=voice)
            card.notes.append("fixed formula, not an ayah")
            cards.append(card)
    return cards


def _lead() -> float:
    """The fade-in completes by the first onset: the card is fully visible for all speech."""
    return max(LEAD, style()["transition"].get("fade_in_ms", 250) / 1000)


def time_cards(cards: list[Card], duration: float) -> None:
    fade_out = style()["transition"].get("fade_out_ms", 250) / 1000
    lead = _lead()
    for i, c in enumerate(cards):
        # a card stays inside its stretch between gaps, as inside the clip
        lo, hi = c.segment or (0.0, duration)
        prev_end = cards[i - 1].end if i else 0.0
        c.start = max(prev_end, c.speech_start - lead, lo)
        nxt = cards[i + 1].speech_start if i + 1 < len(cards) else None
        if c.segment is not None and nxt is not None and nxt >= hi:
            nxt = None   # the next card is after a gap: this one ends as at the clip end
        visible_until = c.speech_end + TAIL_MARGIN
        if nxt is not None and nxt - c.speech_end <= HOLD_GAP:
            c.end = max(c.start + 0.05, nxt - lead)   # held into the next card
            # fade out before the next card only when the fade fits after the tail
            c.fade_out = c.end - visible_until >= fade_out - 1e-6
        else:
            limit = (nxt - lead) if nxt is not None else hi
            c.end = min(limit, visible_until + fade_out)
            c.fade_out = c.end - visible_until >= fade_out - 1e-6
        c.end = max(c.end, min(hi, c.speech_end))


# --------------------------------------------------------------------------- ASS

def _ts(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def marker_ass(ayah: int) -> str:
    st = style()
    m = st.get("ayah_marker", {})
    if not m.get("enabled"):
        return ""
    base, maximum = int(m["pua_base"], 16), int(m["pua_max"], 16)
    restore = f"{{\\fn{st['arabic']['font']}\\fs{st['arabic']['font_size']}}}"
    cp = base + ayah - 1
    optical = m.get("optical_normalization", {})
    height = next((r["height_units"] for r in optical.get("glyph_height_ranges", []) if r["from"] <= ayah <= r["to"]),
                  optical.get("reference_glyph_height_units", 1000))
    if m.get("target_visible_height_of_font"):     # marker ink as tall as the Arabic text it ends
        visible = m["target_visible_height_of_font"] * st["arabic"]["font_size"]
    else:
        visible = m.get("target_visible_height_pixels")
    size = max(8, round(visible * 1000 / height)) if visible else max(8, round(st["arabic"]["font_size"] * m["scale"]))
    if cp <= maximum:
        return f"{{\\fn{m['font']}\\fs{size}}}{chr(cp)}{restore}"
    fb = m["unicode_fallback"]
    numeral = "".join(chr(0x660 + int(d)) for d in str(ayah))
    return f"{{\\fn{fb['font']}\\fs{fb['font_size']}}}۝{numeral}{restore}"


def arabic_ass(card: Card) -> str:
    st = style()
    br = st.get("ornate_brackets", {})
    marker = marker_ass(int(card.key.split(":")[1])) if card.marker else ""
    body = [x for x in (marker, f"‫{card.arabic.replace('{', '').replace('}', '')}‬") if x]
    parts = ([br["close"]] if br.get("enabled") else []) + body + ([br["open"]] if br.get("enabled") else [])
    return "‪" + " ".join(parts) + "‬"


def card_margins(card: Card) -> tuple[int, int, int]:
    """Vertical margins (Arabic, English) and the English alignment for one card.

    With `layout.block_center` the Arabic line and its English are placed as one
    block centred at that fraction of the frame height, whatever the number of
    English lines (libass draws a line `font_size` pixels tall). Without it the
    style's own bottom-anchored margins apply (v1 lower band)."""
    st = style()
    ar, en, layout = st["arabic"], st["english"], st["layout"]
    n_en = max(1, lines_needed(card.english.split(), "english"))
    if "block_center" not in layout:
        single = ar.get("single_line_english_margin_vertical")
        return (single if single and n_en <= 1 else 0), 0, 2
    gap = layout.get("line_gap", 0)
    block = ar["font_size"] + gap + n_en * en["font_size"]
    top = st["resolution"]["height"] * layout["block_center"] - block / 2
    return int(round(top)), int(round(top + ar["font_size"] + gap)), 8


def to_ass(cards: list[Card]) -> str:
    st = style()
    ar, en = st["arabic"], st["english"]
    fade_in = int(st["transition"].get("fade_in_ms", 250))
    fade_out = int(st["transition"].get("fade_out_ms", 250))
    cross = int(st["transition"].get("cross_fade_ms", 200))
    lines = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {st['resolution']['width']}",
             f"PlayResY: {st['resolution']['height']}", "WrapStyle: 1", "ScaledBorderAndShadow: yes",
             "YCbCr Matrix: TV.709", "", "[V4+ Styles]",
             "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
             "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
             "MarginR, MarginV, Encoding"]
    for name, s in (("Arabic", ar), ("English", en)):
        lines.append(f"Style: {name},{s['font']},{s['font_size']},&H00FFFFFF,&H00FFFFFF,"
                     f"{s.get('outline_colour', '&H00000000')},{s.get('back_colour', '&H80000000')},"
                     f"{-1 if s.get('bold') else 0},0,0,0,100,100,0,0,1,{s['outline']},{s['shadow']},"
                     f"{s['alignment']},{s['margin_left']},{s['margin_right']},{s.get('margin_vertical', 0)},1")
    lines += ["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    blur = {k: (f"\\blur{st[k]['blur']}" if st[k].get("blur") else "") for k in ("arabic", "english")}
    def fade_in_of(c: Card) -> int:
        """The fade ends by the first onset where the previous tail leaves room. In continuous
        recitation there is none: it then starts at the hand-over and takes `cross` ms."""
        # ASS timestamps are centiseconds
        lead_ms = max(0, round(c.speech_start * 1000) - round(c.start * 100) * 10)
        ms = min(fade_in, lead_ms)
        # at 0 the picture itself fades in from black (video_edges), title included
        return max(ms, cross) if c.start > 0.005 else ms

    for i, c in enumerate(cards):
        dur = int(round((c.end - c.start) * 1000))
        nxt = cards[i + 1] if i + 1 < len(cards) else None
        end = c.end
        if nxt is not None and 0 <= nxt.start - c.end < 0.02:
            # Every hand-over looks the same: this title is whole until its card ends (after its
            # acoustic tail), then the two cross-fade.
            out_start, stop = dur, dur + fade_in_of(nxt)
            end = c.start + stop / 1000
        else:
            out_start, stop = (dur - fade_out if c.fade_out else dur), dur
        fade = f"\\fade(255,0,255,0,{min(fade_in_of(c), dur)},{max(0, out_start)},{stop})"
        layer = 2 * (i % 2)      # cross-fading titles share a place: on one layer libass would push them apart
        ar_margin, en_margin, en_align = card_margins(c)
        lines.append(f"Dialogue: {layer + 1},{_ts(c.start)},{_ts(end)},Arabic,,0,0,{ar_margin},,"
                     f"{{\\q1{blur['arabic']}{fade}}}{arabic_ass(c)}")
        english = "\\N".join(balanced_lines(c.english.replace("{", "").replace("}", "")))
        lines.append(f"Dialogue: {layer},{_ts(c.start)},{_ts(end)},English,,0,0,{en_margin},,"
                     f"{{\\q1\\an{en_align}{blur['english']}{fade}}}{english}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- quality

def check(cards: list[Card], duration: float, issues: list[str]) -> list[str]:
    problems = list(issues)
    layout = style()["layout"]
    for i, c in enumerate(cards):
        tag = f"card {i + 1} ({c.key}:{c.first}-{c.last})"
        if not c.english:
            problems.append(f"{tag}: no English for the canonical words")
        if c.end <= c.start:
            problems.append(f"{tag}: non-positive duration")
        if i and c.start < cards[i - 1].end - 1e-6:
            problems.append(f"{tag}: overlaps the previous card")
        if c.end < c.speech_end - 1e-6 and c.end < duration - 1e-3:
            problems.append(f"{tag}: ends before its acoustic tail")
        if not arabic_fits(c.arabic.split(), int(c.key.split(":")[1]) if c.marker else None):
            problems.append(f"{tag}: Arabic exceeds the line budget")
        if lines_needed(c.english.split(), "english") > line_budget("english")[1]:
            problems.append(f"{tag}: English exceeds the line budget")
        if c.end - c.start < MIN_VISIBLE:
            problems.append(f"{tag}: visible for under {MIN_VISIBLE} s")
        if c.segment is not None and (c.start < c.segment[0] - 1e-6 or c.end > c.segment[1] + 1e-6):
            problems.append(f"{tag}: shown inside an untitled gap")
    if any(c.end > duration + 0.05 for c in cards):
        problems.append("a card outlives the audio")
    _ = layout
    return problems
