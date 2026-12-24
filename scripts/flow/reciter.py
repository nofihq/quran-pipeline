"""Who is reciting: from the post's own text first, then by voice.

Order: a verified one-reciter account > the post's caption > the voice compared with
recitations their own posts named (voice.py) > the post's comments, which are rationed.
Nothing found means the video is posted without a reciter name; it never holds.

False positives are worse than a missing name, so:
- a catalog name counts only as a whole phrase; a lone first name ("Abdullah",
  "Rayan") never counts, only multi-word names or a surname unique to one reciter;
- a caption name outside the catalog counts only in the structured form
  "Surah <name> <s>:<a>-<b> | <Reciter>", and only when its surah and ayahs agree
  with what the engine heard;
- comments vote: questions do not count, each commenter counts once, and a name
  needs two commenters with no rival named (or the uploader saying it).
Surah and ayah IDs always come from the audio; the caption only corroborates.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from functools import lru_cache

import numpy as np

import db

CATALOG = db.ROOT / "config" / "reciter_catalog.json"
LEARNED = db.DATA / "learned_reciters.json"
SURAHS = db.ROOT / "config" / "surahs.json"
COMMON_FIRST = {"abdullah", "abdul", "abd", "muhammad", "muhammed", "mohamed", "mohammed", "ahmed", "ahmad",
                "omar", "umar", "ibrahim", "yasser", "youssef", "yousef", "yusuf", "khalid", "saad", "saud",
                "mahdi", "rayan", "islam", "nasser", "mansoor", "hazza", "bandar", "haitham", "gaith", "faith",
                "abdulrahman", "rahman", "sheikh", "shaykh", "qari", "al"}
# One-word aliases that also name a prophet, an angel, a common word, tribe or surname,
# or something unrelated ("Mossad"): they never count alone.
AMBIGUOUS = {"mossad", "مسعد", "idris", "ادريس", "الامين", "mishary", "jibreel", "jebril", "akhdar", "shamim",
             "القرني", "البلوشي", "السالمي", "الجهني", "العجمي", "الدوسري", "abdulbasit", "عبدالباسط", "ayyub",
             "ايوب", "الكردي", "الغامدي"}
ARTICLES = {"al", "el", "ash", "as", "ad", "at", "ar", "an", "az", "adh", "ath", "ul", "us"}
AR_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")


def norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = AR_DIACRITICS.sub("", t)
    t = re.sub(r"[\'’‘`ʿʾ]", "", t)                   # Mu'aiqly = Muaiqly
    t = t.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"}))
    t = re.sub(r"[^\w\u0600-\u06ff]+", " ", t)
    # "Al-", "Ash-", "As-"... vary between writers of one name: they are left out on both sides.
    return " ".join(w for w in t.split() if w not in ARTICLES)


@lru_cache(maxsize=1)
def catalog() -> list[tuple[str, list[str]]]:
    data = json.loads(CATALOG.read_text(encoding="utf-8"))["reciters"]
    rows = [(r["name"], [r["name"], r.get("arabic_name") or "", *r.get("search_variations", [])]) for r in data]
    if LEARNED.exists():
        for name, aliases in json.loads(LEARNED.read_text(encoding="utf-8")).items():
            rows.append((name, [name, *aliases]))
    out = []
    owners: dict[str, set] = {}
    token_owners: dict[str, set] = {}
    for name, aliases in rows:
        for a in aliases:
            owners.setdefault(norm(a), set()).add(name)
            for w in norm(a).split():
                token_owners.setdefault(w, set()).add(name)
    for name, aliases in rows:
        keep = set()
        for a in aliases:
            n = norm(a)
            words = n.split()
            if not n or len(owners.get(n, ())) > 1:
                continue
            if len(words) == 1 and len(token_owners.get(words[0], ())) > 1:
                continue                 # a surname two reciters share (Shishani) names neither
            if len(words) == 1 and (words[0] in COMMON_FIRST or words[0] in AMBIGUOUS or len(words[0]) < 5):
                continue                 # a lone first name or a short token names nobody for sure
            keep.add(n)
        out.append((name, sorted(keep, key=len, reverse=True)))
    return out


def _tags(text: str) -> set[str]:
    """Hashtags written as one word: #ماهرالمعيقلي, #yasser_al_dosari1980 -> compact forms."""
    out = set()
    for tag in re.findall(r"#([^\s#]+)", text or ""):
        t = re.sub(r"\d+$", "", norm(tag.replace("_", " "))).replace(" ", "")
        if len(t) >= 6:
            out.add(t)
    return out


def find_names(text: str) -> set[str]:
    t = f" {norm((text or '').replace('_', ' '))} "
    tags = _tags(text)
    hits = set()
    for name, aliases in catalog():
        if any(f" {a} " in t for a in aliases):
            hits.add(name)
        elif any(len(a.split()) > 1 and a.replace(" ", "") in tags for a in aliases):
            hits.add(name)
    return hits


STRUCTURED = re.compile(r"surah?\s+[\w'’\- ]{2,30}?\s+(\d{1,3})\s*:\s*(\d{1,3})(?:\s*[-–]\s*(\d{1,3}))?\s*[|｜]\s*"
                        r"([^#|\n@]{3,60})", re.I)


# "Surah Ali Imran 1-6 / Rashid Al Arkani /": the surah by name, then the reciter field.
STRUCTURED_NAMED = re.compile(r"surah?\s+([A-Za-z'’\- ]{2,30}?)\s+(\d{1,3})(?:\s*[-–]\s*(\d{1,3}))?\s*[|｜/]\s*"
                              r"([^#|/\n@]{3,60})", re.I)
TITLES = re.compile(r"^(?:by|reciter\s*:?|recited by|sheikh|shaykh|imam|qari|الشيخ|القارئ|بصوت|الامام)\s+", re.I)
NOT_NAME = {"recitation", "beautiful", "quran", "quranic", "verse", "verses", "ayah", "ayat", "surah", "emotional",
            "calm", "voice", "part", "allah", "translation", "english", "arabic", "tilawah", "tilawat", "relaxing",
            "peaceful", "daily", "reminder", "reminders", "islamic", "islam", "muslim", "motivation", "video", "shorts",
            "reels", "full", "live", "new", "best", "most", "amazing", "powerful", "soothing", "healing", "sad", "dua",
            "juz", "amma", "nature", "sound", "sounds", "rain", "ocean", "waves", "studio", "version", "slowed",
            "laylat", "laylatul", "lailatul", "ashab", "yawm", "yaum", "ahl", "asma", "kursi", "jannah", "jannat", "jahannam",
            "qiyamah", "akhirah", "dunya", "sabr", "tawakkul", "rahmah", "story", "prophet", "companions", "people", "names",
            "reverb", "remix", "audio", "background", "asmr", "lofi", "edit", "edits", "clip",
            "hadith", "prayer", "salah", "taraweeh", "ramadan", "friday", "jummah", "mosque", "masjid", "makkah", "mecca",
            "madinah", "the", "this", "my", "your", "official", "channel", "page", "series", "day", "week", "morning",
            "peaceful", "subscribe", "follow", "like", "comment", "share", "listen", "heart", "sleep", "night",
            "تلاوة", "سورة", "قران", "القران", "ايه", "ايات", "الايات", "خاشعة", "جميلة", "مؤثرة", "تلاوه", "ترجمة"}


NOT_NAMES = {norm(w) for w in NOT_NAME}       # as the words of a caption are compared


def _compact(text: str) -> str:
    return norm(text).replace(" ", "")


def _name_field(field: str) -> str | None:
    """The text after the passage, if it can only be a person's name (never 'beautiful recitation')."""
    field = re.sub(r"\s+", " ", field).strip(" -–|.,:")
    while TITLES.match(field):
        field = TITLES.sub("", field, count=1).strip()
    words = field.split()
    if not 2 <= len(words) <= 5 or any(norm(w) in NOT_NAMES for w in words):
        return None
    latin = [w for w in words if re.match(r"[A-Za-z]", w)]
    if latin and len(latin) != len(words):
        return None                         # mixed scripts: not a clean name field
    if latin and not all(w[0].isupper() or w.lower() in ARTICLES for w in words):
        return None                         # names are written Title Case; prose is not
    if not latin and not all(re.fullmatch(r"[\u0600-\u06ff]+", w) for w in words):
        return None
    # "Nature Sounds" is Title Case too: a name has a part some known reciter has, or one only
    # names have. «الـ» is no such part, nor is "Al Ikhlas" a person.
    titles = {w for title in surah_names().values() for w in norm(title).split()}
    known = {w for name, aliases in catalog() for a in (name, *aliases) for w in norm(a).split() if len(w) > 2} - titles
    if not any(norm(w) in known for w in words) and (any(set(norm(w).split()) & titles for w in words) or not re.search(
            r"(?:^|\s)(?:abu|abo|abd\w*|ibn|bin|bint|عبد\S*|ابو|أبو|بن)\s|\S\s+(?:al|el|ad|an|ar|as|ash|at|az)[\s-]", field, re.I)):
        return None
    return field


def from_caption(caption: str, verses: list[str]) -> tuple[str | None, str]:
    """The reciter field of a structured caption first, then the plain text, then hashtags
    (captions often stuff other reciters' hashtags for reach)."""
    if not caption:
        return None, "no caption"
    if IMITATION.search(norm(re.sub(r"[#_]", " ", caption))):
        return None, IMITATED
    for m in NOT_BY.finditer(caption):         # "not Maher Al Muaiqly", "sounds like ...": names who it is not
        after = caption[m.end():]
        tag = "#" * after.startswith("#")      # "like #yasserdosari": a run-together name is only known as a tag
        if find_names(tag + " ".join(re.split(r"[|.,!()\n#]", after.lstrip("#@"))[0].split()[:6])):
            return None, "the caption denies or compares the name in it"
    for line in caption.splitlines():          # "Reciter X ❌ a boy of 12 ✅": the name is crossed out
        parts = CROSS.split(line)
        for left, right in zip(parts, parts[1:]):
            if find_names(" ".join(TICK.split(left)[-1].split()[-6:])) or find_names(" ".join(TICK.split(right)[0].split()[:6])):
                return None, "the caption denies or compares the name in it"
    heard = {tuple(map(int, v.split(":"))) for v in verses}
    found = None
    m = STRUCTURED.search(caption)
    if m:
        s, a, b = int(m[1]), int(m[2]), int(m[3] or m[2])
        found = (s, a, b, m[4])
    else:
        m = STRUCTURED_NAMED.search(caption)
        if m:
            wanted = _compact(m[1])
            s = next((n for n, title in surah_names().items() if _compact(title) == wanted), None)
            if s is not None:
                found = (s, int(m[2]), int(m[3] or m[2]), m[4])
    if found:
        s, a, b, raw = found
        agrees = any(hs == s and a <= ha <= b for hs, ha in heard)
        if not agrees:
            return None, f"caption passage {s}:{a}-{b} disagrees with the audio {verses[:1]}..{verses[-1:]}"
        names = find_names(raw)
        if len(names) == 1:
            return names.pop(), "caption reciter field (catalog name, passage agrees)"
        field = None if names else _name_field(raw)
        if field:
            near = close_catalog_name(field)
            if near:
                return near, "caption reciter field (close spelling of a catalog name, passage agrees)"
            learn(field)
            return field, "caption reciter field (passage agrees with audio)"
    plain = re.sub(r"#[^\s#]+", " ", caption)
    names = find_names(plain)
    if len(names) == 1:
        return names.pop(), "caption text (catalog name)"
    if len(names) > 1:
        return None, f"caption names several reciters: {sorted(names)}"
    names = find_names(" ".join(re.findall(r"#[^\s#]+", caption)))
    if len(names) == 1:
        return names.pop(), "caption hashtag (catalog name)"
    if len(names) > 1:
        return None, f"caption hashtags name several reciters: {sorted(names)}"
    return None, "caption names no reciter"


# "Imitation of Sheikh X" is by someone else, and nothing else in the post says who.
IMITATION = re.compile(r"\b(?:imitat\w*|impersonat\w*|mimic\w*|impression of|taklid\w*|taklit\w*|taqleed|meniru\w*)\b|"
                       # with what Arabic writes onto the word: and-, by-, for-, the-; his, hers; -an
                       r"(?:^|\s)[وف]?[بلك]?(?:ال|ل)?(?:تقليد|يقلد|مقلد|نقلد|اقلد|قلد|محاكاه|محاكاة|محاكات|يحاكي|محاكي)(?:ا|ه|ها|هم|ين|ون)?(?=\s|$)", re.I)


NOT_BY = re.compile(r"\b(?:not|isn['’]?t|unlike|similar to|like|as good as|better than|remind(?:s|ed|ing)? (?:me |us )?of|(?:style|way) of|"
                    r"inspired by|(?:student|son|daughter|fan|copy) of)\s+"
                    r"|(?:^|\s)(?:ليس|ليست|مو|مش|مب|يشبه|تشبه|شبيه|مثل|زي|باسلوب|بأسلوب|(?:على |ب)?طريق[ةه]|تلميذ|طالب|ابن|نجل)\s+", re.I)
IMITATED = "the caption says this is an imitation"


CROSS, TICK = re.compile(r"[❌🚫✖✗✘❎✕×⛔]"), re.compile(r"[|✅✔☑]")
LABEL = re.compile(r"\breciter\b|\brecited by\b|القار[ئىي]", re.I)
# ... as an entry of its own, or straight after the passage ("Surah An-Najm verse 24-26 reciter X").
BEFORE_LABEL = re.compile(r"(?:.* )?(?:surah|surat|sura|سوره) (.+?)(?: (?:verses?|ayah|ayat|ايه|الايه|\d+))*")


def labelled(caption: str, name: str) -> bool:
    """The caption says outright "Reciter: <name>", with nothing between the two: no comparison."""
    known = [a for n, aliases in catalog() if n == name for a in aliases]
    surahs = {norm(row.get(k) or "") for row in _surah_rows().values() for k in ("name_arabic", "name_english")}
    if CROSS.search(caption := caption or ""):
        return False
    for m in LABEL.finditer(caption):
        before = norm(re.split(r"[\n|｜/\[\](){}_:;•.🎙]", caption[:m.start()])[-1])
        passage = BEFORE_LABEL.fullmatch(before)
        if before and not (passage and passage[1] in surahs):
            continue
        rest = TITLES.sub("", norm(caption[m.end():m.end() + 80]))
        if any(rest == a or rest.startswith(a + " ") for a in known):
            return True
    return False


def close_catalog_name(field: str) -> str | None:
    """A catalog reciter whose full name is spelled almost the same (Sildinskiey ~ Sildinsky)."""
    target = norm(field)
    scores = {}
    for name, aliases in catalog():
        for a in aliases:
            if len(a.split()) >= 2:
                r = difflib.SequenceMatcher(None, target, a).ratio()
                scores[name] = max(scores.get(name, 0.0), r)
    best = sorted(scores.items(), key=lambda kv: -kv[1])[:2]
    if best and best[0][1] >= 0.88 and (len(best) == 1 or best[1][1] < best[0][1] - 0.06):
        return best[0][0]
    return None


def learn(name: str) -> None:
    data = json.loads(LEARNED.read_text(encoding="utf-8")) if LEARNED.exists() else {}
    if any(norm(name) == norm(k) for k in data) or find_names(name):
        return
    data[name] = []
    LEARNED.parent.mkdir(parents=True, exist_ok=True)
    tmp = LEARNED.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(LEARNED)
    catalog.cache_clear()


# A comment that compares, denies, guesses or asks doesn't say who is reciting.
HEDGE = re.compile(
    r"\b(?:not|isn'?t|isnt|no|never|like|likes|liked|similar|sounds?|reminds?|better|best|than|imitat\w*|copy|"
    r"style|maybe|perhaps|think|guess|wish|please|pls|plz|who|whose|which|vs|or|mimic\w*|impression|cover)\b"
    r"|(?:^|\s)(?:مو|مش|ليس|ليست|مب|ماهو|يشبه|تشبه|شبيه|زي|مثل|تقليد|يقلد|محاكاة|محاكاه|يحاكي|محاكي|بطريقة|بصوت يشبه|احسن|أحسن|افضل|أفضل|ابي|أبي|نبي|ياليت|"
    r"اظن|أظن|يمكن|ربما|مين|من هو|ولا)(?=\s|$)", re.I)


def from_comments(comments: list[dict]) -> tuple[str | None, str]:
    votes: dict[str, set] = {}
    uploader: set[str] = set()
    for c in comments:
        text = c.get("text") or ""
        if "?" in text or "؟" in text or HEDGE.search(norm(text)):
            continue
        names = find_names(text)
        if len(names) != 1:
            continue
        name = names.pop()
        votes.setdefault(name, set()).add(c.get("author") or text)
        if c.get("is_uploader"):
            uploader.add(name)
    if len(uploader) == 1:
        return uploader.pop(), "comments (uploader)"
    ranked = sorted(votes.items(), key=lambda kv: len(kv[1]), reverse=True)
    if not ranked:
        return None, f"no reciter named in {len(comments)} comments"
    top, n = ranked[0][0], len(ranked[0][1])
    rival = len(ranked[1][1]) if len(ranked) > 1 else 0
    if n >= 2 and rival == 0 or n >= 3 and n >= 3 * rival:
        return top, f"comments ({n} commenters{', rival ' + str(rival) if rival else ''})"
    return None, f"comments not decisive: {[(k, len(v)) for k, v in ranked[:3]]}"


# ---- comment provider (RapidAPI free plan, hard-capped here and by the provider) ----

def _env() -> dict:
    env = {}
    path = db.ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^([A-Z0-9_]+)=(.*)$", line.strip())
            if m:
                env[m[1]] = m[2].strip().strip("'\"")
    return env


def comments_budget_left(con) -> int:
    cap = db.config()["comments"]["monthly_cap"]
    row = con.execute("SELECT used FROM usage WHERE month=? AND provider='rapidapi-comments'",
                      (time.strftime("%Y-%m"),)).fetchone()
    return cap - (row["used"] if row else 0)


DEFERRED = "comment lookup deferred (today's share of the monthly budget is used)"


def comments_today_left(con) -> int:
    """The monthly cap spread over the month, so a backfill can't spend it in a day."""
    per_day = -(-db.config()["comments"]["monthly_cap"] // 30)
    row = con.execute("SELECT used FROM usage WHERE month=? AND provider='rapidapi-comments-day'",
                      (time.strftime("%Y-%m-%d"),)).fetchone()
    return min(per_day - (row[0] if row else 0), comments_budget_left(con))


def fetch_comments(con, url: str) -> list[dict]:
    """Up to 50 top comments, one request against the monthly cap; [] when the budget is gone.
    Each post's comments are kept on disk, so a post is never paid for twice."""
    cache = db.DATA / "comments" / (hashlib.sha1(url.encode()).hexdigest()[:20] + ".json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    if comments_budget_left(con) <= 0:
        return []
    env = _env()
    key, host = env.get("TIKTOK_RAPIDAPI_KEY"), env.get("TIKTOK_RAPIDAPI_HOST", "tiktok-scraper7.p.rapidapi.com")
    if not key:
        return []
    with db.tx(con):         # count before sending: a crash never under-counts
        con.execute("INSERT INTO usage VALUES(?, 'rapidapi-comments', 1) ON CONFLICT(month, provider) "
                    "DO UPDATE SET used=used+1", (time.strftime("%Y-%m"),))
        con.execute("INSERT INTO usage VALUES(?, 'rapidapi-comments-day', 1) ON CONFLICT(month, provider) "
                    "DO UPDATE SET used=used+1", (time.strftime("%Y-%m-%d"),))
    q = urllib.parse.urlencode({"url": url, "count": 50, "cursor": 0})
    req = urllib.request.Request(f"https://{host}/comment/list?{q}",
                                 headers={"x-rapidapi-key": key, "x-rapidapi-host": host})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            left = r.headers.get("X-RateLimit-Scraping-API-Remaining")
            data = json.load(r)
    except Exception as e:  # noqa: BLE001 - comments are optional evidence
        with db.tx(con):
            db.log(con, "reciter", f"comment fetch failed: {e}", "warn")
        return []
    if left is not None and int(left) <= 5:
        with db.tx(con):     # the provider's own count is lower than ours: stop for the month
            con.execute("UPDATE usage SET used=? WHERE month=? AND provider='rapidapi-comments'",
                        (db.config()["comments"]["monthly_cap"], time.strftime("%Y-%m")))
    uploader = (data.get("data") or {}).get("author_id")
    out = []
    for c in (data.get("data") or {}).get("comments") or []:
        user = c.get("user") or {}
        out.append({"text": c.get("text") or "", "author": user.get("unique_id") or user.get("id"),
                    "is_uploader": bool(uploader) and user.get("id") == uploader, "likes": c.get("digg_count")})
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache)
    return out


def from_library(audio_row, caption: str | None, by_voice=None, by_repost=None) -> tuple[str | None, str, bool]:
    """(name, why, settled) from the caption, other posts of the same recording and known voices.
    Not settled: comments may still name someone, or contradict the hashtag that is returned."""
    name, why = from_caption(caption or "", json.loads(audio_row["verses"]))
    if why == IMITATED:
        return None, why, True
    weak = bool(name) and "hashtag" in why     # a lone hashtag may be tagged on every post for reach
    # Whom the voice clearly contradicts is not named: a caption may compare in words no list has.
    doubt = lambda n: by_voice(audio_row, n, labelled(caption, n)) if by_voice else None  # noqa: E731
    if name and not weak:
        but = doubt(name)
        return (None, f"{why}, but {but}", True) if but else (name, why, True)
    same, same_why = by_repost(audio_row) if by_repost else (None, "")
    if same and not name:
        but = doubt(same)
        return (None, f"{why}; {same_why}, but {but}", True) if but else (same, f"{why}; {same_why}", True)
    heard, heard_why = by_voice(audio_row) if by_voice else (None, "")
    if heard and not name:
        return heard, f"{why}; {heard_why}", True
    said = {n for n in (same, heard) if n}
    if not (same and same == heard) and (but := doubt(name) if name else None):
        return None, f"{why}, but {but}", True
    if not said:
        return name, why, False
    whys = "; ".join(w for n, w in ((same, same_why), (heard, heard_why)) if n)
    if said == {name}:
        return name, f"{why}; {whys}", True
    if same and same == heard:                 # the caption of a repost and the voice, against a hashtag
        return same, f"{why}, but {whys}", True
    return None, f"{why}, but {whys}", True    # they contradict each other: no name is better than a wrong one


def resolve(con, audio_row, item_row, account_reciter: str | None,
            allow_comments: bool = True, by_voice=None, by_repost=None) -> tuple[str | None, str]:
    """(name, why). why == DEFERRED means: ask again on a later day, comments are rationed."""
    if account_reciter:
        return account_reciter, "verified account mapping"
    verses = json.loads(audio_row["verses"])
    name, why, settled = from_library(audio_row, item_row["caption"], by_voice, by_repost)
    if settled:
        return name, why
    weak = bool(name)
    cfg = db.config()["comments"]
    if not cfg["enabled"]:
        return (name, why + "; comments off") if weak else (None, why + "; comments off")
    if not allow_comments or comments_today_left(con) <= 0:
        if comments_budget_left(con) > 0:
            return None, DEFERRED
        return (name, why + "; comment budget used for the month") if weak else (None, why + "; comment budget used for the month")
    comments = fetch_comments(con, item_row["url"])
    if not comments:
        return (name, why + "; no comments read") if weak else (None, why + "; no comments read")
    said = find_names(" ".join(c.get("text", "") for c in comments))
    if weak:
        others = said - {name}
        if others:
            return None, f"{why}, but comments name {sorted(others)}"
        return name, why + "; comments name no other reciter"
    name, why2 = from_comments(comments)
    if name and by_voice and (but := by_voice(audio_row, name)):
        name, why2 = None, f"{why2} {name}, but {but}"
    return name, f"{why}; {why2}{surah_note(comments, verses)}"


def from_reposts(con, item_id: str, verses: list[str]) -> tuple[str | None, str]:
    """The reciter that other posts of the very same recording name in their captions."""
    import repost
    import sort
    posts = {r[0] for r in con.execute("SELECT item_id FROM items WHERE reason=?", (sort.SAME + item_id,))}
    for (raw,) in con.execute("SELECT prints FROM heard WHERE item_id=? AND kind='recitation'", (item_id,)).fetchall():
        twin = repost.find(con, np.frombuffer(raw, "<u4"), item_id, kinds=("recitation",))
        posts |= {twin[0]} if twin else set()
    names = {}
    for post in posts:
        row = con.execute("SELECT caption, handle FROM items WHERE item_id=?", (post,)).fetchone()
        name, why = from_caption(row["caption"] or "", verses) if row else (None, "")
        if name and "hashtag" not in why:
            names[name] = row["handle"]
    if len(names) != 1:
        return None, "reposts name no single reciter"
    (name, handle), = names.items()
    return name, f"caption of a repost by @{handle}"


def surah_note(comments: list[dict], verses: list[str]) -> str:
    """Comments already read for the reciter are also checked for the surah, at no extra
    lookup. The audio owns the passage: agreement is noted, a conflict is only flagged."""
    heard = {int(v.split(":")[0]) for v in verses}
    names = {}
    for n, row in _surah_rows().items():
        for title in (row.get("name_arabic"), row.get("name_english")):
            if title and norm(title):
                names[norm(title)] = n
    pattern = re.compile(r"(?:^| )(?:surah|surat|sura|soorah|سوره|بسوره)\s+(" +
                         "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")(?= |$)")
    votes: dict[int, set] = {}
    for c in comments:
        text = c.get("text") or ""
        if "?" in text or "؟" in text:
            continue
        for m in pattern.finditer(norm(text)):
            votes.setdefault(names[m[1]], set()).add(c.get("author") or text)
    named = {n: len(v) for n, v in votes.items() if len(v) >= 2}
    if not named:
        return ""
    if set(named) & heard:
        return "; comments agree on the surah"
    return f"; comments name surah {sorted(named)} but the audio is {sorted(heard)} (flag only; audio kept)"


@lru_cache(maxsize=1)
def _surah_rows() -> dict[int, dict]:
    data = json.loads(SURAHS.read_text(encoding="utf-8"))
    rows = data["surahs"] if isinstance(data, dict) and "surahs" in data else data
    return {int(r.get("number") or r.get("id") or r.get("surah")): r for r in rows}


@lru_cache(maxsize=1)
def surah_names() -> dict[int, str]:
    data = json.loads(SURAHS.read_text(encoding="utf-8"))
    rows = data["surahs"] if isinstance(data, dict) and "surahs" in data else data
    out = {}
    for r in rows:
        num = r.get("number") or r.get("id") or r.get("surah")
        out[int(num)] = r.get("name_english") or r.get("transliteration") or r.get("name") or str(num)
    return out
