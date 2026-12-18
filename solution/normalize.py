"""Text normalization, entity extraction, and multi-clause decomposition."""

from __future__ import annotations

import re

ERROR_CODE_RE = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z]{2,8})?-\d{3,4}\b")
VERSION_RE = re.compile(r"\b\d+\.\d+\.\d+\b")
TECH_IDENT_RE = re.compile(
    r"\b(?:HF-\d+\.\d+\.\d+-\d+|[A-Z][A-Z0-9_]{3,}|[a-z]+(?:-[a-z]+){1,3}-(?:worker|renderer|handler|spooler|refresher))\b"
)

HINGLISH_PHRASES: tuple[tuple[str, str], ...] = (
    ("ho raha hai", "happening"),
    ("ho raha", "happening"),
    ("ho rahi hai", "happening"),
    ("ho rahi", "happening"),
    ("nahi ho raha", "not working"),
    ("nahi aa raha", "missing not appearing"),
    ("nahi chal raha", "not working"),
    ("kaam nahi kar raha", "not working"),
    ("atka hua hai", "stuck blocked"),
    ("atka hua", "stuck blocked"),
    ("ruka hua", "stuck waiting"),
    ("band ho gaya", "stopped"),
    ("band hai", "stopped"),
    ("galat aa raha", "wrong"),
    ("galat hai", "wrong"),
    ("nahi mil raha", "missing cannot find"),
    ("bata dijiye", "please tell"),
    ("kar dijiye", "please do"),
    ("dekh lijiye", "please check"),
    ("check karo", "please check"),
    ("bhej do", "send"),
)

HINGLISH_WORDS: dict[str, str] = {
    "pls": "please",
    "plz": "please",
    "cant": "cannot",
    "wont": "will not",
    "dont": "do not",
    "doesnt": "does not",
    "didnt": "did not",
    "isnt": "is not",
    "arent": "are not",
    "nhi": "not",
    "nahi": "not",
    "na": "not",
    "atka": "stuck",
    "ruka": "waiting",
    "band": "stopped",
    "galat": "wrong",
    "sahi": "correct",
    "purana": "old",
    "purani": "old",
    "naya": "new",
    "nayi": "new",
    "chutti": "leave",
    "chhutti": "leave",
    "tankhwa": "salary pay",
    "tankhah": "salary pay",
    "pagar": "salary pay",
    "vetan": "salary pay",
    "khata": "account ledger",
    "grahak": "customer",
    "kharid": "procurement purchase",
    "bikri": "sales",
    "maal": "stock goods",
    "saman": "goods items",
    "bhejna": "send",
    "bhejo": "send",
    "paisa": "payment money",
    "paise": "payment money",
    "dikkat": "problem issue",
    "samasya": "problem issue",
    "dobara": "again retry",
    "phir": "again",
    "abhi": "now",
    "kal": "yesterday",
    "aaj": "today",
    "mahina": "month",
    "mahine": "month",
    "saal": "year",
    "kharcha": "expense",
    "rasid": "receipt",
    "parchi": "slip voucher",
    "chalu": "open active",
    "kholo": "open",
    "banao": "create build",
    "sikhao": "training",
    "jaldi": "urgent",
    "madad": "help",
    "batao": "tell explain",
    "kaam": "work",
    "hai": "",
    "hain": "",
    "ka": "",
    "ki": "",
    "ke": "",
    "ko": "",
    "me": "in",
    "mein": "in",
    "se": "from",
    "aur": "and",
    "bhi": "also",
    "par": "on",
    "pe": "on",
    "kya": "what",
    "kaise": "how",
    "kab": "when",
    "kyu": "why",
    "kyun": "why",
    "bhai": "",
}

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "do",
        "does", "for", "from", "had", "has", "have", "he", "her", "here", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "may", "me", "my", "no", "not",
        "of", "on", "or", "our", "out", "please", "pls", "she", "so", "some", "still",
        "that", "the", "their", "them", "then", "there", "these", "they", "this", "to",
        "up", "us", "was", "we", "were", "what", "when", "where", "which", "who",
        "will", "with", "would", "you", "your", "need", "help", "check", "issue",
    }
)


def extract_error_codes(text: str) -> list[str]:
    """Extract unique uppercase ERP error codes such as FIN-BANK-014 or SAL-112."""
    seen: list[str] = []
    for match in ERROR_CODE_RE.findall(text.upper()):
        if match not in seen:
            seen.append(match)
    return seen


def extract_versions(text: str) -> list[str]:
    """Extract semantic version numbers like 9.2.6."""
    seen: list[str] = []
    for match in VERSION_RE.findall(text):
        if match not in seen:
            seen.append(match)
    return seen


def normalize_hinglish_and_typos(text: str) -> str:
    """Normalize informal abbreviations and common Hinglish tokens for retrieval/analysis."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    lowered = cleaned.lower()
    for phrase, repl in HINGLISH_PHRASES:
        lowered = re.sub(rf"\b{re.escape(phrase)}\b", repl, lowered)

    tokens = re.findall(r"[A-Za-z0-9_./'-]+", lowered)
    mapped: list[str] = []
    for tok in tokens:
        stripped = tok.strip(".,!?;:'\"")
        if not stripped:
            continue
        if stripped in HINGLISH_WORDS:
            rep = HINGLISH_WORDS[stripped]
            if rep:
                mapped.extend(rep.split())
        else:
            mapped.append(stripped)
    return " ".join(mapped)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text preserving error codes, versions, and domain terms."""
    codes = [c.lower() for c in extract_error_codes(text)]
    norm = normalize_hinglish_and_typos(text)
    words = re.findall(r"[a-z0-9][a-z0-9_-]*", norm)
    tokens = [w for w in words if w not in STOPWORDS and len(w) > 1]
    # Add sub-parts of hyphenated error codes so FIN-BANK-014 matches both exact and prefix
    for code in codes:
        tokens.append(code)
        for part in code.split("-"):
            if len(part) > 1:
                tokens.append(part)
    return tokens


def split_clauses(subject: str, description: str, attachments_text: str | None = None) -> list[str]:
    """Split compound tickets into crisp sub-queries for multi-issue retrieval."""
    parts: list[str] = []
    combined = " . ".join(x.strip() for x in [subject, description, attachments_text or ""] if x and x.strip())
    if combined:
        parts.append(combined)

    body = " . ".join(x.strip() for x in [description, attachments_text or ""] if x and x.strip())
    raw_segments = re.split(r"[.;!\n]+|\b(?:also|meanwhile|in addition|additionally|either)\b", body, flags=re.I)
    for seg in raw_segments:
        seg = seg.strip(" ,:-")
        if len(seg.split()) >= 3 and seg not in parts:
            parts.append(seg)
    return parts[:5]
