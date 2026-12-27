"""Text cleaning, tokenisation and CV section parsing."""
import html
import re

# EMSCAD hides emails, urls and phone numbers behind tokens such as #EMAIL_9f2c...#
PLACEHOLDER_RE = re.compile(r"#(?:URL|EMAIL|PHONE)_[0-9a-fA-F]+#")

# A token may contain letters, digits and + # . - so technology names such as
# C++, C#, .NET and Node.js survive tokenisation.
TOKEN_RE = re.compile(
    r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff]"
    r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff0-9+#.\-]*"
    r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff0-9+#]"
    r"|[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff]|\.[A-Za-z][A-Za-z0-9+#\-]*|\d+(?:[.,]\d+)*%?"
)


def fix_mojibake(text):
    """Repair UTF-8 text that was decoded as latin-1 (the 'Naive' accent bug)."""
    if any(marker in text for marker in ("\u00c3", "\u00c2", "\u00e2\u20ac")):
        try:
            repaired = text.encode("latin-1", "ignore").decode("utf-8", "ignore")
            if len(repaired) > 0.8 * len(text):
                return repaired
        except UnicodeError:
            pass
    return text


def clean_text(text):
    """Repair encoding, strip html and anonymisation placeholders, tidy spaces."""
    if not isinstance(text, str):
        return ""
    text = fix_mojibake(text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ").replace("\u200b", " ").replace("\uf0b7", " ")
    text = PLACEHOLDER_RE.sub(" ", text)
    text = re.sub(r"[\u2022\u25cf\u25aa\u25e6\u2023]", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text):
    return TOKEN_RE.findall(text)


def norm_token(token):
    return token.lower().strip(".-")


def norm_tokens(text):
    return [norm_token(t) for t in tokenize(text)]


def norm_text(text):
    return " ".join(norm_tokens(text))


def split_sentences(text):
    text = clean_text(text)
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if len(p.strip()) > 2]


SECTION_HEADERS = {
    "summary": ["summary", "objective", "profile", "about me", "career objective"],
    "skills": ["skills", "technical skills", "core competencies", "competencies",
               "technologies", "skill details", "expertise", "technical proficiencies"],
    "experience": ["experience", "work experience", "professional experience", "employment",
                   "work history", "professional background", "work summary"],
    "education": ["education", "education details", "academic", "qualifications",
                  "educational background", "academic background"],
    "projects": ["projects", "academic projects", "personal projects", "project details"],
    "certifications": ["certifications", "certificates", "licenses", "training", "courses"],
    "achievements": ["achievements", "awards", "honors", "accomplishments", "publications"],
}


_ALL_HEADERS = sorted({k for keys in SECTION_HEADERS.values() for k in keys}, key=len, reverse=True)
_INLINE_HEADER = re.compile(
    r"(?:^|[.:!?])\s*(" + "|".join(re.escape(h) for h in _ALL_HEADERS) + r")\s*(?=[:*\u2022]|$)",
    re.IGNORECASE | re.MULTILINE)


def _break_inline_headers(text):
    """Put a newline before headers that appear in the middle of a line."""
    return _INLINE_HEADER.sub(lambda m: "\n" + m.group(1), text)


def split_sections(text):
    """Split a CV into named sections (skills / experience / education / ...)."""
    text = _break_inline_headers(clean_text(text))
    headers = sorted(((k, sec) for sec, keys in SECTION_HEADERS.items() for k in keys),
                     key=lambda kv: len(kv[0]), reverse=True)
    sections, current = {}, "other"
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        matched = next(((k, sec) for k, sec in headers if line.lower().startswith(k)), None)
        if matched:
            key, current = matched
            rest = line[len(key):].strip(" :*-\u2022")
            sections.setdefault(current, [])
            if rest:
                sections[current].append(rest)
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}
