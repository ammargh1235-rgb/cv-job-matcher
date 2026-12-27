"""Skill lexicon and the token classifier that extracts skill mentions."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .text import norm_token, norm_tokens, split_sentences, tokenize

LABELS = ["O", "B-SKILL", "I-SKILL", "B-KNOWLEDGE", "I-KNOWLEDGE"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

ALIASES = {
    "js": "javascript", "ts": "typescript", "py": "python", "ml": "machine learning",
    "ai": "artificial intelligence", "dl": "deep learning", "nlp": "natural language processing",
    "k8s": "kubernetes", "gcp": "google cloud platform", "aws": "amazon web services",
    "postgres": "postgresql", "mssql": "sql server", "ms sql": "sql server",
    "reactjs": "react", "react.js": "react", "node": "nodejs", "node.js": "nodejs",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "dotnet": ".net",
    "asp.net": ".net", "csharp": "c#", "c sharp": "c#", "cpp": "c++",
    "oop": "object oriented programming", "oops": "object oriented programming",
    "ci/cd": "continuous integration", "rest": "restful", "tf": "tensorflow",
}

# words that are never a skill on their own: they make extracted "skills" such as
# "and resolving issues" or "danish" disappear
GENERIC_WORDS = set("""
experience experienced work working team teams company companies year years month months
project projects role job client clients environment ability skill skills knowledge strong
good excellent responsible responsibilities required requirement requirements plus etc new
using use used help helps include includes including within across ensure ensuring provide
providing support supporting develop developing developed manage managing managed build
building built create creating created maintain maintaining improve improving deliver
delivering assist assisting perform performing conduct conducting lead leading led able
similar related various multiple solid deep basic advanced understanding familiarity
proficiency proficient candidate candidates apply application applicants position positions
offer offers benefits salary also may must will can should would could well like
""".split())

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # noqa: E402  (kept for clarity)

STOP_WORDS = set(ENGLISH_STOP_WORDS) | GENERIC_WORDS


def canonical(surface):
    """Normalise a skill surface form and apply the alias table."""
    text = " ".join(norm_tokens(surface))
    return ALIASES.get(text, text)


def surface_ok(tokens, start, end):
    """Reject spans that start or end on a function word or contain only them."""
    words = [t.lower() for t in tokens[start:end]]
    if not words or len(words) > 6:
        return False
    if words[0] in STOP_WORDS or words[-1] in STOP_WORDS:
        return False
    return any(w not in STOP_WORDS and len(w) > 1 for w in words)


def spans_from_bio(tags, etype):
    out, start = [], None
    for i, tag in enumerate(tags):
        if tag == "B":
            if start is not None:
                out.append((start, i, etype))
            start = i
        elif tag == "I" and start is not None:
            continue
        else:
            if start is not None:
                out.append((start, i, etype))
            start = None
    if start is not None:
        out.append((start, len(tags), etype))
    return out


def gold_spans(example):
    """SKILL and KNOWLEDGE spans of one SkillSpan example."""
    skills = spans_from_bio(example["tags_skill"], "SKILL")
    knowledge = spans_from_bio(example["tags_knowledge"], "KNOWLEDGE")
    skill_tokens = set()
    for a, b, _ in skills:
        skill_tokens.update(range(a, b))
    return skills + [s for s in knowledge if not (set(range(s[0], s[1])) & skill_tokens)]


def load_skillspan(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def build_lexicon(span_train):
    """Every annotated surface form in the training split becomes a dictionary entry."""
    lexicon, type_votes = {}, defaultdict(Counter)
    for example in span_train:
        for a, b, etype in gold_spans(example):
            if b - a > 5:
                continue
            surface = canonical(" ".join(example["tokens"][a:b]))
            if not surface or surface.isdigit():
                continue
            lexicon[surface] = lexicon.get(surface, 0) + 1
            type_votes[surface][etype] += 1
    lexicon = {s: c for s, c in lexicon.items() if not (c == 1 and len(s.split()) > 3)}
    for alias in ALIASES:
        lexicon.setdefault(alias, 1)
    lex_type = {s: type_votes[s].most_common(1)[0][0] for s in lexicon if s in type_votes}
    return lexicon, lex_type


def dictionary_spans(normed_tokens, lexicon, max_n):
    """Greedy longest-match dictionary lookup: the extraction baseline."""
    spans, i, n = [], 0, len(normed_tokens)
    while i < n:
        match = None
        for size in range(min(max_n, n - i), 0, -1):
            candidate = " ".join(normed_tokens[i:i + size])
            if candidate in lexicon:
                match = (i, i + size, candidate)
                break
        if match:
            spans.append(match)
            i = match[1]
        else:
            i += 1
    return spans


def _shape(word):
    if word.isupper() and len(word) > 1:
        return "ALLCAP"
    if word[0].isupper():
        return "Cap"
    if any(c.isdigit() for c in word):
        return "alnum"
    return "low"


def _lexicon_len(tokens, i, lexicon, max_n):
    best = 0
    for size in range(1, min(max_n, len(tokens) - i) + 1):
        if " ".join(t.lower() for t in tokens[i:i + size]) in lexicon:
            best = size
    return best


def token_features(tokens, i, lexicon, max_n):
    """The features the classifier sees for one token."""
    word = tokens[i].lower()
    prev = tokens[i - 1].lower() if i > 0 else "<S>"
    prev2 = tokens[i - 2].lower() if i > 1 else "<S>"
    nxt = tokens[i + 1].lower() if i + 1 < len(tokens) else "</S>"
    nxt2 = tokens[i + 2].lower() if i + 2 < len(tokens) else "</S>"
    lex_len = _lexicon_len(tokens, i, lexicon, max_n)
    feats = {
        "w": word, "p1": prev, "n1": nxt, "p2": prev2, "n2": nxt2,
        "bi_left": prev + "|" + word, "bi_right": word + "|" + nxt,
        "tri": prev + "|" + word + "|" + nxt,
        "shape": _shape(tokens[i]), "len": min(len(word), 12),
        "in_lex": float(word in lexicon), "lex_left": float(prev in lexicon),
        "lex_right": float(nxt in lexicon), "lex_start": float(lex_len > 0),
        "lex_len": lex_len,
        "has_digit": float(any(c.isdigit() for c in word)),
        "tech_symbol": float(("+" in word) or ("#" in word) or ("." in word)),
        "is_first": float(i == 0), "is_last": float(i == len(tokens) - 1),
    }
    for k in (1, 2, 3):
        if len(word) >= k:
            feats["pre%d" % k] = word[:k]
            feats["suf%d" % k] = word[-k:]
    return feats


def sentence_rows(example, lexicon, max_n):
    gold = {}
    for a, b, etype in gold_spans(example):
        gold[a] = "B-" + etype
        for j in range(a + 1, b):
            gold[j] = "I-" + etype
    tokens = example["tokens"]
    rows = [token_features(tokens, i, lexicon, max_n) for i in range(len(tokens))]
    labels = [LABEL_TO_ID.get(gold.get(i, "O"), 0) for i in range(len(tokens))]
    return rows, labels


def train_tagger(span_train, lexicon, max_n, seed=42):
    """Train the token classifier (dict features -> logistic loss, SGD)."""
    X, y = [], []
    for example in span_train:
        rows, labels = sentence_rows(example, lexicon, max_n)
        X.extend(rows)
        y.extend(labels)
    model = Pipeline([
        ("features", DictVectorizer(sparse=True)),
        ("clf", LogisticRegression(max_iter=100, C=1.0, n_jobs=-1)),
    ])
    model.fit(X, y)
    return model


def decode_labels(labels):
    """Enforce valid BIO: an I- tag can only continue a span of the same type."""
    fixed, prev = [], "O"
    for label in labels:
        if label.startswith("I-") and not (prev == label or prev == "B-" + label[2:]):
            label = "B-" + label[2:]
        fixed.append(label)
        prev = label
    return fixed


def labels_to_spans(labels):
    spans, start, current = [], None, None
    for i, label in enumerate(labels):
        if label.startswith("B-"):
            if current is not None:
                spans.append((start, i, current))
            start, current = i, label[2:]
        elif label.startswith("I-") and current == label[2:]:
            continue
        else:
            if current is not None:
                spans.append((start, i, current))
            start, current = None, None
    if current is not None:
        spans.append((start, len(labels), current))
    return spans


class SkillExtractor:
    """Dictionary lookup and/or the trained token classifier over a text."""

    def __init__(self, lexicon, lex_type, tagger=None, max_n=None):
        self.lexicon = set(lexicon)
        self.lex_type = lex_type
        self.tagger = tagger
        self.max_n = max_n or max(len(s.split()) for s in self.lexicon)

    # --- span level -------------------------------------------------
    def spans(self, tokens, use_tagger=True, filter_spans=True, mode="tagger"):
        """Skill spans in a token list. filter_spans drops function-word noise
        (used for CVs and ads); the SkillSpan evaluation switches it off so the
        model is measured on its own."""
        found = []
        if mode in ("dictionary", "both"):
            for a, b, surface in dictionary_spans([norm_token(t) for t in tokens], self.lexicon, self.max_n):
                if not filter_spans or surface_ok(tokens, a, b):
                    found.append((a, b, self.lex_type.get(surface, "SKILL")))
        if use_tagger and mode in ("tagger", "both") and self.tagger is not None and tokens:
            rows = [token_features(tokens, i, self.lexicon, self.max_n) for i in range(len(tokens))]
            ids = self.tagger.predict(rows)
            labels = decode_labels([LABELS[i] for i in ids])
            for span in labels_to_spans(labels):
                if filter_spans and not surface_ok(tokens, span[0], span[1]):
                    continue
                # a multi-word prediction must be a skill the lexicon knows,
                # otherwise the classifier invents phrases on unseen text
                if filter_spans:
                    surface = canonical(" ".join(tokens[span[0]:span[1]]))
                    if surface not in self.lexicon:
                        # keep unknown skills only when they look like technology
                        # names (PyTorch, Node.js, SQL-2019 ...), not ordinary words
                        raw = tokens[span[0]:span[1]]
                        looks_technical = any(any(c.isdigit() for c in t) or any(c in "+#." for c in t)
                                              or t[:1].isupper() for t in raw)
                        if not looks_technical:
                            continue
                found.append(span)
        # drop duplicates that cover the same tokens
        unique, seen = [], set()
        for span in sorted(found):
            key = (span[0], span[1])
            if key not in seen:
                seen.add(key)
                unique.append(span)
        return unique

    # --- text level -------------------------------------------------
    def skills(self, text, use_tagger=True, mode="tagger"):
        if not use_tagger:
            mode = "dictionary"          # use_tagger=False means the dictionary baseline
        found = set()
        for sentence in split_sentences(text):
            tokens = tokenize(sentence)
            for a, b, _etype in self.spans(tokens, use_tagger=use_tagger, mode=mode):
                found.add(canonical(" ".join(tokens[a:b])))
        return found

    def skills_by_section(self, text):
        from .text import split_sections
        out = {}
        for name, body in split_sections(text).items():
            out[name] = self.skills(body)
        return out

    # --- persistence ------------------------------------------------
    def save(self, path):
        import joblib
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"lexicon": sorted(self.lexicon), "lex_type": self.lex_type,
                     "tagger": self.tagger, "max_n": self.max_n}, path)

    @classmethod
    def load(cls, path):
        import joblib
        blob = joblib.load(path)
        return cls(blob["lexicon"], blob["lex_type"], blob["tagger"], blob["max_n"])
