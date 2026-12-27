"""Evaluation: entity-level F1 for extraction, recall@k for matching."""
from collections import defaultdict

import numpy as np
import pandas as pd

from .skills import LABELS, gold_spans, load_skillspan


# --------------------------------------------------------------------------
# 1. Skill extraction: entity-level precision / recall / F1
# --------------------------------------------------------------------------
def entity_scores(extractor, split, use_tagger=True, ignore_type=True, relaxed=False, mode="both"):
    tp = fp = fn = 0
    for example in split:
        gold = gold_spans(example)
        pred = extractor.spans(example["tokens"], use_tagger=use_tagger,
                               filter_spans=False, mode=mode)
        if relaxed:
            used = set()
            for p in set(pred):
                hit = next((g for g in set(gold) if g not in used and g[2] == p[2]
                            and p[0] < g[1] and g[0] < p[1]), None)
                if hit is None:
                    fp += 1
                else:
                    used.add(hit)
                    tp += 1
            fn += len(set(gold) - used)
        else:
            if ignore_type:
                gold_set = {(a, b) for a, b, _ in gold}
                pred_set = {(a, b) for a, b, _ in pred}
            else:
                gold_set, pred_set = set(gold), set(pred)
            tp += len(gold_set & pred_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


def extraction_table(extractor, span_test):
    rows = []
    for name, mode in [("dictionary lookup (baseline)", "dictionary"),
                       ("token classifier (system)", "tagger"),
                       ("dictionary + classifier", "both")]:
        for label, ignore_type, relaxed in [("exact span, type ignored", True, False),
                                            ("exact span, with type", False, False),
                                            ("overlapping span", True, True)]:
            scores = entity_scores(extractor, span_test, True, ignore_type, relaxed, mode=mode)
            rows.append({"method": name, "scoring": label,
                         "precision": round(scores["precision"], 3),
                         "recall": round(scores["recall"], 3),
                         "f1": round(scores["f1"], 3)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. Matching: recall@k and MRR over a pool of job ads
# --------------------------------------------------------------------------
def rank_method(matcher, cv_text, cv_skills_dict, cv_skills_sys, pool, pool_skills_dict,
                pool_skills_sys, pool_tfidf, pool_emb, method, weight=0.4):
    """Score every ad in the pool against one CV."""
    if method == "keyword overlap (baseline)":
        return np.array([matcher.coverage(cv_skills_dict, s) for s in pool_skills_dict])
    if method == "TF-IDF cosine":
        return (pool_tfidf @ matcher.tfidf_vector(cv_text).T).toarray().ravel()
    if method == "word2vec cosine":
        return pool_emb @ matcher.w2v_vector(cv_text)
    if method == "system: skills + TF-IDF":
        coverage = np.array([matcher.coverage(cv_skills_sys, s) for s in pool_skills_sys])
        lexical = (pool_tfidf @ matcher.tfidf_vector(cv_text).T).toarray().ravel()
        return weight * coverage + (1 - weight) * lexical
    raise ValueError(method)


_POOL_CACHE = {}
_CV_CACHE = {}


def pool_features(matcher, pool):
    """Precompute (and cache) the ad-side vectors and skill sets."""
    key = id(pool)
    if key not in _POOL_CACHE:
        _POOL_CACHE[key] = {
            "tfidf": matcher.tfidf_vector(list(pool["ad_text"])),
            "emb": np.vstack([matcher.w2v_vector(t) for t in pool["ad_text"]]),
            "skills_dict": [matcher.extractor.skills(t, use_tagger=False) for t in pool["ad_text"]],
            "skills_sys": [matcher.extractor.skills(t, use_tagger=True) for t in pool["ad_text"]],
            "families": pool["family"].to_numpy(),
        }
    return _POOL_CACHE[key]


def cv_skills(matcher, text):
    if text not in _CV_CACHE:
        _CV_CACHE[text] = (matcher.extractor.skills(text, use_tagger=False),
                           matcher.extractor.skills(text, use_tagger=True))
    return _CV_CACHE[text]


def evaluate_ranking(matcher, cvs, pool, method, weight=0.4, ks=(1, 5, 10)):
    feats = pool_features(matcher, pool)
    pool_tfidf, pool_emb = feats["tfidf"], feats["emb"]
    pool_skills_dict, pool_skills_sys = feats["skills_dict"], feats["skills_sys"]
    families = feats["families"]
    hits = {k: 0 for k in ks}
    reciprocal = []
    for _, cv in cvs.iterrows():
        cv_skills_dict = matcher.extractor.skills(cv["text"], use_tagger=False)
        cv_skills_sys = matcher.extractor.skills(cv["text"], use_tagger=True)
        scores = rank_method(matcher, cv["text"], cv_skills_dict, cv_skills_sys, pool,
                             pool_skills_dict, pool_skills_sys, pool_tfidf, pool_emb,
                             method, weight)
        order = np.argsort(-scores)
        correct = np.where(families[order] == cv["family"])[0]
        for k in ks:
            hits[k] += int(len(correct) > 0 and correct[0] < k)
        reciprocal.append(1.0 / (correct[0] + 1) if len(correct) else 0.0)
    n = len(cvs)
    row = {"method": method}
    row.update({"R@%d" % k: round(hits[k] / n, 3) for k in ks})
    row["MRR"] = round(float(np.mean(reciprocal)), 3)
    return row


def sample_cvs(cvs, per_family=20, seed=42):
    return (cvs.groupby("family", group_keys=False)
            .apply(lambda d: d.sample(min(len(d), per_family), random_state=seed))
            .reset_index(drop=True))
