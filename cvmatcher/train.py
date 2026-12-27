"""Build the skill lexicon, the token classifier and the matching vectors.

Run it once before the notebook or the app:

    python -m cvmatcher.train
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import DATA_DIR, download_all, load_ads, load_cvs
from .match import Matcher, build_tfidf, build_word2vec
from .skills import SkillExtractor, build_lexicon, load_skillspan, train_tagger
from .text import norm_text

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
SEED = 42


def prepare_data(ad_cap=40, seed=SEED):
    """CVs split into train/dev/test, plus a balanced retrieval pool of ads."""
    cvs = load_cvs()
    ads = load_ads()
    families = sorted(set(cvs["family"]) & set(ads["family"]))
    cvs = cvs[cvs["family"].isin(families)].copy()
    ads = ads[ads["family"].isin(families)].copy()

    # identical CV texts must not end up on both sides of the split
    cvs["fingerprint"] = cvs["text"].map(norm_text)
    n_before = len(cvs)
    cvs = cvs.drop_duplicates("fingerprint").reset_index(drop=True)
    duplicates_removed = n_before - len(cvs)

    train_dev, test = train_test_split(cvs, test_size=0.2, stratify=cvs["family"], random_state=seed)
    train, dev = train_test_split(train_dev, test_size=0.25, stratify=train_dev["family"], random_state=seed)
    pool = (ads.groupby("family", group_keys=False)
            .apply(lambda d: d.sample(min(len(d), ad_cap), random_state=seed))
            .reset_index(drop=True))
    info = {"families": families, "duplicates_removed": duplicates_removed,
            "n_cvs": len(cvs), "n_train": len(train), "n_dev": len(dev), "n_test": len(test),
            "n_ads_pool": len(pool)}
    return train.reset_index(drop=True), dev.reset_index(drop=True), test.reset_index(drop=True), pool, info


def build_models(data_dir=DATA_DIR, model_dir=MODEL_DIR, ad_cap=40, verbose=True):
    download_all(data_dir=data_dir, verbose=verbose)
    train, dev, test, pool, info = prepare_data(ad_cap=ad_cap)

    span_train = load_skillspan(Path(data_dir) / "skillspan_train.json")
    lexicon, lex_type = build_lexicon(span_train)
    max_n = max(len(s.split()) for s in lexicon)
    tagger = train_tagger(span_train, lexicon, max_n)
    extractor = SkillExtractor(lexicon, lex_type, tagger, max_n)

    corpus_texts = list(train["text"]) + list(pool["ad_text"])
    tfidf = build_tfidf(corpus_texts)
    w2v = build_word2vec(corpus_texts)

    matcher = Matcher(extractor, tfidf, w2v, weight_skills=0.4)
    matcher.save(model_dir)
    info.update({"lexicon_size": len(lexicon), "tfidf_vocab": len(tfidf.vocabulary_),
                 "w2v_vocab": len(w2v.wv)})
    (Path(model_dir) / "training_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    if verbose:
        print(json.dumps(info, indent=1))
    return matcher, (train, dev, test, pool, info)


def main():
    build_models()


if __name__ == "__main__":
    main()
