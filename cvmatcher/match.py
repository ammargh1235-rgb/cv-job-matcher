"""Matching a CV against a job description: TF-IDF, word2vec and skill coverage."""
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import norm_text, norm_tokens, split_sections


class Matcher:
    """Holds the trained representations and scores a CV against a job ad."""

    def __init__(self, extractor, tfidf, w2v, weight_skills=0.4):
        self.extractor = extractor
        self.tfidf = tfidf
        self.w2v = w2v
        self.weight_skills = weight_skills

    # ---- representations -------------------------------------------
    def tfidf_vector(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return self.tfidf.transform([norm_text(t) for t in texts])

    def tfidf_cosine(self, a, b):
        m = self.tfidf_vector([a, b])
        return float((m[0] @ m[1].T).toarray()[0, 0])

    def w2v_vector(self, text):
        vectors = [self.w2v.wv[t] for t in norm_tokens(text) if t in self.w2v.wv]
        if not vectors:
            return np.zeros(self.w2v.vector_size)
        vector = np.mean(vectors, axis=0)
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embedding_cosine(self, a, b):
        return float(self.w2v_vector(a) @ self.w2v_vector(b))

    # ---- skills ----------------------------------------------------
    @staticmethod
    def coverage(cv_skills, job_skills):
        """Share of the skills the job asks for that the CV actually shows."""
        if not job_skills:
            return 0.0
        return len(cv_skills & job_skills) / len(job_skills)

    # ---- the end-to-end score --------------------------------------
    def analyze(self, cv_text, job_text):
        cv_skills = self.extractor.skills(cv_text, use_tagger=True)
        job_skills = self.extractor.skills(job_text, use_tagger=True)
        coverage = self.coverage(cv_skills, job_skills)
        semantic = self.embedding_cosine(cv_text, job_text)
        lexical = self.tfidf_cosine(cv_text, job_text)
        # Score shown to a person: skill coverage plus a saturating transform of
        # the cosine (a raw cosine between a short CV and a long ad is tiny).
        score = 0.5 * coverage + 0.5 * min(1.0, lexical / 0.35)
        return {
            "sections": split_sections(cv_text),
            "cv_skills": cv_skills,
            "job_skills": job_skills,
            "matched": cv_skills & job_skills,
            "missing": job_skills - cv_skills,
            "extra": cv_skills - job_skills,
            "coverage": coverage,
            "semantic": semantic,
            "lexical": lexical,
            "score": score,
            "rank_score": lexical,   # what the ranking evaluation uses
        }

    @staticmethod
    def band(score):
        if score >= 0.55:
            return "strong match"
        if score >= 0.35:
            return "partial match"
        return "weak match"

    # ---- persistence ------------------------------------------------
    def save(self, directory, weight_skills=None):
        import joblib
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.tfidf, directory / "tfidf.joblib")
        self.w2v.save(str(directory / "word2vec.model"))
        self.extractor.save(directory / "skill_extractor.joblib")
        weight = self.weight_skills if weight_skills is None else weight_skills
        (directory / "meta.json").write_text(
            '{"weight_skills": %s}' % weight, encoding="utf-8")

    @classmethod
    def load(cls, directory):
        import json
        import joblib
        from gensim.models import Word2Vec
        from .skills import SkillExtractor
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        return cls(
            extractor=SkillExtractor.load(directory / "skill_extractor.joblib"),
            tfidf=joblib.load(directory / "tfidf.joblib"),
            w2v=Word2Vec.load(str(directory / "word2vec.model")),
            weight_skills=meta.get("weight_skills", 0.4),
        )


def build_tfidf(texts):
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3, max_df=0.9,
                                 sublinear_tf=True, stop_words="english")
    vectorizer.fit([norm_text(t) for t in texts])
    return vectorizer


def build_word2vec(texts, vector_size=100, seed=42):
    from gensim.models import Word2Vec
    corpus = [norm_tokens(t) for t in texts]
    return Word2Vec(corpus, vector_size=vector_size, window=5, min_count=3,
                    workers=4, seed=seed, epochs=8)
