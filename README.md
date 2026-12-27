# AI-Powered CV Analyzer and Intelligent Job Matching System

AIE241 Natural Language Processing — final project.

The system reads a CV, extracts the skills it mentions, compares them with a job
description, and returns a match score plus the skills the CV is missing.

* `cv_job_matcher.ipynb` — the full pipeline with the evaluation and the controlled comparison.
* `app.py` — the Streamlit demo (upload a CV PDF, paste a job ad, see the score).
* `cvmatcher/` — the code shared by the notebook and the app.

## Quick start (VS Code, local)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m cvmatcher.train        # downloads the data and trains everything (~1 min)
streamlit run app.py             # the live demo
```

Open `cv_job_matcher.ipynb` in VS Code (Jupyter extension), select the same
`.venv` interpreter and run all cells. The notebook reuses the models that
`python -m cvmatcher.train` saved in `models/`.

## Datasets (all public, no registration)

| Dataset | What we use it for | Size | Licence | Link |
|---|---|---|---|---|
| Resume Atlas | CV corpus | 13,389 CVs, 43 categories (5,484 unique CVs in our 18 families) | MIT | https://huggingface.co/datasets/ahmedheakl/resume-atlas |
| EMSCAD job postings | job ads | 17,880 postings (2,408 usable ads in our families) | CC0 | https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction |
| SkillSpan | gold skill annotations for extraction | 11,543 sentences, 9,386 annotated spans | CC-BY-4.0 | https://huggingface.co/datasets/jjzha/skillspan |

`python -m cvmatcher.train` downloads all three into `data/`.

## How it works

1. **Clean** — repair mojibake, strip html and anonymisation placeholders, tokenise
   while keeping `C++`, `C#`, `.NET`, `Node.js` intact.
2. **Parse** — split the CV into sections (skills / experience / education / ...).
3. **Extract skills** — a token classifier (logistic regression over word, context,
   shape and lexicon features, trained on SkillSpan) predicts skill spans.
   The dictionary lookup over the training lexicon is the baseline.
4. **Match** — TF-IDF cosine between CV and ad, plus skill coverage
   (share of the ad's skills the CV shows). The score shown to the user is
   `0.8 * TF-IDF + 0.2 * coverage`.
5. **Explain** — matched skills, missing skills, per-section view.

## Results (test split)

Skill extraction on SkillSpan test (3,569 sentences), entity-level F1:

| method | exact span | overlapping span |
|---|---|---|
| dictionary lookup (baseline) | 0.244 | 0.391 |
| token classifier (system) | 0.257 | 0.534 |

CV → job-ad retrieval (270 test CVs, 670 ads, 18 job families):

| method | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| keyword overlap (baseline) | 0.174 | 0.630 | 0.796 | 0.362 |
| word2vec cosine | 0.474 | 0.648 | 0.748 | 0.561 |
| TF-IDF cosine | 0.633 | 0.819 | 0.885 | 0.719 |
| system (0.2 skills + 0.8 TF-IDF) | 0.263 | 0.763 | 0.874 | 0.481 |

## Limitations

* Resume Atlas text is already lower-cased and punctuation-stripped, so the CV side
  is cleaner than a real PDF. Raw PDFs are handled but noisier.
* SkillSpan annotates job postings, not CVs; the classifier transfers but is not
  trained on CV language.
* Job families are assigned by title rules, so a few ads are mislabelled.
* The skill signal helps explanation, not ranking: adding it to TF-IDF lowers recall@1.

## AI assistance

Claude (via Instinct) was used to help write the code, run the experiments and
draft the documentation. All results in this README and in the notebook were
produced by running the code in this repository.
