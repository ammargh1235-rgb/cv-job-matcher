# AI-Powered CV Analyzer and Intelligent Job Matching System

AIE241 Natural Language Processing, final project report.

## 1. Problem definition

Recruiters read hundreds of CVs for one opening and compare each of them with the
same job description. The repetitive part is not reading, it is checking: does this
CV mention the tools the job asks for, and what is missing?

We built a system that does that check automatically. It takes a CV and a job
description, finds the skills mentioned in each, and returns three things: a match
score, the skills the two documents share, and the skills the job asks for that the
CV does not show. The same pipeline also ranks several CVs against one job.

Two NLP problems sit inside that product. The first is **entity extraction**: find
skill mentions inside free text, where the same skill appears as "python", "Python 3",
"scikit-learn" or "sklearn". The second is **text matching**: decide how close a CV is
to a job description when the two documents use different words for the same thing.

The system is meant to be used by a recruiter or by a candidate who wants to know what
to add to a CV. It is not meant to make hiring decisions on its own, so it always
shows the evidence (the matched and missing skills) next to the score.

## 2. Datasets

We used three public datasets. None of them needs registration.

**Resume Atlas** (MIT licence, https://huggingface.co/datasets/ahmedheakl/resume-atlas)
is the CV corpus: 13,389 CVs labelled with 43 job categories. We kept the 18
categories that also exist on the job side, which leaves 6,209 CVs. After removing
725 exact duplicate texts we had 5,484 unique CVs. The text is already lower-cased
and punctuation-stripped in this dataset, which makes the CV side cleaner than a real
PDF.

**EMSCAD** (CC0, https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction)
is the job-ad corpus: 17,880 postings with title, description, requirements and
benefits. We kept the 17,014 genuine postings (the dataset marks 866 as fraudulent),
dropped ads shorter than 150 characters, and assigned each ad to one job family with
rules on its title, which gave 2,408 usable ads. The retrieval pool is capped at 40
ads per family, 670 ads in total, so no single family dominates.

**SkillSpan** (CC-BY-4.0, https://huggingface.co/datasets/jjzha/skillspan) gives the
gold annotations for extraction: 11,543 job-posting sentences with 9,386 annotated
spans of two types, SKILL and KNOWLEDGE. The splits are 4,800 train, 3,174 dev and
3,569 test sentences, and they are separate sentence sets, so no sentence is shared
between training and testing.

One limitation of the data is worth stating early. SkillSpan annotates job postings,
not CVs, and Resume Atlas ships pre-normalised text. Both choices are compromises we
made to get a public, verifiable gold standard and a large CV corpus.

## 3. Preprocessing and representation

The cleaning step repairs encoding damage (text such as "NaÃ¯ve" that was decoded as
latin-1 becomes "Naïve"), unescapes html entities, removes the anonymisation
placeholders EMSCAD uses for emails and urls (`#EMAIL_9f2c...#`), and normalises
spaces and bullets. On the first ad in our pool this step removed 41 placeholder
tokens.

Tokenisation is where most of the domain thinking went. A plain `\w+` pattern breaks
`C++` into `C`, breaks `C#`, breaks `.NET` and splits `Node.js` into `Node` and `js`.
Our token pattern allows letters, digits and the characters `+ # . -` inside a token,
so those names survive as single tokens, and it also allows a leading dot for names
like `.NET`.

For matching we normalise tokens to lower case and strip leading and trailing dots,
then apply a small alias table that maps short forms to one canonical spelling:
`js` to `javascript`, `sklearn` to `scikit-learn`, `cpp` to `c++`, `k8s` to
`kubernetes`. This table is what makes "sklearn" in a CV match "scikit-learn" in an
advertisement.

Each CV is also split into sections (skills, experience, education, projects,
certifications). The splitter breaks a new section both when a header starts a line
and when a header appears in the middle of a line after a full stop, which happens in
flattened CV text. Sections are used for the explanation view and for the live demo,
not for the score.

We use two representations. For matching we build a TF-IDF matrix with word 1-2 grams,
sublinear term frequency and a minimum document frequency of 3, fitted on the training
CVs plus the ad pool. For embeddings we train word2vec (100 dimensions, window 5,
minimum count 3, 8 epochs) on the same corpus and represent a document as the average
of its word vectors, L2-normalised.

## 4. Method and implementation

The pipeline has four stages.

**Skill lexicon.** Every surface form annotated as SKILL or KNOWLEDGE in the SkillSpan
training split becomes a dictionary entry after canonicalisation, which gives 2,178
entries. Entries seen once and longer than three tokens are dropped as noise. This
lexicon is the baseline extractor and also a feature source for the classifier. The
lexicon covers 37.4% of the annotated surface forms in the test split, which already
tells us that a dictionary alone cannot solve this task.

**Token classifier.** Each token is described by 24 features: the word itself, the two
previous and two next words, the bigrams and the trigram around it, its shape (all
caps, capitalised, contains a digit), its length bucket, character prefixes and
suffixes of length one to three, whether the token and its neighbours are in the
lexicon, and the length of the longest lexicon entry that starts at this position. A
logistic regression over these features predicts one of five labels (O, B-SKILL,
I-SKILL, B-KNOWLEDGE, I-KNOWLEDGE). Decoding enforces a valid BIO sequence: an I- tag
that does not follow a matching B- tag is turned into a B- tag. The model is trained
on the SkillSpan training split only.

**Post-filtering.** On CVs and ads the classifier produces some spans that are
ordinary words. A predicted span is kept only if it is a known skill, or if it looks
like a technology name (contains a digit, a symbol such as `+ # .`, or a capital
letter). This filter is switched off during the SkillSpan evaluation so the model is
measured on its own output.

**Matching.** Given a CV and an ad we compute three signals: the share of the ad's
skills that the CV covers (skill coverage), the TF-IDF cosine between the two cleaned
texts, and the word2vec cosine. The score shown to a user is
`0.5 * coverage + 0.5 * min(1, cosine / 0.35)`, where the division by 0.35 maps the
small cosines that occur between a short CV and a long ad onto a readable scale. The
ranking evaluation uses the TF-IDF cosine alone, because that is what the experiments
selected.

The code is organised as a small package (`cvmatcher/`) shared by the notebook and the
Streamlit app: `text.py` for cleaning, tokenisation and sections, `skills.py` for the
lexicon and the classifier, `match.py` for the representations and the score,
`train.py` to build and save the models, `evaluate.py` for the metrics. The app takes a
CV as a PDF or as pasted text, a job description as pasted text, and shows the score,
the matched skills and the missing skills.

## 5. Experimental evaluation

**Split and leakage control.** CVs are split 60/20/20 into train, dev and test,
stratified by family, after removing duplicate texts. The dev split is used only to
choose the matching weight. The test split is used once, for the numbers below. The
lexicon and the classifier are built from the SkillSpan training split only. The
TF-IDF vocabulary and the word2vec model are fitted on the training CVs and the ad
pool, never on the test CVs. A fingerprint check confirms that no CV text appears on
both sides of the split.

**Metrics.** Extraction is scored at entity level: a prediction counts only when the
span and the type match the gold annotation. We report exact-span F1 with the type
ignored (the application only needs the mention), exact-span F1 with the type, and an
overlap-based F1 that gives partial credit when the boundaries differ. Matching is
scored with recall@k and MRR: for each test CV we rank all 670 ads and check whether
an ad from the CV's own job family appears in the top k.

**Extraction results** (SkillSpan test, 3,569 sentences):

| method | precision | recall | exact F1 | overlap F1 |
|---|---|---|---|---|
| dictionary lookup (baseline) | 0.192 | 0.338 | 0.244 | 0.391 |
| token classifier (system) | 0.254 | 0.260 | 0.257 | 0.534 |

The classifier is only slightly better on exact spans, but it is much better on
overlapping spans (0.534 against 0.391) and it is more precise (0.254 against 0.192).
That pattern says the classifier finds the right skill more often than the dictionary
and misses fewer, while its boundary mistakes are smaller.

**Matching results** (180 test CVs, 670 ads, 18 families):

| method | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| keyword overlap (baseline) | 0.172 | 0.622 | 0.794 | 0.362 |
| word2vec cosine | 0.472 | 0.644 | 0.756 | 0.558 |
| TF-IDF cosine | 0.633 | 0.806 | 0.878 | 0.714 |
| skills 0.2 + TF-IDF 0.8 | 0.244 | 0.633 | 0.872 | 0.416 |
| random ranking | 0.050 | 0.250 | 0.422 | 0.168 |

The controlled comparison keeps the data, the pool and the test CVs fixed and changes
only the representation. TF-IDF is clearly the best ranker, word2vec is second, and
the keyword baseline is close to random at rank 1. Adding skill coverage to the
ranking makes it worse: at weight 0.2 the dev recall@1 was 0.189 against 0.217 for
pure TF-IDF, and on the test split the fusion reaches 0.244 against 0.633. The weight
was chosen on the dev split, and the test result confirms what dev already showed.

This is the honest finding of the project. The skill layer is valuable for explaining
a match, but it is not a good ranking signal, because a CV can be a strong fit while
sharing few exact skill strings with the ad.

**Worked example of the metrics.** For one test CV of family "Advocate" the TF-IDF
ranker returns a Business Analyst ad at rank 1 and the first Advocate ad at rank 52.
That query therefore contributes 0 to recall@1, 0 to recall@5 and 1/52 = 0.019 to the
MRR, and the reported values are the averages of those numbers over the 180 test CVs.
For extraction, one test sentence with three gold spans and three correct predictions
gives precision 1.00, recall 1.00 and F1 1.00.

## 6. Error analysis

**Extraction.** On the 1,200-sentence slice used in the notebook the dictionary makes
1,298 errors: 57.6% are false positives (the dictionary fires on an ordinary phrase),
25.3% are skills with a surface form the lexicon never saw, 12.6% are boundary
mistakes and 4.4% are known skills it failed to fire on. The classifier makes 930
errors with a different profile: 32.5% unseen surface forms, 29.5% false positives,
24.4% boundary mistakes and 13.7% missed known skills. The dictionary's dominant
failure is precision, the classifier's dominant failure is recall on vocabulary it has
never seen, and boundary mistakes are the largest single category the classifier
still has.

Concrete examples from the test split: the classifier labels "JavaScript" as a skill
in the title line "Full Stack Software Engineer - Java / JavaScript", where the
annotators did not, and it extends a span to "solving business problems through
innovation and engineering practices" where the gold span is shorter. Long descriptive
phrases are the hardest case for both methods.

**Matching.** Top-1 family accuracy is 0.633, which matches the TF-IDF recall@1 as
expected. The confusions are systematic rather than random: Data Science CVs are
sometimes retrieved for Health and fitness ads (4 cases), Advocate CVs for HR and PMO
ads (5 cases), and Testing CVs for Health and fitness and HR ads (6 cases). Two causes
show up in the failure examples. Some families share vocabulary (an Advocate CV and an
HR ad both talk about policies, contracts and communication), and the family labels
come from title rules, so an ad titled "Office Operations Manager" can be labelled
Operations Manager while an Advocate CV ranks it first. The label noise is a limit of
the evaluation, not only of the system.

## 7. Limitations and conclusions

The system works end to end: it reads a CV, extracts skills, scores a job description
and explains the score, and it runs locally with one training command and one command
to start the app.

The conclusions we can defend from the numbers are these. First, a learned token
classifier is worth the extra complexity over a dictionary for finding skill mentions,
mostly because it is more precise and its span errors are smaller. Second, for ranking
CVs against ads a lexical representation (TF-IDF) is stronger than averaged word
embeddings on this data, and much stronger than matching skill sets. Third, the
explanation layer is where the extracted skills earn their place.

The limitations are real. Resume Atlas is pre-normalised, so the CV side is easier
than a real PDF; the app accepts PDFs but does not repair layout damage. SkillSpan
annotates job postings, so the classifier transfers to CV language rather than being
trained on it. Job families come from title rules, which puts a ceiling on the
retrieval numbers. Extraction F1 is low in absolute terms (0.257 exact, 0.534 with
partial credit), which is expected for a linear model on a span task where annotators
mark long descriptive phrases.

The obvious next steps are a stronger sequence model (a BiLSTM or a small transformer
tagger), a CV-specific annotated corpus instead of job postings, and a proper
learning-to-rank step that combines the lexical score with the skill coverage instead
of a hand-set weight.

## 8. References

1. Resume Atlas dataset, MIT licence. https://huggingface.co/datasets/ahmedheakl/resume-atlas
2. EMSCAD job postings ("Real / Fake Job Posting Prediction"), CC0. https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction
3. Zhang, Z. et al. (2022). Skill Extraction in Job Postings (SkillSpan), CC-BY-4.0. https://huggingface.co/datasets/jjzha/skillspan
4. scikit-learn documentation. https://scikit-learn.org
5. Gensim documentation (word2vec). https://radimrehurek.com/gensim/
6. Streamlit documentation. https://docs.streamlit.io

## 9. Disclosure of AI assistance

We used Claude (through Instinct) while building this project: it helped write the
code, run the experiments, and draft this report. We checked the pipeline ourselves by
running the notebook and the app, and every number in this report comes from running
the code in the repository. The design choices (which datasets, which baseline, which
metric, what to compare) were discussed and agreed by the team.
