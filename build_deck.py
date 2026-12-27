"""Build the AIE241 project slides (editable .pptx)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

NAVY = RGBColor(0x16, 0x32, 0x4F)
TEAL = RGBColor(0x2E, 0x8B, 0x94)
GREY = RGBColor(0x3A, 0x3A, 0x3A)
LIGHT = RGBColor(0xF2, 0xF5, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ORANGE = RGBColor(0xC0, 0x5A, 0x2B)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
W = prs.slide_width


def add_slide():
    return prs.slides.add_slide(BLANK)


def textbox(slide, left, top, width, height, text, size=18, bold=False,
            color=GREY, align=PP_ALIGN.LEFT, font="Calibri", space_after=6, line=1.15):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    lines = text.split("\n") if isinstance(text, str) else text
    for i, line_text in enumerate(lines):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        para.line_spacing = line
        run = para.add_run()
        run.text = line_text
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = font
    return box


def heading(slide, title, kicker=None):
    bar = slide.shapes.add_shape(1, 0, 0, W, Inches(0.09))
    bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
    if kicker:
        textbox(slide, Inches(0.7), Inches(0.35), Inches(11), Inches(0.35), kicker.upper(),
                size=12, bold=True, color=TEAL)
    textbox(slide, Inches(0.7), Inches(0.62), Inches(12), Inches(0.8), title, size=30, bold=True, color=NAVY)


def bullets(slide, items, left=Inches(0.8), top=Inches(1.65), width=Inches(11.7),
            size=18, gap=0.62):
    for i, item in enumerate(items):
        top_i = top + Inches(gap * i)
        dot = slide.shapes.add_shape(9, left, top_i + Inches(0.11), Inches(0.14), Inches(0.14))
        dot.fill.solid(); dot.fill.fore_color.rgb = TEAL; dot.line.fill.background()
        textbox(slide, left + Inches(0.32), top_i - Inches(0.02), width, Inches(0.6), item,
                size=size, color=GREY)


def card(slide, left, top, width, height, title, lines, accent=TEAL, title_size=17, body_size=13):
    shape = slide.shapes.add_shape(5, left, top, width, height)
    shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = RGBColor(0xDD, 0xE3, 0xE8)
    textbox(slide, left + Inches(0.22), top + Inches(0.18), width - Inches(0.44), Inches(0.4),
            title, size=title_size, bold=True, color=accent)
    textbox(slide, left + Inches(0.22), top + Inches(0.62), width - Inches(0.44),
            height - Inches(0.8), "\n".join(lines), size=body_size, color=GREY, space_after=3)


def table(slide, data, left, top, width, height, col_sizes=None, font=13, header_font=13):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, left, top, width, height)
    tbl = shape.table
    for r in range(rows):
        for c in range(cols):
            cell = tbl.cell(r, c)
            cell.text = str(data[r][c])
            for para in cell.text_frame.paragraphs:
                para.font.size = Pt(header_font if r == 0 else font)
                para.font.bold = (r == 0)
                para.font.color.rgb = WHITE if r == 0 else GREY
                para.font.name = "Calibri"
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (WHITE if r % 2 else LIGHT)
            cell.margin_left = Inches(0.12); cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    return tbl


def footer(slide, text, page):
    textbox(slide, Inches(0.7), Inches(6.95), Inches(10), Inches(0.3), text, size=10, color=RGBColor(0x8A,0x94,0x9E))
    textbox(slide, Inches(11.9), Inches(6.95), Inches(0.8), Inches(0.3), str(page), size=10,
            color=RGBColor(0x8A,0x94,0x9E), align=PP_ALIGN.RIGHT)


# ---------------------------------------------------------------- slide 1
s = add_slide()
band = s.shapes.add_shape(1, 0, 0, W, Inches(3.1))
band.fill.solid(); band.fill.fore_color.rgb = NAVY; band.line.fill.background()
textbox(s, Inches(0.9), Inches(0.95), Inches(11.5), Inches(1.6),
        "AI-Powered CV Analyzer and\nIntelligent Job Matching System", size=40, bold=True, color=WHITE)
textbox(s, Inches(0.9), Inches(2.45), Inches(11.5), Inches(0.5),
        "AIE241 Natural Language Processing  |  Final project discussion", size=18, color=RGBColor(0xC9,0xDC,0xE3))
card(s, Inches(0.9), Inches(3.7), Inches(3.6), Inches(2.2), "The task",
     ["Extract the skills a CV shows", "Compare them with a job description", "Explain the score: matched and missing skills"])
card(s, Inches(4.85), Inches(3.7), Inches(3.6), Inches(2.2), "The evidence",
     ["SkillSpan test: entity-level F1", "670 ads, 180 test CVs, recall@k", "Baselines: dictionary, keyword, embeddings"])
card(s, Inches(8.8), Inches(3.7), Inches(3.6), Inches(2.2), "The demo",
     ["Streamlit app: upload a CV PDF", "Paste a job ad, get score", "Runs locally, one command"])
textbox(s, Inches(0.9), Inches(6.35), Inches(11.5), Inches(0.4),
        "Ammar Mohamed   |   Discussion: Monday 28 December 2026", size=13, color=RGBColor(0x6B,0x75,0x80))

# ---------------------------------------------------------------- slide 2
s = add_slide(); heading(s, "The problem", "Why this is an NLP problem")
bullets(s, [
    "One opening, hundreds of CVs, one job description. The repetitive work is checking who mentions what.",
    "The same skill is written many ways: Python / python3 / sklearn / scikit-learn / SciKit Learn.",
    "A CV can fit an ad without sharing its exact words, and can share words without fitting.",
], top=Inches(1.7))
card(s, Inches(0.8), Inches(3.9), Inches(5.6), Inches(2.4), "Task 1 - entity extraction",
     ["Find skill mentions inside free text", "Gold standard: SkillSpan annotated spans",
      "Metric: entity-level precision / recall / F1"], accent=TEAL)
card(s, Inches(6.9), Inches(3.9), Inches(5.6), Inches(2.4), "Task 2 - matching",
     ["Rank job ads for a CV", "Metric: recall@k and MRR", "Baseline: keyword overlap over skills"], accent=ORANGE)
footer(s, "AIE241 NLP project", 2)

# ---------------------------------------------------------------- slide 3
s = add_slide(); heading(s, "Data", "Three public datasets, no registration")
card(s, Inches(0.8), Inches(1.7), Inches(3.8), Inches(3.9), "Resume Atlas  (MIT)",
     ["13,389 CVs, 43 job categories", "5,484 unique CVs after removing", "725 duplicates",
      "18 families shared with the ads", "", "huggingface.co/datasets/", "ahmedheakl/resume-atlas"])
card(s, Inches(4.8), Inches(1.7), Inches(3.8), Inches(3.9), "EMSCAD postings  (CC0)",
     ["17,880 job postings", "17,014 genuine, 2,408 usable", "family assigned from the title",
      "pool: 40 ads per family = 670", "", "huggingface.co/datasets/", "victor/real-or-fake-..."])
card(s, Inches(8.8), Inches(1.7), Inches(3.8), Inches(3.9), "SkillSpan  (CC-BY-4.0)",
     ["11,543 annotated sentences", "9,386 SKILL / KNOWLEDGE spans", "4,800 train / 3,174 dev /",
      "3,569 test sentences", "", "huggingface.co/datasets/", "jjzha/skillspan"])
textbox(s, Inches(0.8), Inches(5.85), Inches(11.8), Inches(0.6),
        "Split: 60 / 20 / 20 by family, duplicates removed first. Dev chooses the matching weight; test is used once.",
        size=14, color=TEAL, bold=True)
footer(s, "AIE241 NLP project", 3)

# ---------------------------------------------------------------- slide 4
s = add_slide(); heading(s, "Pipeline", "From raw text to an explained score")
stages = [("1. Clean", "mojibake, html,\nplaceholders"), ("2. Tokenise", "C++, C#, .NET,\nNode.js kept"),
          ("3. Sections", "skills, experience,\neducation"), ("4. Extract skills", "classifier +\nlexicon"),
          ("5. Score", "TF-IDF + skill\ncoverage"), ("6. Explain", "matched and\nmissing skills")]
x = Inches(0.55)
for i, (title, sub) in enumerate(stages):
    box = s.shapes.add_shape(5, x, Inches(2.1), Inches(1.85), Inches(1.5))
    box.fill.solid(); box.fill.fore_color.rgb = NAVY if i < 4 else TEAL
    box.line.fill.background()
    textbox(s, x + Inches(0.08), Inches(2.22), Inches(1.7), Inches(0.4), title, size=13, bold=True, color=WHITE)
    textbox(s, x + Inches(0.08), Inches(2.62), Inches(1.7), Inches(0.9), sub, size=11, color=RGBColor(0xD8,0xE6,0xEC))
    if i < len(stages) - 1:
        arrow = s.shapes.add_shape(13, x + Inches(1.88), Inches(2.7), Inches(0.22), Inches(0.3))
        arrow.fill.solid(); arrow.fill.fore_color.rgb = RGBColor(0xB8,0xC4,0xCC); arrow.line.fill.background()
    x += Inches(2.1)
card(s, Inches(0.55), Inches(4.0), Inches(6.1), Inches(2.4), "Extraction",
     ["Lexicon from SkillSpan train (2,178 entries)", "Token classifier: 24 features per token",
      "Valid BIO decoding, then a noise filter", "Baseline: dictionary longest match"])
card(s, Inches(6.85), Inches(4.0), Inches(5.9), Inches(2.4), "Matching",
     ["TF-IDF cosine (word 1-2 grams)", "word2vec average vector cosine", "Skill coverage of the ad",
      "Score = 0.5*coverage + 0.5*scaled cosine"])
footer(s, "AIE241 NLP project", 4)

# ---------------------------------------------------------------- slide 5
s = add_slide(); heading(s, "Preprocessing", "What the cleaning actually removes")
textbox(s, Inches(0.8), Inches(1.55), Inches(5.9), Inches(0.35), "RAW", size=13, bold=True, color=ORANGE)
textbox(s, Inches(0.8), Inches(1.9), Inches(5.9), Inches(1.5),
        "Title Insurance: National Commercial Coordinator / Paralegal -NYC #URL_e7c9057d5e6f0978...\n"
        "A large, very well run Title Insurance Company based out of NYC ...",
        size=12, color=GREY, font="Consolas")
textbox(s, Inches(6.95), Inches(1.55), Inches(5.6), Inches(0.35), "CLEANED", size=13, bold=True, color=TEAL)
textbox(s, Inches(6.95), Inches(1.9), Inches(5.6), Inches(1.5),
        "Title Insurance: National Commercial Coordinator / Paralegal -NYC\n"
        "A large, very well run Title Insurance Company based out of NYC ...",
        size=12, color=GREY, font="Consolas")
textbox(s, Inches(0.8), Inches(3.6), Inches(11.8), Inches(0.35), "TOKENS", size=13, bold=True, color=NAVY)
textbox(s, Inches(0.8), Inches(3.95), Inches(11.8), Inches(0.9),
        "['Title', 'Insurance', 'National', 'Commercial', 'Coordinator', 'Paralegal', 'NYC', 'A', 'large', ...]",
        size=12, color=GREY, font="Consolas")
bullets(s, [
    "The token pattern allows + # . - inside a word, so C++, C#, .NET and Node.js survive as one token.",
    "An alias table maps js -> javascript, sklearn -> scikit-learn, cpp -> c++, k8s -> kubernetes.",
    "Sections are found even when a header sits mid-line: \"... Node.js. Education Details\" starts a new section.",
], top=Inches(4.75), size=15, gap=0.6)
footer(s, "AIE241 NLP project", 5)

# ---------------------------------------------------------------- slide 6
s = add_slide(); heading(s, "Skill extraction", "Baseline versus the classifier")
card(s, Inches(0.8), Inches(1.65), Inches(5.7), Inches(4.3), "Baseline: dictionary lookup",
     ["Every annotated surface form in the SkillSpan training split", "becomes an entry (2,178 after cleaning).",
      "Greedy longest match over the tokens.", "", "Strength: precise on what it knows.",
      "Weakness: the lexicon covers only 37.4% of the", "surface forms in the test split."], accent=ORANGE, body_size=14)
card(s, Inches(6.8), Inches(1.65), Inches(5.7), Inches(4.3), "System: token classifier",
     ["24 features per token: word, two neighbours on each", "side, bigrams, trigram, shape, length, prefixes",
      "and suffixes, lexicon membership.", "",
      "Logistic regression over 5 BIO labels, trained on", "SkillSpan train only (93k tokens).",
      "Invalid I- tags are repaired during decoding."], accent=TEAL, body_size=14)
textbox(s, Inches(0.8), Inches(6.15), Inches(11.8), Inches(0.5),
        "On CVs and ads a span is kept only if it is a known skill or looks like a technology name; that filter is off during evaluation.",
        size=13, color=RGBColor(0x6B,0x75,0x80))
footer(s, "AIE241 NLP project", 6)

# ---------------------------------------------------------------- slide 7
s = add_slide(); heading(s, "Extraction results", "SkillSpan test, 3,569 sentences, entity-level")
table(s, [["method", "precision", "recall", "exact F1", "overlap F1"],
          ["dictionary lookup (baseline)", "0.192", "0.338", "0.244", "0.391"],
          ["token classifier (system)", "0.254", "0.260", "0.257", "0.534"]],
      Inches(0.8), Inches(1.7), Inches(7.6), Inches(1.5))
card(s, Inches(8.7), Inches(1.65), Inches(3.8), Inches(1.6), "Read it like this",
     ["Exact = span and type must match.", "Overlap = partial credit for boundaries."], body_size=12)
textbox(s, Inches(0.8), Inches(3.5), Inches(11.8), Inches(0.4),
        "Error profile (1,200-sentence slice):", size=15, bold=True, color=NAVY)
table(s, [["", "false positive", "unseen skill", "boundary", "missed known"],
          ["dictionary", "57.6%", "25.3%", "12.6%", "4.4%"],
          ["classifier", "29.5%", "32.5%", "24.4%", "13.7%"]],
      Inches(0.8), Inches(3.95), Inches(7.6), Inches(1.4), font=12, header_font=12)
textbox(s, Inches(8.7), Inches(3.95), Inches(3.8), Inches(1.6),
        "The dictionary fails on precision.\nThe classifier fails on vocabulary it has\nnever seen, and on span boundaries.",
        size=13, color=GREY)
textbox(s, Inches(0.8), Inches(5.7), Inches(11.8), Inches(0.8),
        "Same exact F1, much better overlap F1 (0.534 vs 0.391) and better precision: the classifier finds the right skill and misses the boundaries less.",
        size=14, color=TEAL, bold=True)
footer(s, "AIE241 NLP project", 7)

# ---------------------------------------------------------------- slide 8
s = add_slide(); heading(s, "Matching", "A controlled comparison")
bullets(s, [
    "Same CVs, same ads, same test split. Only the representation changes.",
    "Baseline: keyword overlap over extracted skills. Then TF-IDF, then word2vec, then a fusion.",
    "The fusion weight is chosen on dev (0.2, 0.3, 0.4 tested); the test split is used once.",
], top=Inches(1.65), size=16, gap=0.55)
table(s, [["dev: weight on skills", "R@1", "R@5", "MRR"],
          ["0.2 (chosen)", "0.189", "0.644", "0.377"],
          ["0.3", "0.178", "0.533", "0.344"],
          ["0.4", "0.172", "0.478", "0.323"]],
      Inches(0.8), Inches(3.55), Inches(6.0), Inches(1.7))
textbox(s, Inches(7.3), Inches(3.55), Inches(5.2), Inches(2.0),
        "Skill coverage alone is a weak ranker,\nand adding it to TF-IDF hurts.\n\nThat is a result, not a failure: a fitting\nCV often shares few exact skill strings\nwith the ad.",
        size=14, color=GREY)
footer(s, "AIE241 NLP project", 8)

# ---------------------------------------------------------------- slide 9
s = add_slide(); heading(s, "Matching results", "180 test CVs, 670 ads, 18 job families")
table(s, [["method", "R@1", "R@5", "R@10", "MRR"],
          ["keyword overlap (baseline)", "0.172", "0.622", "0.794", "0.362"],
          ["word2vec cosine", "0.472", "0.644", "0.756", "0.558"],
          ["TF-IDF cosine", "0.633", "0.806", "0.878", "0.714"],
          ["skills 0.2 + TF-IDF 0.8", "0.244", "0.633", "0.872", "0.416"],
          ["random ranking", "0.050", "0.250", "0.422", "0.168"]],
      Inches(0.8), Inches(1.75), Inches(7.4), Inches(2.6), font=13)
s.shapes.add_picture("reports/fig_matching_methods.png", Inches(8.5), Inches(1.7), width=Inches(4.3))
textbox(s, Inches(0.8), Inches(4.7), Inches(11.8), Inches(1.6),
        "TF-IDF wins by a wide margin: 0.633 against 0.172 for the keyword baseline and 0.472 for embeddings.\n"
        "Embeddings are second, which is what we expected: they generalise but blur specific tools.\n"
        "Top-1 family accuracy 0.633; the confusions are systematic (Data Science -> Health, Advocate -> HR/PMO).",
        size=14, color=GREY)
footer(s, "AIE241 NLP project", 9)

# ---------------------------------------------------------------- slide 10
s = add_slide(); heading(s, "One CV, one ad, traced", "This is the example to follow in the discussion")
card(s, Inches(0.8), Inches(1.6), Inches(5.7), Inches(2.2), "The CV (student, junior ML)",
     ["Skills: Python, pandas, numpy, scikit-learn, PyTorch,", "SQL, Git, Docker, REST APIs, NLTK, spaCy",
      "Experience: text classification, 40k tickets", "Education: BSc Computer Science, 2028"], body_size=12)
card(s, Inches(6.8), Inches(1.6), Inches(5.7), Inches(2.2), "The ad (Data Scientist)",
     ["Requirements: Python, SQL, scikit-learn,", "machine learning, statistics,",
      "data visualisation, communication", "NLP is a plus"], body_size=12)
table(s, [["signal", "value", "meaning"],
          ["skill coverage", "0.60 (3 of 5)", "python, scikit-learn, sql found"],
          ["TF-IDF cosine", "0.329", "the two texts share the ad's wording"],
          ["word2vec cosine", "0.749", "close meaning, not just words"],
          ["match score", "0.77", "strong match"]],
      Inches(0.8), Inches(4.0), Inches(7.6), Inches(2.2), font=12, header_font=12)
card(s, Inches(8.7), Inches(4.0), Inches(3.8), Inches(2.2), "Control",
     ["Same CV against a recruiter ad:", "score 0.02", "Missing: pandas, statistics"], accent=ORANGE, body_size=12)
footer(s, "AIE241 NLP project", 10)

# ---------------------------------------------------------------- slide 11
s = add_slide(); heading(s, "What we learned", "Three findings we can defend")
card(s, Inches(0.8), Inches(1.7), Inches(3.8), Inches(3.3), "1. Learned beats dictionary",
     ["Overlap F1 0.534 vs 0.391.", "Precision 0.254 vs 0.192.", "Same exact F1.",
      "The gain is in finding the skill,", "not in the exact boundaries."], accent=TEAL, body_size=13)
card(s, Inches(4.8), Inches(1.7), Inches(3.8), Inches(3.3), "2. Lexical beats embeddings",
     ["TF-IDF R@1 0.633", "word2vec R@1 0.472", "keyword baseline R@1 0.172",
      "On this data, exact wording", "still carries the most signal."], accent=NAVY, body_size=13)
card(s, Inches(8.8), Inches(1.7), Inches(3.8), Inches(3.3), "3. Skills explain, not rank",
     ["Adding coverage to the ranker", "lowered R@1 from 0.633 to 0.244.",
      "But it is what makes the score", "readable: matched and missing", "skills next to a number."], accent=ORANGE, body_size=13)
textbox(s, Inches(0.8), Inches(5.3), Inches(11.8), Inches(1.0),
        "Limits: CV text is pre-normalised in the dataset, SkillSpan annotates job ads rather than CVs, and family labels come from title rules.",
        size=14, color=GREY)
footer(s, "AIE241 NLP project", 11)

# ---------------------------------------------------------------- slide 12
s = add_slide(); heading(s, "Demo and next steps", "What runs, and what we would do next")
card(s, Inches(0.8), Inches(1.7), Inches(5.7), Inches(3.2), "The demo",
     ["python -m cvmatcher.train   (downloads data, trains, 40s)", "",
      "streamlit run app.py   -> upload a CV PDF, paste an ad", "",
      "python demo.py   -> the same without Streamlit", "",
      "Notebook: full pipeline, evaluation, error analysis"], body_size=13)
card(s, Inches(6.8), Inches(1.7), Inches(5.7), Inches(3.2), "Next steps",
     ["A stronger tagger (BiLSTM or a small transformer)", "A CV-annotated corpus instead of job ads",
      "Learning to rank instead of a hand-set weight", "Better PDF layout parsing for real CVs"],
     accent=TEAL, body_size=13)
textbox(s, Inches(0.8), Inches(5.2), Inches(11.8), Inches(1.2),
        "Thanks. Questions, and then the live demo with a CV from the teaching team.",
        size=20, bold=True, color=NAVY)
footer(s, "AIE241 NLP project", 12)

prs.save("report/AIE241_CV_Matcher_slides.pptx")
print("saved", len(prs.slides.__iter__.__self__._sldIdLst), "slides")
