"""Streamlit demo: upload a CV, paste a job description, see the match.

    streamlit run app.py
"""
import io

import streamlit as st

from cvmatcher.examples import EXAMPLE_CV, EXAMPLE_JOB
from cvmatcher.match import Matcher
from cvmatcher.text import split_sections

st.set_page_config(page_title="AI CV Analyzer & Job Matcher", page_icon="CV", layout="wide")


@st.cache_resource
def load_matcher():
    return Matcher.load("models")


def read_upload(uploaded):
    if uploaded is None:
        return ""
    if uploaded.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(uploaded.read()))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return uploaded.read().decode("utf-8", "ignore")


def chips(items, colour):
    if not items:
        st.caption("none")
        return
    st.markdown(" ".join(
        "<span style='background:%s;padding:3px 8px;border-radius:10px;margin:2px;"
        "display:inline-block;font-size:0.85em'>%s</span>" % (colour, item)
        for item in sorted(items)), unsafe_allow_html=True)



demo_mode = st.query_params.get("demo") == "1"

st.title("AI-Powered CV Analyzer and Intelligent Job Matching")
st.caption("Upload a CV, paste a job description, get a match score and the skills that are missing.")

try:
    matcher = load_matcher()
except Exception:
    st.error("No trained models found. Run `python -m cvmatcher.train` first.")
    st.stop()

left, right = st.columns(2)
with left:
    uploaded = st.file_uploader("CV file (PDF or TXT)", type=["pdf", "txt"])
    cv_paste = st.text_area("...or paste the CV text here", height=180,
                            value=EXAMPLE_CV if demo_mode else "")
with right:
    job_text = st.text_area("Job description", height=340,
                            value=EXAMPLE_JOB if demo_mode else "",
                            placeholder="Paste the job advertisement here ...")

cv_text = read_upload(uploaded) or cv_paste

clicked = st.button("Analyze match", type="primary")
if (clicked or demo_mode) and cv_text.strip() and job_text.strip():
    result = matcher.analyze(cv_text, job_text)
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("Match score", "%.0f%%" % (100 * result["score"]), matcher.band(result["score"]))
    col2.metric("Skill coverage", "%.0f%%" % (100 * result["coverage"]),
                "%d of %d skills" % (len(result["matched"]), len(result["job_skills"])))
    col3.metric("Text similarity", "%.2f" % result["lexical"], "TF-IDF cosine")
    st.progress(min(result["score"], 1.0))

    st.subheader("Matched skills")
    chips(result["matched"], "#d6f0d6")
    st.subheader("Missing skills")
    chips(result["missing"], "#f8d7d7")

    with st.expander("What the parser found in the CV"):
        for name, body in split_sections(cv_text).items():
            st.markdown("**%s** (%d characters)" % (name, len(body)))
            st.text(body[:600])

    with st.expander("All skills detected in the CV (%d)" % len(result["cv_skills"])):
        st.write(", ".join(sorted(result["cv_skills"])))
elif not (cv_text.strip() and job_text.strip()):
    st.info("Add a CV and a job description, then press **Analyze match**.")
