"""Command-line demo (works without Streamlit).

    python demo.py --cv my_cv.txt --job job_ad.txt
"""
import argparse
import sys
from pathlib import Path

from cvmatcher.examples import EXAMPLE_CV, EXAMPLE_JOB
from cvmatcher.match import Matcher



def main():
    parser = argparse.ArgumentParser(description="Match a CV against a job description.")
    parser.add_argument("--cv", help="path to a .txt CV (default: built-in example)")
    parser.add_argument("--job", help="path to a .txt job description (default: built-in example)")
    args = parser.parse_args()

    matcher = Matcher.load(Path("models"))
    cv_text = Path(args.cv).read_text(encoding="utf-8") if args.cv else EXAMPLE_CV
    job_text = Path(args.job).read_text(encoding="utf-8") if args.job else EXAMPLE_JOB

    result = matcher.analyze(cv_text, job_text)
    print("match score : %.2f (%s)" % (result["score"], matcher.band(result["score"])))
    print("coverage    : %.2f  (%d of %d job skills found)"
          % (result["coverage"], len(result["matched"]), len(result["job_skills"])))
    print("tf-idf      : %.3f | word2vec: %.3f" % (result["lexical"], result["semantic"]))
    print("sections    :", ", ".join(result["sections"].keys()))
    print("matched     :", ", ".join(sorted(result["matched"])) or "-")
    print("missing     :", ", ".join(sorted(result["missing"])) or "-")
    return 0


if __name__ == "__main__":
    sys.exit(main())
