"""Downloading and loading the three public datasets."""
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SOURCES = {
    # Resume Atlas: 13,389 CVs with 43 job categories (MIT licence)
    "resume_atlas_train.csv": "https://huggingface.co/datasets/ahmedheakl/resume-atlas/resolve/main/train.csv",
    # EMSCAD: 17,880 job postings with title/description/requirements (CC0)
    "fake_job_postings.csv": "https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv",
    # SkillSpan: job-posting sentences annotated with SKILL / KNOWLEDGE spans (CC-BY-4.0)
    "skillspan_train.json": "https://huggingface.co/datasets/jjzha/skillspan/resolve/main/train.json",
    "skillspan_dev.json": "https://huggingface.co/datasets/jjzha/skillspan/resolve/main/dev.json",
    "skillspan_test.json": "https://huggingface.co/datasets/jjzha/skillspan/resolve/main/test.json",
}

CATEGORY_TO_FAMILY = {
    "Data Science": "Data Science", "Java Developer": "Java Developer",
    "Python Developer": "Python Developer", "DevOps": "DevOps Engineer",
    "Web Designing": "Web Designing", "React Developer": "Web Designing",
    "Human Resources": "HR", "Testing": "Testing", "PMO": "PMO",
    "Business Analyst": "Business Analyst", "DotNet Developer": "DotNet Developer",
    "SAP Developer": "SAP Developer", "ETL Developer": "ETL Developer",
    "Network Security Engineer": "Network Security Engineer",
    "Database": "Database", "SQL Developer": "Database",
    "Mechanical Engineer": "Mechanical Engineer", "Operations Manager": "Operations Manager",
    "Advocate": "Advocate", "Health and Fitness": "Health and fitness",
}

FAMILY_RULES = [
    ("Data Science", r"data scien|machine learning|data analyst|data engineer"),
    ("Java Developer", r"\bjava\b(?!script)"),
    ("Python Developer", r"python"),
    ("DevOps Engineer", r"devops|site reliability"),
    ("Web Designing", r"web design|front.?end|ui/ux|ux designer|web developer"),
    ("HR", r"human resources|recruiter|talent acquisition|hr manager|hr specialist|hr generalist|hr business partner"),
    ("Mechanical Engineer", r"mechanical engineer"),
    ("ETL Developer", r"\betl\b|informatica"),
    ("Operations Manager", r"operations manager"),
    ("Database", r"database administrator|\bdba\b|sql server"),
    ("Business Analyst", r"business analyst|business systems analyst"),
    ("DotNet Developer", r"\.net\b|dotnet|c#"),
    ("Automation Testing", r"automation (test|qa)|selenium|qa automation"),
    ("Network Security Engineer", r"security engineer|network security|information security"),
    ("SAP Developer", r"\bsap\b"),
    ("Advocate", r"attorney|paralegal|legal counsel"),
    ("Testing", r"\bqa\b|quality assurance|test engineer|tester"),
    ("PMO", r"\bpmo\b|project manager|program manager"),
    ("Health and fitness", r"fitness|personal trainer|registered nurse|nurse"),
]


def download_all(data_dir=DATA_DIR, verbose=True):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = data_dir / name
        if path.exists() and path.stat().st_size > 1000:
            if verbose:
                print("[skip] %s (%.1f MB)" % (name, path.stat().st_size / 1e6))
            continue
        if verbose:
            print("[get ] %s ..." % name)
        urllib.request.urlretrieve(url, path)
    return data_dir


def load_cvs(data_dir=DATA_DIR):
    """CVs that belong to one of the job families we can also find ads for."""
    cvs = pd.read_csv(Path(data_dir) / "resume_atlas_train.csv")
    cvs.columns = ["category", "text"]
    cvs["cv_id"] = ["CV%05d" % i for i in range(len(cvs))]
    cvs["family"] = cvs["category"].map(CATEGORY_TO_FAMILY)
    return cvs[cvs["family"].notna()].reset_index(drop=True)


def load_ads(data_dir=DATA_DIR):
    """Genuine EMSCAD ads, each assigned to one job family from its title."""
    ads = pd.read_csv(Path(data_dir) / "fake_job_postings.csv")
    ads = ads[ads["fraudulent"] == 0].copy()

    def ad_text(row):
        parts = [row.get("title"), row.get("company_profile"), row.get("description"),
                 row.get("requirements"), row.get("benefits")]
        return " ".join(str(p) for p in parts if isinstance(p, str) and p.strip())

    ads["ad_text"] = ads.apply(ad_text, axis=1)
    ads = ads[ads["ad_text"].str.len() > 150].copy()
    title = ads["title"].fillna("").str.lower()
    ads["family"] = pd.Series(index=ads.index, dtype=object)
    for name, pattern in FAMILY_RULES:
        hit = title.str.contains(pattern, regex=True, na=False) & ads["family"].isna()
        ads.loc[hit, "family"] = name
    return ads[ads["family"].notna()].reset_index(drop=True)
