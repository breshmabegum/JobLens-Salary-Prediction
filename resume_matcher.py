"""In-memory Resume Parser, Live Job Matcher & Skill-Gap Analyzer for JobLens.

Supports PDF, DOCX, and TXT resumes strictly in memory (zero files saved to disk,
zero paid API keys required). Uses the same canonical skill taxonomy as
live_jobs_fetcher.py so resume skills match live postings apples-to-apples.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from typing import Any

import pandas as pd

from live_jobs_fetcher import SKILL_PATTERNS

# Extra resume-friendly canonical skills to capture fresher/analyst/ML resumes accurately
EXTRA_RESUME_SKILLS: list[tuple[str, str]] = [
    ("Power BI", r"\bpower\s*bi\b|\bdax\b|\bpower query\b"),
    ("Tableau", r"\btableau\b"),
    ("Scikit-learn", r"\bscikit[- ]?learn\b|\bsklearn\b"),
    ("Streamlit", r"\bstreamlit\b"),
    ("Gradio", r"\bgradio\b"),
    ("Hugging Face", r"\bhugging\s*face\b|\bsentence[- ]?transformers\b|\btransformers\.js\b"),
    ("RAG / LangChain", r"\brag\b|\blangchain\b|\blanggraph\b|\bvector db\b|\bchromadb\b|\bfaiss\b"),
    ("PyTorch / TensorFlow", r"\bpytorch\b|\btensorflow\b|\bkeras\b"),
    ("EDA & Feature Eng.", r"\beda\b|\bfeature engineering\b|\bexploratory data analysis\b|\bdata cleaning\b"),
    ("MySQL / PostgreSQL", r"\bmysql\b|\bpostgresql\b|\bpostgres\b|\bwindow functions\b|\bctes?\b"),
    ("FastAPI / Flask / Django", r"\bfastapi\b|\bflask\b|\bdjango\b"),
]

# Weighted skill signatures for ranking best-fit roles among the 12 JobLens ML categories
ROLE_SIGNATURES: dict[str, list[str]] = {
    "Data Analyst": ["SQL", "Python", "Data Visualization", "Power BI", "Tableau", "Excel", "Pandas / NumPy", "Statistics", "EDA & Feature Eng.", "MySQL / PostgreSQL"],
    "Data Scientist": ["Python", "SQL", "Machine Learning", "Statistics", "Scikit-learn", "Pandas / NumPy", "Deep Learning", "NLP", "EDA & Feature Eng.", "Data Visualization"],
    "AI Engineer": ["Python", "AI / GenAI", "RAG / LangChain", "Hugging Face", "Deep Learning", "NLP", "PyTorch / TensorFlow", "Streamlit", "Gradio", "FastAPI / Flask / Django"],
    "Machine Learning Engineer": ["Python", "Machine Learning", "Deep Learning", "PyTorch / TensorFlow", "Scikit-learn", "Docker", "Kubernetes", "AWS", "Spark / Big Data", "CI/CD"],
    "Business Analyst": ["SQL", "Excel", "Data Visualization", "Power BI", "Tableau", "Product Mgmt", "Statistics", "EDA & Feature Eng."],
    "Cloud Engineer": ["AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform", "CI/CD", "Python", "Git"],
    "DevOps Engineer": ["Docker", "Kubernetes", "CI/CD", "Terraform", "AWS", "Azure", "GCP", "Git", "Python"],
    "Cybersecurity Analyst": ["Security / SIEM", "Python", "AWS", "Azure", "Docker", "Kubernetes"],
    "Backend Developer": ["Python", "Java", "Node.js", "Go", "REST / GraphQL", "SQL", "FastAPI / Flask / Django", "Docker", "Git"],
    "Frontend Developer": ["JavaScript", "TypeScript", "React", "Git", "REST / GraphQL"],
    "Software Engineer": ["Python", "Java", "JavaScript", "TypeScript", "React", "Node.js", "Go", "C++ / Rust", "Git", "SQL", "Docker"],
    "Product Manager": ["Product Mgmt", "Data Visualization", "SQL", "Excel", "Statistics", "AI / GenAI"],
}


def extract_text_from_upload(file_bytes: bytes, filename: str) -> tuple[str, str | None]:
    """Extract plain text from uploaded PDF, DOCX, or TXT bytes in memory."""
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        try:
            try:
                from pypdf import PdfReader
            except ImportError:
                from PyPDF2 import PdfReader

            reader = PdfReader(io.BytesIO(file_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages).strip()
            if not text:
                return "", "No selectable text found in PDF (it may be a scanned image)."
            return text, None
        except ImportError:
            return "", "Missing dependency `pypdf`. Please install requirements."
        except Exception as exc:
            return "", f"Could not read PDF: {exc}"

    if name.endswith(".docx"):
        try:
            from docx import Document

            doc = Document(io.BytesIO(file_bytes))
            parts = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    parts.append(" | ".join(cell.text.strip() for cell in row.cells if cell.text.strip()))
            text = "\n".join(parts).strip()
            if not text:
                return "", "DOCX file appears to be empty."
            return text, None
        except ImportError:
            return "", "Missing dependency `python-docx`. Please install requirements."
        except Exception as exc:
            return "", f"Could not read DOCX: {exc}"

    if name.endswith((".txt", ".md")):
        try:
            return file_bytes.decode("utf-8", errors="ignore").strip(), None
        except Exception as exc:
            return "", f"Could not read text file: {exc}"

    return "", "Unsupported file type. Please upload a PDF, DOCX, or TXT resume."


def extract_resume_skills(text: str) -> list[str]:
    """Extract canonical skills matching JobLens' live job taxonomy."""
    low = (text or "").lower()
    skills: list[str] = []
    seen: set[str] = set()
    for label, pattern in SKILL_PATTERNS + EXTRA_RESUME_SKILLS:
        if label not in seen and re.search(pattern, low):
            skills.append(label)
            seen.add(label)
    return skills


def estimate_experience_years(text: str) -> int:
    """Heuristically estimate years of experience (safe fresher default = 0)."""
    low = (text or "").lower()
    matches = re.findall(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?", low)
    vals = [int(m) for m in matches if 0 <= int(m) <= 25]
    # Filter out obvious non-experience numbers like "30 days" / "80 hours" (already excluded by years/yrs)
    if vals:
        return min(max(vals), 20)
    if re.search(r"\bintern(ship)?\b|\bfresher\b|\bentry[- ]level\b|\bgraduate\b", low):
        return 0
    return 0


def detect_education(text: str) -> str:
    low = (text or "").lower()
    if re.search(r"\bph\.?d\b|\bdoctorate\b", low):
        return "PhD"
    if re.search(r"\bm\.?tech\b|\bmaster(?:'s|\s+of)?\b|\bm\.?sc\b|\bmba\b|\bmca\b|\bm\.s\.(?!\w)|\bpost\s*graduate\b", low):
        return "Master"
    if re.search(r"\bb\.?tech\b|\bb\.?e\.(?!\w)|\bbachelor(?:'s|\s+of)?\b|\bb\.?sc\b|\bbca\b|\bb\.?com\b", low):
        return "Bachelor"
    if re.search(r"\bdiploma\b", low):
        return "Diploma"
    return "Bachelor"


def estimate_certifications_count(text: str) -> int:
    low = (text or "").lower()
    # Count bullets under Certifications heading if present
    cert_section = re.search(
        r"certifications?.*?\n(.*?)(?:\n\s*(?:education|experience|projects|skills|summary|declaration)\b|\Z)",
        text or "",
        flags=re.IGNORECASE | re.DOTALL,
    )
    if cert_section:
        lines = [ln.strip() for ln in cert_section.group(1).splitlines() if len(ln.strip()) > 6]
        if lines:
            return min(len(lines), 5)
    keywords = re.findall(r"\b(certified|certificate|certification)\b", low)
    return min(len(keywords), 5)


def rank_roles_for_skills(skills: list[str], text: str = "") -> list[dict[str, Any]]:
    """Rank all 12 JobLens ML roles against the candidate's extracted skills."""
    skill_set = set(skills)
    low_text = (text or "").lower()
    ranked: list[dict[str, Any]] = []
    for role, sig in ROLE_SIGNATURES.items():
        matched = [s for s in sig if s in skill_set]
        pct = len(matched) / len(sig) * 100 if sig else 0.0
        # Slight boost if role name appears verbatim in resume
        if role.lower() in low_text:
            pct = min(100.0, pct + 10.0)
        ranked.append(
            {
                "role": role,
                "fit_score": round(pct, 1),
                "matched_count": len(matched),
                "total_sig": len(sig),
                "matched_skills": matched,
                "missing_skills": [s for s in sig if s not in skill_set],
            }
        )
    ranked.sort(key=lambda r: (r["fit_score"], r["matched_count"]), reverse=True)
    return ranked


def parse_resume_profile(text: str) -> dict[str, Any]:
    """Build structured candidate profile from raw resume text."""
    skills = extract_resume_skills(text)
    core_skill_labels = {label for label, _ in SKILL_PATTERNS}
    core_skills = [s for s in skills if s in core_skill_labels]
    role_rankings = rank_roles_for_skills(skills, text)
    top_roles = [r["role"] for r in role_rankings[:3]]
    return {
        "skills": skills,
        "core_skills": core_skills,
        "skills_count": len(skills),
        "experience_years": estimate_experience_years(text),
        "education_level": detect_education(text),
        "certifications": estimate_certifications_count(text),
        "role_rankings": role_rankings,
        "top_role": top_roles[0] if top_roles else "Data Analyst",
        "top_roles": top_roles,
        "word_count": len((text or "").split()),
    }


def score_jobs_against_resume(
    jobs_df: pd.DataFrame,
    profile: dict[str, Any],
    prefer_india: bool = True,
) -> pd.DataFrame:
    """Score every live job posting 0-100% against the parsed resume profile."""
    if jobs_df.empty:
        return pd.DataFrame()

    resume_core = set(profile.get("core_skills") or [])
    resume_all = set(profile.get("skills") or [])
    top_role = profile.get("top_role", "")
    top_3 = set(profile.get("top_roles") or [])

    # Also allow matching extra skills directly against job title
    scores: list[float] = []
    matched_lists: list[str] = []
    missing_lists: list[str] = []
    overlap_counts: list[int] = []

    for _, row in jobs_df.iterrows():
        job_skills_raw = str(row.get("skills") or "")
        job_skills = [s.strip() for s in job_skills_raw.split(",") if s.strip()]
        job_title_low = str(row.get("title") or "").lower()
        role_cat = str(row.get("role_category") or "")
        region = str(row.get("region_group") or "")

        if job_skills:
            job_set = set(job_skills)
            matched = [s for s in job_skills if s in resume_core or s in resume_all]
            missing = [s for s in job_skills if s not in resume_core and s not in resume_all]
            skill_score = len(matched) / len(job_set) * 100.0
        else:
            # Fallback: scan resume keywords inside job title
            matched = [s for s in sorted(resume_core) if s.lower() in job_title_low]
            missing = []
            skill_score = 45.0 if matched else 10.0

        # Role alignment score
        if role_cat == top_role:
            role_score = 100.0
        elif role_cat in top_3:
            role_score = 72.0
        elif role_cat != "Other Tech Role":
            role_score = 35.0
        else:
            role_score = 15.0

        # Optional region relevance bonus
        if prefer_india:
            if region == "India / Hyderabad":
                region_score = 100.0
            elif region == "Remote (Worldwide / APAC)":
                region_score = 80.0
            else:
                region_score = 35.0
            total = 0.60 * skill_score + 0.25 * role_score + 0.15 * region_score
        else:
            total = 0.70 * skill_score + 0.30 * role_score

        scores.append(round(float(total), 1))
        matched_lists.append(", ".join(matched) if matched else "—")
        missing_lists.append(", ".join(missing[:6]) if missing else "None")
        overlap_counts.append(len(matched))

    out = jobs_df.copy()
    out["match_score"] = scores
    out["matched_count"] = overlap_counts
    out["matched_skills"] = matched_lists
    out["missing_skills"] = missing_lists
    out = out.sort_values(
        by=["match_score", "matched_count", "published_at"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return out


def compute_skill_gap(
    jobs_df: pd.DataFrame,
    profile: dict[str, Any],
    top_n: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (have_df, missing_df) ranked by live market demand."""
    resume_skills = set(profile.get("skills") or [])
    counter: Counter[str] = Counter()
    if not jobs_df.empty and "skills" in jobs_df.columns:
        for val in jobs_df["skills"].dropna().astype(str):
            for item in val.split(","):
                s = item.strip()
                if s:
                    counter[s] += 1

    total_jobs = max(len(jobs_df), 1)
    have_rows, miss_rows = [], []
    for skill, count in counter.most_common():
        row = {
            "Skill": skill,
            "Live Jobs": count,
            "Market Share (%)": round(count / total_jobs * 100, 1),
        }
        if skill in resume_skills:
            have_rows.append(row)
        else:
            miss_rows.append(row)

    return pd.DataFrame(have_rows[:top_n]), pd.DataFrame(miss_rows[:top_n])
