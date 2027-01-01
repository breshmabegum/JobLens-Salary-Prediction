"""Live job market & FX data fetcher for JobLens.

Fetches real-time job postings from free, zero-key public APIs:
  - Remotive  (https://remotive.com/api/remote-jobs)
  - Jobicy    (https://jobicy.com/api/v2/remote-jobs)
  - Arbeitnow (https://www.arbeitnow.com/api/job-board-api)
And live USD exchange rates from:
  - Open ER-API (https://open.er-api.com/v6/latest/USD)

Optional:
  - Adzuna API if ADZUNA_APP_ID and ADZUNA_APP_KEY are provided.

Can be imported by Streamlit or executed via CLI / GitHub Actions:
    python live_jobs_fetcher.py --update-snapshot
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

USER_AGENT = "JobLens-Live-Tracker/2.0 (https://github.com/breshmabegum/JobLens-Salary-Prediction)"
IST = timezone(timedelta(hours=5, minutes=30))

DEFAULT_FX_RATES: dict[str, float] = {
    "USD": 1.0,
    "INR": 84.5,
    "EUR": 0.92,
    "GBP": 0.79,
    "CAD": 1.38,
    "AUD": 1.52,
    "SGD": 1.34,
    "SEK": 10.6,
    "CHF": 0.88,
}

SKILL_PATTERNS: list[tuple[str, str]] = [
    ("Python", r"\bpython\b"),
    ("SQL", r"\bsql\b|\bpostgresql\b|\bpostgres\b|\bmysql\b|\btsql\b"),
    ("Machine Learning", r"\bmachine learning\b|\bml\b|\bscikit-learn\b|\bsklearn\b"),
    ("AI / GenAI", r"\bgenai\b|\bgenerative ai\b|\bllm\b|\brag\b|\bopenai\b|\blangchain\b"),
    ("Deep Learning", r"\bdeep learning\b|\bpytorch\b|\btensorflow\b|\bkeras\b"),
    ("NLP", r"\bnlp\b|\bnatural language\b|\btransformers\b"),
    ("Pandas / NumPy", r"\bpandas\b|\bnumpy\b"),
    ("Data Visualization", r"\bpower bi\b|\btableau\b|\blooker\b|\bmatplotlib\b|\bplotly\b"),
    ("Excel", r"\bexcel\b|\bpivot table\b"),
    ("Spark / Big Data", r"\bspark\b|\bpyspark\b|\bhadoop\b|\bdatabricks\b"),
    ("Airflow / dbt", r"\bairflow\b|\bdbt\b"),
    ("Snowflake / BigQuery", r"\bsnowflake\b|\bbigquery\b|\bredshift\b"),
    ("AWS", r"\baws\b|\bamazon web services\b|\bsagemaker\b"),
    ("Azure", r"\bazure\b"),
    ("GCP", r"\bgcp\b|\bgoogle cloud\b"),
    ("Docker", r"\bdocker\b"),
    ("Kubernetes", r"\bkubernetes\b|\bk8s\b"),
    ("Terraform", r"\bterraform\b|\biac\b"),
    ("CI/CD", r"\bci/cd\b|\bgithub actions\b|\bjenkins\b|\bgitlab\b"),
    ("Git", r"\bgit\b|\bgithub\b"),
    ("JavaScript", r"\bjavascript\b|(?<!\.)\bjs\b"),
    ("TypeScript", r"\btypescript\b"),
    ("React", r"\breact\b|\bnext\.js\b|\bnextjs\b"),
    ("Node.js", r"\bnode\.?js\b|\bexpress\b"),
    ("Java", r"\bjava\b|\bspring boot\b"),
    ("Go", r"\bgolang\b|\bgo developer\b"),
    ("C++ / Rust", r"\bc\+\+\b|\brust\b"),
    ("REST / GraphQL", r"\brest api\b|\bgraphql\b|\bfastapi\b|\bdjango\b|\bflask\b"),
    ("Kafka", r"\bkafka\b|\bstreaming\b"),
    ("Security / SIEM", r"\bcybersecurity\b|\bsiem\b|\bsoc\b|\bpenetration\b|\biso 27001\b|\bzero trust\b"),
    ("Product Mgmt", r"\bproduct management\b|\broadmap\b|\bagile\b|\bscrum\b"),
    ("Statistics", r"\bstatistics\b|\ba/b testing\b|\bhypothesis\b"),
]

ROLE_RULES: list[tuple[str, str]] = [
    ("AI Engineer", r"\bai engineer\b|\bgenai\b|\bllm engineer\b|\bartificial intelligence\b|\bai researcher\b"),
    ("Machine Learning Engineer", r"\bmachine learning\b|\bml engineer\b|\bmlops\b|\bdeep learning\b"),
    ("Data Scientist", r"\bdata scientist\b|\bapplied scientist\b|\bdecision scientist\b"),
    ("Data Analyst", r"\bdata analyst\b|\bbi analyst\b|\bmarketing analyst\b|\bfinancial analyst\b|\banalytics engineer\b"),
    ("Business Analyst", r"\bbusiness analyst\b|\bsystems analyst\b|\bproduct analyst\b"),
    ("Cloud Engineer", r"\bcloud engineer\b|\bcloud architect\b|\bsolution[s]? architect\b|\bplatform engineer\b"),
    ("DevOps Engineer", r"\bdevops\b|\bsre\b|\bsite reliability\b|\binfrastructure engineer\b"),
    ("Cybersecurity Analyst", r"\bsecurity\b|\bcyber\b|\binfosec\b|\bappsec\b|\bsoc analyst\b|\bpentest\b"),
    ("Product Manager", r"\bproduct manager\b|\bproduct owner\b|\bhead of product\b|\bgroup pm\b"),
    ("Frontend Developer", r"\bfront[- ]?end\b|\breact\b|\bvue\b|\bangular\b|\bui engineer\b|\bui developer\b"),
    ("Backend Developer", r"\bback[- ]?end\b|\bapi engineer\b|\bjava developer\b|\bgolang\b|\bpython developer\b|\bnode\.?js\b"),
    ("Software Engineer", r"\bsoftware engineer\b|\bsoftware developer\b|\bfull[- ]?stack\b|\bmobile\b|\bios\b|\bandroid\b|\bengineer\b|\bdeveloper\b"),
]

SNAPSHOT_COLS = [
    "job_id",
    "source",
    "title",
    "role_category",
    "company",
    "location",
    "region_group",
    "remote",
    "job_type",
    "experience_level",
    "salary_raw",
    "salary_min_usd",
    "salary_max_usd",
    "salary_mid_usd",
    "salary_currency",
    "skills",
    "published_at",
    "url",
    "fetched_at",
]


def classify_region(location: str, title: str = "", source: str = "") -> str:
    """Tag jobs by apply eligibility so India/Hyderabad seekers can filter fast."""
    if source.lower().startswith("adzuna (in)"):
        return "India / Hyderabad"
    blob = f"{location or ''} {title or ''}".lower()
    if re.search(
        r"\bindia\b|\bhyderabad\b|\bbengaluru\b|\bbangalore\b|\bpune\b|\bchennai\b|\bmumbai\b|\bdelhi\b|\bnoida\b|\bgurgaon\b|\bgurugram\b|\bkolkata\b|\bsecunderabad\b",
        blob,
    ):
        return "India / Hyderabad"
    if re.search(r"\bworldwide\b|\banywhere\b|\bglobal\b|\bapac\b|\basia\b|\binternational\b", blob):
        return "Remote (Worldwide / APAC)"
    if re.search(
        r"\busa\b|\bunited states\b|\bus only\b|\bcanada\b|\bnorth america\b|\bamericas\b|\blatam\b|\bbrazil\b|\bmexico\b|\bnew york\b|\bsan francisco\b|\bcalifornia\b|\btexas\b",
        blob,
    ):
        return "USA / Americas"
    if re.search(
        r"\beurope\b|\bemea\b|\buk\b|\bunited kingdom\b|\blondon\b|\bgermany\b|\bberlin\b|\bmunich\b|\bfrankfurt\b|\bhamburg\b|\bdüsseldorf\b|\bköln\b|\bhannover\b|\bparis\b|\bfrance\b|\btoulouse\b|\bnetherlands\b|\bamsterdam\b|\bswitzerland\b|\bzurich\b|\bzürich\b|\bpoland\b|\bspain\b|\bitaly\b|\bsweden\b|\bireland\b|\baustria\b|\bbelgium\b|\bbristol\b",
        blob,
    ):
        return "Europe / UK"
    return "Other International"


def _strip_html(text: str | None) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", str(text))
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_role(title: str) -> str:
    t = (title or "").lower()
    for role, pattern in ROLE_RULES:
        if re.search(pattern, t):
            return role
    return "Other Tech Role"


def extract_skills(title: str, tags: list[str] | None = None, description: str = "") -> list[str]:
    blob = " ".join([title or "", " ".join(tags or []), (description or "")[:2500]]).lower()
    found = [label for label, pattern in SKILL_PATTERNS if re.search(pattern, blob)]
    # Keep up to 10 cleanest canonical skills
    return found[:10]


def infer_currency(text: str, default: str = "USD") -> str:
    t = (text or "").upper()
    if "₹" in (text or "") or "INR" in t or "RS." in t or "LPA" in t:
        return "INR"
    if "€" in (text or "") or "EUR" in t:
        return "EUR"
    if "£" in (text or "") or "GBP" in t:
        return "GBP"
    if "CA$" in (text or "") or "CAD" in t:
        return "CAD"
    if "A$" in (text or "") or "AUD" in t:
        return "AUD"
    if "SGD" in t or "S$" in (text or ""):
        return "SGD"
    if "CHF" in t:
        return "CHF"
    if "SEK" in t:
        return "SEK"
    return default


def to_usd(amount: float | None, currency: str, fx_rates: dict[str, float]) -> float | None:
    if amount is None or amount <= 0:
        return None
    rate = fx_rates.get(currency.upper(), fx_rates.get("USD", 1.0))
    if not rate or rate <= 0:
        return None
    return round(float(amount) / float(rate), 0)


def parse_salary_string(
    raw: str | None,
    fx_rates: dict[str, float],
    default_currency: str = "USD",
) -> tuple[float | None, float | None, str]:
    """Parse messy salary strings like '$120k - $160k/yr', '€70,000', '$50/hr' into USD."""
    if not raw or not str(raw).strip():
        return None, None, ""
    text = str(raw).strip()
    currency = infer_currency(text, default=default_currency)
    lower = text.lower()

    is_hourly = bool(re.search(r"(/|\bper\s+)(hr|hour)\b|\bhourly\b", lower))
    is_monthly = bool(re.search(r"(/|\bper\s+)(mo|month)\b|\bmonthly\b", lower))
    is_lpa = "lpa" in lower or "lakhs" in lower or "lac" in lower

    # Normalize European decimal commas before k/m suffix (e.g. "$35,3k" -> "$35.3k")
    normalized = re.sub(r"(\d),(\d{1,2})(?=\s*[kKmM]\b)", r"\1.\2", text)
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*([kKmM])?", normalized.replace(",", ""))
    nums: list[float] = []
    for num_str, suffix in matches:
        try:
            val = float(num_str)
        except ValueError:
            continue
        if suffix.lower() == "k":
            val *= 1_000
        elif suffix.lower() == "m":
            val *= 1_000_000
        elif is_lpa:
            val *= 100_000
        nums.append(val)

    # Filter out obvious noise like years or stray digits unless hourly/lpa
    if is_hourly:
        nums = [n * 2080 for n in nums if 5 <= n <= 500]
    elif is_monthly:
        nums = [n * 12 for n in nums if 300 <= n <= 100_000]
    else:
        nums = [n for n in nums if n >= 10_000]

    if not nums:
        return None, None, currency

    lo = min(nums[:2]) if len(nums) >= 2 else nums[0]
    hi = max(nums[:2]) if len(nums) >= 2 else nums[0]

    lo_usd = to_usd(lo, currency, fx_rates)
    hi_usd = to_usd(hi, currency, fx_rates)

    # Sanity bounds for annual USD tech salaries
    if lo_usd is None or hi_usd is None or lo_usd < 8_000 or hi_usd > 800_000:
        return None, None, currency
    return lo_usd, hi_usd, currency


def fetch_fx_rates(timeout: int = 10) -> tuple[dict[str, float], str, bool]:
    """Fetch live USD exchange rates from Open ER-API."""
    try:
        r = requests.get(
            "https://open.er-api.com/v6/latest/USD",
            timeout=timeout,
            headers={"User-Agent": USER_AGENT},
        )
        r.raise_for_status()
        payload = r.json()
        rates = payload.get("rates", {})
        if isinstance(rates, dict) and rates.get("INR"):
            filtered = {k: float(rates[k]) for k in DEFAULT_FX_RATES if k in rates}
            filtered["USD"] = 1.0
            updated = str(payload.get("time_last_update_utc", datetime.now(timezone.utc).isoformat()))
            return filtered, updated, True
    except Exception:
        pass
    return dict(DEFAULT_FX_RATES), datetime.now(timezone.utc).isoformat(), False


def _parse_pub_date(val: Any) -> str:
    if val is None or val == "":
        return ""
    if isinstance(val, (int, float)):
        try:
            return datetime.fromtimestamp(float(val), tz=timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            return ""
    s = str(val).strip()
    if len(s) >= 10:
        return s[:10]
    return s


def fetch_remotive(fx_rates: dict[str, float], fetched_at: str, limit: int = 100) -> list[dict]:
    endpoints = [
        f"https://remotive.com/api/remote-jobs?category=data&limit={limit}",
        f"https://remotive.com/api/remote-jobs?category=software-dev&limit={limit}",
        f"https://remotive.com/api/remote-jobs?category=devops&limit={limit}",
    ]
    seen_ids: set[str] = set()
    rows: list[dict] = []
    for url in endpoints:
        try:
            r = requests.get(url, timeout=20, headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            jobs = r.json().get("jobs", [])
        except Exception:
            continue
        for j in jobs:
            jid = f"remotive-{j.get('id', '')}"
            if jid in seen_ids:
                continue
            seen_ids.add(jid)
            title = str(j.get("title", "")).strip()
            tags = j.get("tags") if isinstance(j.get("tags"), list) else []
            desc = _strip_html(j.get("description"))
            sal_raw = str(j.get("salary") or "").strip()
            lo_usd, hi_usd, curr = parse_salary_string(sal_raw, fx_rates)
            mid_usd = round((lo_usd + hi_usd) / 2, 0) if lo_usd and hi_usd else None
            skills = extract_skills(title, [str(t) for t in tags], desc)
            loc_str = str(j.get("candidate_required_location") or "Worldwide").strip()
            rows.append(
                {
                    "job_id": jid,
                    "source": "Remotive",
                    "title": title,
                    "role_category": normalize_role(title),
                    "company": str(j.get("company_name", "")).strip(),
                    "location": loc_str,
                    "region_group": classify_region(loc_str, title, "Remotive"),
                    "remote": "Yes",
                    "job_type": str(j.get("job_type") or "full_time").replace("_", " ").title(),
                    "experience_level": "Not specified",
                    "salary_raw": sal_raw,
                    "salary_min_usd": lo_usd,
                    "salary_max_usd": hi_usd,
                    "salary_mid_usd": mid_usd,
                    "salary_currency": curr if sal_raw else "",
                    "skills": ", ".join(skills),
                    "published_at": _parse_pub_date(j.get("publication_date")),
                    "url": str(j.get("url", "")).strip(),
                    "fetched_at": fetched_at,
                }
            )
    return rows


def fetch_jobicy(fx_rates: dict[str, float], fetched_at: str, count: int = 50) -> list[dict]:
    endpoints = [
        f"https://jobicy.com/api/v2/remote-jobs?count={count}&industry=engineering",
        f"https://jobicy.com/api/v2/remote-jobs?count={count}&industry=data-science",
        f"https://jobicy.com/api/v2/remote-jobs?count={count}",
    ]
    seen_ids: set[str] = set()
    rows: list[dict] = []
    for url in endpoints:
        try:
            r = requests.get(url, timeout=20, headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            jobs = r.json().get("jobs", [])
        except Exception:
            continue
        for j in jobs:
            jid = f"jobicy-{j.get('id', '')}"
            if jid in seen_ids:
                continue
            seen_ids.add(jid)
            title = html.unescape(str(j.get("jobTitle", "")).strip())
            desc = _strip_html(j.get("jobDescription") or j.get("jobExcerpt"))
            industry = j.get("jobIndustry")
            tags = industry if isinstance(industry, list) else ([str(industry)] if industry else [])

            sal_min = j.get("annualSalaryMin")
            sal_max = j.get("annualSalaryMax")
            sal_curr = str(j.get("salaryCurrency") or "USD").upper()
            lo_usd = hi_usd = None
            sal_raw = ""
            try:
                lo_f = float(sal_min) if sal_min not in (None, "") else None
                hi_f = float(sal_max) if sal_max not in (None, "") else None
                if lo_f or hi_f:
                    lo_f = lo_f or hi_f
                    hi_f = hi_f or lo_f
                    lo_usd = to_usd(lo_f, sal_curr, fx_rates)
                    hi_usd = to_usd(hi_f, sal_curr, fx_rates)
                    if lo_usd and hi_usd and (lo_usd < 8_000 or hi_usd > 800_000):
                        lo_usd = hi_usd = None
                    sal_raw = f"{sal_curr} {int(lo_f):,} - {int(hi_f):,}"
            except (ValueError, TypeError):
                pass

            mid_usd = round((lo_usd + hi_usd) / 2, 0) if lo_usd and hi_usd else None
            job_type = j.get("jobType")
            job_type_str = ", ".join(job_type) if isinstance(job_type, list) else str(job_type or "Full-Time")
            skills = extract_skills(title, [str(t) for t in tags], desc)
            loc_str = str(j.get("jobGeo") or "Worldwide").strip()
            rows.append(
                {
                    "job_id": jid,
                    "source": "Jobicy",
                    "title": title,
                    "role_category": normalize_role(title),
                    "company": html.unescape(str(j.get("companyName", "")).strip()),
                    "location": loc_str,
                    "region_group": classify_region(loc_str, title, "Jobicy"),
                    "remote": "Yes",
                    "job_type": job_type_str.replace("-", " ").title(),
                    "experience_level": str(j.get("jobLevel") or "Not specified").strip(),
                    "salary_raw": sal_raw,
                    "salary_min_usd": lo_usd,
                    "salary_max_usd": hi_usd,
                    "salary_mid_usd": mid_usd,
                    "salary_currency": sal_curr if sal_raw else "",
                    "skills": ", ".join(skills),
                    "published_at": _parse_pub_date(j.get("pubDate")),
                    "url": str(j.get("url", "")).strip(),
                    "fetched_at": fetched_at,
                }
            )
    return rows


def fetch_arbeitnow(fx_rates: dict[str, float], fetched_at: str, max_pages: int = 1) -> list[dict]:
    rows: list[dict] = []
    for page in range(1, max_pages + 1):
        url = f"https://www.arbeitnow.com/api/job-board-api?page={page}"
        r = requests.get(url, timeout=20, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        jobs = r.json().get("data", [])
        for j in jobs:
            title = str(j.get("title", "")).strip()
            tags = j.get("tags") if isinstance(j.get("tags"), list) else []
            desc = _strip_html(j.get("description"))
            job_types = j.get("job_types") if isinstance(j.get("job_types"), list) else []
            skills = extract_skills(title, [str(t) for t in tags], desc)
            # Extract salary snippet from description only if clearly stated
            sal_match = re.search(
                r"(?:[$€£]|USD|EUR|GBP)\s?\d{2,3}[.,]?\d{3}\s?(?:-|–|to)\s?(?:[$€£]|USD|EUR|GBP)?\s?\d{2,3}[.,]?\d{3}",
                desc,
            )
            sal_raw = sal_match.group(0) if sal_match else ""
            lo_usd, hi_usd, curr = parse_salary_string(sal_raw, fx_rates, default_currency="EUR")
            mid_usd = round((lo_usd + hi_usd) / 2, 0) if lo_usd and hi_usd else None
            loc_str = str(j.get("location") or ("Remote" if j.get("remote") else "Europe")).strip()
            rows.append(
                {
                    "job_id": f"arbeitnow-{j.get('slug', '')}",
                    "source": "Arbeitnow",
                    "title": title,
                    "role_category": normalize_role(title),
                    "company": str(j.get("company_name", "")).strip(),
                    "location": loc_str,
                    "region_group": classify_region(loc_str, title, "Arbeitnow"),
                    "remote": "Yes" if j.get("remote") else "No",
                    "job_type": ", ".join(str(t) for t in job_types).title() if job_types else "Full Time",
                    "experience_level": "Not specified",
                    "salary_raw": sal_raw,
                    "salary_min_usd": lo_usd,
                    "salary_max_usd": hi_usd,
                    "salary_mid_usd": mid_usd,
                    "salary_currency": curr if sal_raw else "",
                    "skills": ", ".join(skills),
                    "published_at": _parse_pub_date(j.get("created_at")),
                    "url": str(j.get("url", "")).strip(),
                    "fetched_at": fetched_at,
                }
            )
    return rows


def fetch_adzuna_optional(
    fx_rates: dict[str, float],
    fetched_at: str,
    app_id: str | None = None,
    app_key: str | None = None,
    countries: tuple[str, ...] = ("in", "us"),
    query: str = "data analyst data scientist python",
) -> list[dict]:
    """Optional Adzuna API integration (activates only when credentials are set)."""
    app_id = app_id or os.getenv("ADZUNA_APP_ID")
    app_key = app_key or os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return []

    rows: list[dict] = []
    country_curr = {"in": "INR", "us": "USD", "gb": "GBP", "de": "EUR", "ca": "CAD", "au": "AUD"}
    for country in countries:
        url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/1"
        params = {
            "app_id": app_id,
            "app_key": app_key,
            "results_per_page": 25,
            "what": query,
            "content-type": "application/json",
        }
        r = requests.get(url, params=params, timeout=20, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        curr = country_curr.get(country, "USD")
        for j in r.json().get("results", []):
            title = _strip_html(j.get("title"))
            desc = _strip_html(j.get("description"))
            sal_min = j.get("salary_min")
            sal_max = j.get("salary_max")
            lo_usd = to_usd(float(sal_min), curr, fx_rates) if sal_min else None
            hi_usd = to_usd(float(sal_max), curr, fx_rates) if sal_max else None
            mid_usd = round((lo_usd + hi_usd) / 2, 0) if lo_usd and hi_usd else None
            sal_raw = ""
            if sal_min or sal_max:
                lo_v = int(float(sal_min or sal_max))
                hi_v = int(float(sal_max or sal_min))
                sal_raw = f"{curr} {lo_v:,} - {hi_v:,}"
            loc_name = (j.get("location") or {}).get("display_name") or country.upper()
            comp_name = (j.get("company") or {}).get("display_name") or "Unknown"
            skills = extract_skills(title, [], desc)
            src_label = f"Adzuna ({country.upper()})"
            rows.append(
                {
                    "job_id": f"adzuna-{country}-{j.get('id', '')}",
                    "source": src_label,
                    "title": title,
                    "role_category": normalize_role(title),
                    "company": comp_name,
                    "location": loc_name,
                    "region_group": classify_region(loc_name, title, src_label),
                    "remote": "Hybrid" if "remote" in (title + " " + desc).lower() else "No",
                    "job_type": str(j.get("contract_time") or "Full Time").replace("_", " ").title(),
                    "experience_level": "Not specified",
                    "salary_raw": sal_raw,
                    "salary_min_usd": lo_usd,
                    "salary_max_usd": hi_usd,
                    "salary_mid_usd": mid_usd,
                    "salary_currency": curr if sal_raw else "",
                    "skills": ", ".join(skills),
                    "published_at": _parse_pub_date(j.get("created")),
                    "url": str(j.get("redirect_url", "")).strip(),
                    "fetched_at": fetched_at,
                }
            )
    return rows


def fetch_all_live_jobs(
    adzuna_app_id: str | None = None,
    adzuna_app_key: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch live jobs from all configured public APIs and return (df, meta)."""
    now_utc = datetime.now(timezone.utc)
    fetched_at = now_utc.isoformat()
    fx_rates, fx_updated, fx_is_live = fetch_fx_rates()

    all_rows: list[dict] = []
    source_status: dict[str, dict[str, Any]] = {}

    sources = [
        ("Remotive", lambda: fetch_remotive(fx_rates, fetched_at, limit=100)),
        ("Jobicy", lambda: fetch_jobicy(fx_rates, fetched_at, count=50)),
        ("Arbeitnow", lambda: fetch_arbeitnow(fx_rates, fetched_at, max_pages=1)),
    ]
    if (adzuna_app_id or os.getenv("ADZUNA_APP_ID")) and (
        adzuna_app_key or os.getenv("ADZUNA_APP_KEY")
    ):
        sources.append(
            (
                "Adzuna",
                lambda: fetch_adzuna_optional(
                    fx_rates,
                    fetched_at,
                    app_id=adzuna_app_id,
                    app_key=adzuna_app_key,
                ),
            )
        )

    for name, fn in sources:
        try:
            rows = fn()
            all_rows.extend(rows)
            source_status[name] = {"ok": True, "count": len(rows), "error": None}
        except Exception as exc:
            source_status[name] = {"ok": False, "count": 0, "error": str(exc)[:180]}

    df = pd.DataFrame(all_rows, columns=SNAPSHOT_COLS)
    if not df.empty:
        df = df.drop_duplicates(subset=["job_id"]).reset_index(drop=True)
        for col in ("salary_min_usd", "salary_max_usd", "salary_mid_usd"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    meta: dict[str, Any] = {
        "fetched_at_utc": fetched_at,
        "fetched_at_ist": now_utc.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
        "mode": "live" if not df.empty else "unavailable",
        "total_jobs": int(len(df)),
        "jobs_with_salary": int(df["salary_mid_usd"].notna().sum()) if not df.empty else 0,
        "sources": source_status,
        "fx_rates": fx_rates,
        "fx_updated": fx_updated,
        "fx_is_live": fx_is_live,
    }
    return df, meta


def update_snapshot_files(data_dir: str | Path = "data", max_rows: int = 2000) -> dict[str, Any]:
    """Fetch fresh live jobs, merge/deduplicate into snapshot CSV, and save metadata."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / "live_jobs_snapshot.csv"
    meta_path = out_dir / "live_metadata.json"
    fx_path = out_dir / "fx_rates.json"

    fresh_df, meta = fetch_all_live_jobs()

    if snap_path.exists():
        try:
            existing_df = pd.read_csv(snap_path)
        except Exception:
            existing_df = pd.DataFrame(columns=SNAPSHOT_COLS)
    else:
        existing_df = pd.DataFrame(columns=SNAPSHOT_COLS)

    if not fresh_df.empty:
        frames = [f for f in (fresh_df, existing_df) if not f.empty]
        combined = pd.concat(frames, ignore_index=True) if frames else fresh_df.copy()
        # Keep the newest version of each job_id
        combined = combined.drop_duplicates(subset=["job_id"], keep="first")
        combined = combined.sort_values(
            by=["published_at", "fetched_at"], ascending=[False, False]
        ).head(max_rows)
        combined = combined[SNAPSHOT_COLS].reset_index(drop=True)
        combined.to_csv(snap_path, index=False)
        meta["snapshot_total_jobs"] = int(len(combined))
        meta["snapshot_jobs_with_salary"] = int(
            pd.to_numeric(combined["salary_mid_usd"], errors="coerce").notna().sum()
        )
    else:
        meta["snapshot_total_jobs"] = int(len(existing_df))
        meta["mode"] = "snapshot_fallback"

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    fx_path.write_text(
        json.dumps(
            {
                "updated": meta["fx_updated"],
                "is_live": meta["fx_is_live"],
                "rates": meta["fx_rates"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch live job postings for JobLens")
    parser.add_argument("--update-snapshot", action="store_true", help="Update data/ snapshot CSV and metadata")
    parser.add_argument("--data-dir", default="data", help="Output data directory")
    parser.add_argument("--max-rows", type=int, default=2000, help="Max rows retained in snapshot CSV")
    args = parser.parse_args()

    if args.update_snapshot:
        meta = update_snapshot_files(data_dir=args.data_dir, max_rows=args.max_rows)
        print(json.dumps(meta, indent=2))
    else:
        df, meta = fetch_all_live_jobs()
        print(json.dumps(meta, indent=2))
        if not df.empty:
            print("\nSample jobs:")
            print(df[["source", "title", "role_category", "company", "salary_mid_usd", "location"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
