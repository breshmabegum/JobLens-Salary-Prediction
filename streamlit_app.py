"""JobLens Live: Real-Time Job Market Intelligence & ML Salary Prediction."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from live_jobs_fetcher import DEFAULT_FX_RATES, classify_region, fetch_all_live_jobs
from portal_links import CITY_OPTIONS, FRESHNESS_OPTIONS, build_portal_links, build_portal_url_map
from resume_matcher import (
    compute_skill_gap,
    extract_text_from_upload,
    parse_resume_profile,
    score_jobs_against_resume,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

st.set_page_config(
    page_title="JobLens Live | Real-Time Job Market & Salary Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
    }
    .hero-card {
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 14px;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.08), rgba(59, 130, 246, 0.07));
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.96rem;
        opacity: 0.85;
        margin: 0 0 10px 0;
    }
    .live-badge {
        display: inline-block;
        padding: 3px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    .badge-live {
        background: rgba(16, 185, 129, 0.16);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }
    .badge-snapshot {
        background: rgba(245, 158, 11, 0.16);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .badge-info {
        background: rgba(59, 130, 246, 0.14);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.35);
    }
    .small-muted {
        color: #94a3b8;
        font-size: 0.82rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 12px 16px;
        background: rgba(148, 163, 184, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEMO_RESUME_TEXT = (
    "B.Tech Computer Science and Engineering (Graduate / Fresher, Data Analyst Intern). "
    "Skills: Python, SQL, MySQL, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, "
    "Machine Learning, EDA, Feature Engineering, Hypothesis Testing, Statistics, "
    "Power BI, DAX, Tableau, Excel, Streamlit, Gradio, Hugging Face, Sentence-Transformers, "
    "RAG, GenAI, Git, GitHub, Azure. "
    "Certifications: Microsoft Azure AI Essentials, Honeywell AI Program, Data Science Training, "
    "Power BI Course, Python using AI."
)


def compute_salary_breakdown(
    model: Any,
    input_row: pd.DataFrame,
    metadata: dict[str, Any],
) -> tuple[float, list[dict[str, Any]]]:
    """Exact sequential counterfactual breakdown from baseline median profile to user prediction."""
    baseline = {
        "job_title": "Data Analyst",
        "education_level": "Bachelor",
        "industry": "Technology",
        "company_size": "Medium",
        "location": "Remote",
        "remote_work": "No",
        "experience_years": int(metadata["numeric_ranges"]["experience_years"]["median"]),
        "skills_count": int(metadata["numeric_ranges"]["skills_count"]["median"]),
        "certifications": int(metadata["numeric_ranges"]["certifications"]["median"]),
    }
    cols = metadata["feature_cols"]
    current = dict(baseline)
    base_pred = float(model.predict(pd.DataFrame([current])[cols])[0])
    prev = base_pred
    steps: list[dict[str, Any]] = []
    label_map = {
        "location": "Location",
        "job_title": "Job Title",
        "experience_years": "Experience",
        "company_size": "Company Size",
        "education_level": "Education",
        "skills_count": "Skills Count",
        "certifications": "Certifications",
        "remote_work": "Work Mode",
        "industry": "Industry",
    }
    order = [
        "job_title",
        "location",
        "company_size",
        "education_level",
        "experience_years",
        "skills_count",
        "certifications",
        "remote_work",
        "industry",
    ]
    for feat in order:
        val = input_row.iloc[0][feat]
        if current[feat] == val:
            continue
        current[feat] = val
        new_pred = float(model.predict(pd.DataFrame([current])[cols])[0])
        delta = new_pred - prev
        steps.append(
            {
                "Feature": f"{label_map.get(feat, feat)} ({val})",
                "Delta_USD": delta,
                "After_USD": new_pred,
            }
        )
        prev = new_pred
    return base_pred, steps


def compute_boost_levers(
    model: Any,
    input_row: pd.DataFrame,
    base_pred_usd: float,
    metadata: dict[str, Any],
) -> pd.DataFrame:
    """Measure real ML salary uplift for practical career upgrades."""
    cols = metadata["feature_cols"]
    row = input_row.iloc[0].to_dict()
    candidates: list[tuple[str, str, Any]] = []

    if int(row["skills_count"]) < 19:
        target = min(19, int(row["skills_count"]) + 5)
        candidates.append((f"Add {target - int(row['skills_count'])} more skills (→ {target})", "skills_count", target))
    if int(row["certifications"]) < 5:
        target = min(5, int(row["certifications"]) + 2)
        candidates.append((f"Earn {target - int(row['certifications'])} certifications (→ {target})", "certifications", target))
    if int(row["experience_years"]) < 20:
        target = min(20, int(row["experience_years"]) + 2)
        candidates.append((f"Gain 2 more years exp (→ {target} yrs)", "experience_years", target))
    if row["remote_work"] != "Yes":
        candidates.append(("Switch to Remote role", "remote_work", "Yes"))
    if row["company_size"] != "Enterprise":
        candidates.append(("Move to Enterprise company", "company_size", "Enterprise"))
    if row["education_level"] in ("High School", "Diploma", "Bachelor"):
        candidates.append(("Upgrade Education to Master", "education_level", "Master"))

    levers = []
    for label, feat, new_val in candidates:
        mod = dict(row)
        mod[feat] = new_val
        new_pred = float(model.predict(pd.DataFrame([mod])[cols])[0])
        gain_usd = new_pred - base_pred_usd
        levers.append(
            {
                "Action": label,
                "Gain_USD": gain_usd,
                "New_USD": new_pred,
                "Change (%)": round(gain_usd / max(base_pred_usd, 1.0) * 100, 1),
            }
        )
    out = pd.DataFrame(levers)
    if not out.empty:
        out = out.sort_values("Gain_USD", ascending=False).reset_index(drop=True)
    return out


def style_plotly(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=12, t=24, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_ml_artifacts() -> tuple[Any, Any, dict[str, Any]]:
    hgb = joblib.load(MODELS_DIR / "model_hgb.joblib")
    lr = joblib.load(MODELS_DIR / "model_lr.joblib")
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    return hgb, lr, meta


def _get_secret(key: str) -> str | None:
    try:
        val = st.secrets.get(key)
        if val:
            return str(val)
    except Exception:
        pass
    return os.getenv(key)


def load_snapshot() -> tuple[pd.DataFrame, dict[str, Any]]:
    snap_path = DATA_DIR / "live_jobs_snapshot.csv"
    meta_path = DATA_DIR / "live_metadata.json"
    fx_path = DATA_DIR / "fx_rates.json"

    df = pd.DataFrame()
    if snap_path.exists():
        df = pd.read_csv(snap_path)
        for col in ("salary_min_usd", "salary_max_usd", "salary_mid_usd"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    meta: dict[str, Any] = {
        "fetched_at_ist": "Snapshot unavailable",
        "mode": "snapshot",
        "total_jobs": len(df),
        "jobs_with_salary": int(df["salary_mid_usd"].notna().sum()) if not df.empty else 0,
        "sources": {},
        "fx_rates": dict(DEFAULT_FX_RATES),
        "fx_is_live": False,
    }
    if not df.empty and "region_group" not in df.columns:
        df["region_group"] = df.apply(
            lambda r: classify_region(str(r.get("location", "")), str(r.get("title", "")), str(r.get("source", ""))),
            axis=1,
        )
    if meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            meta.update(loaded)
            meta["mode"] = "snapshot"
        except Exception:
            pass
    if fx_path.exists() and not meta.get("fx_rates"):
        try:
            meta["fx_rates"] = json.loads(fx_path.read_text(encoding="utf-8")).get(
                "rates", dict(DEFAULT_FX_RATES)
            )
        except Exception:
            pass
    return df, meta


@st.cache_data(ttl=1800, show_spinner="Fetching live job postings from public APIs...")
def load_live_jobs_cached(adzuna_id: str | None, adzuna_key: str | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    live_df, live_meta = fetch_all_live_jobs(
        adzuna_app_id=adzuna_id,
        adzuna_app_key=adzuna_key,
    )
    snap_df, snap_meta = load_snapshot()

    if not live_df.empty:
        # Merge live jobs with snapshot history so trend counts & salary coverage are rich
        if not snap_df.empty:
            merged = pd.concat([live_df, snap_df], ignore_index=True)
            merged = merged.drop_duplicates(subset=["job_id"], keep="first").reset_index(drop=True)
            live_meta["history_jobs"] = int(len(merged))
            live_meta["live_only_jobs"] = int(len(live_df))
            return merged, live_meta
        live_meta["history_jobs"] = int(len(live_df))
        live_meta["live_only_jobs"] = int(len(live_df))
        return live_df, live_meta

    # Graceful fallback to daily GitHub Actions snapshot
    snap_meta["live_sources_attempt"] = live_meta.get("sources", {})
    snap_meta["history_jobs"] = int(len(snap_df))
    snap_meta["live_only_jobs"] = 0
    return snap_df, snap_meta


def format_money(amount_usd: float | None, currency: str, fx_rates: dict[str, float]) -> str:
    if amount_usd is None or pd.isna(amount_usd):
        return "N/A"
    if currency == "INR":
        inr = float(amount_usd) * float(fx_rates.get("INR", 84.5))
        if inr >= 10_000_000:
            return f"₹{inr / 10_000_000:.2f} Cr"
        return f"₹{inr / 100_000:.1f} LPA"
    return f"${float(amount_usd):,.0f}"


def convert_amount(amount_usd: float, currency: str, fx_rates: dict[str, float]) -> float:
    if currency == "INR":
        return float(amount_usd) * float(fx_rates.get("INR", 84.5)) / 100_000  # LPA
    return float(amount_usd)


def currency_unit_label(currency: str) -> str:
    return "Salary (INR LPA)" if currency == "INR" else "Salary (USD / year)"


def extract_skill_counts(df: pd.DataFrame) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    if "skills" not in df.columns or df.empty:
        return pd.DataFrame(columns=["Skill", "Job Count"])
    for val in df["skills"].dropna().astype(str):
        for item in val.split(","):
            s = item.strip()
            if s:
                counter[s] += 1
    if not counter:
        return pd.DataFrame(columns=["Skill", "Job Count"])
    rows = [{"Skill": k, "Job Count": v} for k, v in counter.most_common(15)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Load models & live data
# ---------------------------------------------------------------------------
try:
    hgb_model, lr_model, model_meta = load_ml_artifacts()
except Exception as exc:
    st.error(f"Could not load ML model artifacts from `models/`: {exc}")
    st.stop()

adzuna_id = _get_secret("ADZUNA_APP_ID")
adzuna_key = _get_secret("ADZUNA_APP_KEY")

with st.sidebar:
    st.markdown("## 📊 JobLens Live")
    st.caption("India & Global Job Market + ML Salary Predictor")
    st.divider()

    selected_city = st.selectbox(
        "📍 Target City / Region",
        options=list(CITY_OPTIONS.keys()),
        index=0,  # Hyderabad default
    )
    city_info = CITY_OPTIONS[selected_city]

    currency = st.radio(
        "Display Currency",
        options=["INR", "USD"],
        index=0 if city_info["is_india"] else 1,
        format_func=lambda c: "INR (₹) / LPA (Live FX)" if c == "INR" else "USD ($) / year",
        horizontal=True,
    )

    if st.button("🔄 Refresh Live Data Now", use_container_width=True, type="primary"):
        load_live_jobs_cached.clear()
        st.rerun()

    st.caption("Live feeds auto-refresh every 30 min & daily via GitHub Actions.")
    st.divider()

jobs_df, live_meta = load_live_jobs_cached(adzuna_id, adzuna_key)
fx_rates = live_meta.get("fx_rates", DEFAULT_FX_RATES)
inr_rate = float(fx_rates.get("INR", 84.5))
is_live = live_meta.get("mode") == "live"

with st.sidebar:
    st.markdown("### 📡 Live Data Health")
    badge_txt = "LIVE APIs Active" if is_live else "Daily Snapshot Fallback"
    st.success(badge_txt) if is_live else st.warning(badge_txt)
    st.write(f"**Updated:** {live_meta.get('fetched_at_ist', 'N/A')}")
    fx_status = "Live FX" if live_meta.get("fx_is_live") else "Cached FX"
    st.write(f"**FX Rate:** 1 USD = ₹{inr_rate:.2f} ({fx_status})")

    sources_info = live_meta.get("sources", {})
    for src_name, info in sources_info.items():
        icon = "🟢" if info.get("ok") else "🔴"
        st.write(f"{icon} **{src_name}**: {info.get('count', 0)} jobs")

    if not adzuna_id:
        st.caption("💡 Optional: Add `ADZUNA_APP_ID` & `ADZUNA_APP_KEY` in Secrets for India/US salary listings.")

    st.divider()
    st.markdown(
        "Built by **Reshma Begum**  \n"
        "[GitHub](https://github.com/breshmabegum/JobLens-Salary-Prediction) · "
        "[LinkedIn](https://linkedin.com/in/reshma-begum-)"
    )


# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
badge_html = (
    '<span class="live-badge badge-live">● LIVE APIs CONNECTED</span>'
    if is_live
    else '<span class="live-badge badge-snapshot">● DAILY SNAPSHOT ACTIVE</span>'
)
fx_badge = f'<span class="live-badge badge-info">1 USD = ₹{inr_rate:.2f}</span>'
city_badge = f'<span class="live-badge badge-info">📍 {selected_city}</span>'
time_badge = f'<span class="small-muted">Synced {live_meta.get("fetched_at_ist", "N/A")} · Auto-updated daily via GitHub Actions</span>'
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-title">JobLens Live</div>
        <div class="hero-sub">Real-Time Job Market Intelligence · Resume-to-Job Matching · Explainable ML Salary Prediction</div>
        <div>{badge_html}{city_badge}{fx_badge}{time_badge}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

hgb_metrics = model_meta["models"]["hist_gradient_boosting"]
lr_metrics = model_meta["models"]["linear_regression"]

total_jobs_kpi = len(jobs_df)
sal_jobs_kpi = int(jobs_df["salary_mid_usd"].notna().sum()) if not jobs_df.empty else 0
remote_pct = (
    float((jobs_df["remote"].astype(str).str.lower() == "yes").mean() * 100)
    if not jobs_df.empty
    else 0.0
)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Live Job Postings",
    f"{total_jobs_kpi:,}",
    delta=f"{live_meta.get('live_only_jobs', 0)} fetched live",
)
k2.metric(
    "With Disclosed Salary",
    f"{sal_jobs_kpi:,}",
    delta=f"{(sal_jobs_kpi / total_jobs_kpi * 100):.0f}% coverage" if total_jobs_kpi else "0%",
)
k3.metric("Remote Roles", f"{remote_pct:.0f}%")
k4.metric(
    "ML Model R² (HGB)",
    f"{hgb_metrics['r2']:.4f}",
    delta=f"{model_meta['rows_total']:,} train/test rows",
)

st.divider()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_resume, tab_live, tab_predict, tab_model, tab_pipeline = st.tabs(
    [
        "📄 Resume Match & Apply",
        f"🇮🇳 Live Jobs ({selected_city})",
        "💰 Salary Predictor (ML)",
        "📈 Model Performance & Insights",
        "⚙️ Data Pipeline & Export",
    ]
)

# ======================== TAB 0: RESUME MATCH & APPLY =======================
with tab_resume:
    st.subheader(f"Upload Resume → Instant Matching Jobs & Direct Apply ({selected_city})")
    st.caption(
        "Your resume is parsed **strictly in memory** (never saved to any server) — instantly extracts your skills, "
        "predicts your best-fit roles & ML salary, finds **matching live jobs**, highlights **missing skills**, "
        f"and creates 1-click **LinkedIn / Naukri / Indeed / Foundit / Internshala** apply links for **{selected_city}**."
    )

    up_col, opt_col = st.columns([2, 1])
    uploaded_resume = up_col.file_uploader(
        "Upload your Resume (PDF, DOCX, or TXT)",
        type=["pdf", "docx", "txt"],
        key="resume_uploader",
    )
    with opt_col:
        res_fresh = st.selectbox(
            "Apply Links Posted Within",
            list(FRESHNESS_OPTIONS.keys()),
            index=1,
            key="res_fresh",
        )
        res_mode = st.selectbox(
            "Preferred Work Mode",
            ["Any", "Remote", "Hybrid", "On-site"],
            key="res_mode",
        )
        prefer_india_rank = st.checkbox(
            "Boost India / Worldwide jobs in match score",
            value=city_info["is_india"],
            key="res_prefer_india",
        )

    resume_text = ""
    parse_error = None
    if uploaded_resume is not None:
        resume_text, parse_error = extract_text_from_upload(
            uploaded_resume.getvalue(), uploaded_resume.name
        )
        if parse_error:
            st.error(parse_error)
    else:
        demo_c1, demo_c2 = st.columns([1.3, 2.7])
        if demo_c1.button("✨ Try Demo Profile (AI / Data Fresher)", use_container_width=True, type="secondary"):
            st.session_state["resume_demo_active"] = True
        if st.session_state.get("resume_demo_active"):
            if demo_c2.button("Clear Demo", use_container_width=False):
                st.session_state["resume_demo_active"] = False
                st.rerun()
            resume_text = DEMO_RESUME_TEXT
            st.caption("Showing sample **Data Analyst / AI Fresher** profile. Upload your own PDF/DOCX above anytime!")
        else:
            with st.expander("Or paste your resume / skills text quickly (no file needed)"):
                resume_text = st.text_area(
                    "Paste resume text or skills",
                    placeholder="e.g. Python, SQL, Pandas, NumPy, Scikit-learn, Power BI, Tableau, Excel, Streamlit, RAG, Machine Learning, B.Tech CSE, Data Analyst Intern",
                    height=110,
                    key="resume_paste",
                )

    if resume_text.strip():
        profile = parse_resume_profile(resume_text)
        top_role = profile["top_role"]
        top_roles = profile["top_roles"]
        ext_skills = profile["skills"]

        if not ext_skills:
            st.warning(
                "We read your resume, but didn't recognize standard tech/data skills. "
                "Try adding keywords like `Python`, `SQL`, `Excel`, `Power BI`, `Java`, `React`, etc."
            )
        else:
            # Estimate resume salary with the trained ML model
            ml_role = top_role if top_role in model_meta["categories"]["job_title"] else "Data Analyst"
            ml_edu = profile["education_level"] if profile["education_level"] in model_meta["categories"]["education_level"] else "Bachelor"
            ml_loc = "India" if city_info["is_india"] else (
                city_info["country"] if city_info["country"] in model_meta["categories"]["location"] else "Remote"
            )
            ml_row = pd.DataFrame(
                [
                    {
                        "job_title": ml_role,
                        "education_level": ml_edu,
                        "industry": "Technology",
                        "company_size": "Large",
                        "location": ml_loc,
                        "remote_work": "Yes" if res_mode == "Remote" else ("Hybrid" if res_mode == "Hybrid" else "No"),
                        "experience_years": min(max(int(profile["experience_years"]), 0), 20),
                        "skills_count": min(max(int(profile["skills_count"]), 1), 19),
                        "certifications": min(max(int(profile["certifications"]), 0), 5),
                    }
                ]
            )[model_meta["feature_cols"]]
            res_pred_usd = float(hgb_model.predict(ml_row)[0])
            res_pred_disp = res_pred_usd * float(city_info["salary_multiplier"]) if city_info["is_india"] else res_pred_usd

            rk1, rk2, rk3, rk4 = st.columns(4)
            rk1.metric("Detected Skills", f"{profile['skills_count']}")
            rk2.metric("Best-Fit Role", top_role)
            rk3.metric("Detected Exp / Edu", f"{profile['experience_years']} yrs · {profile['education_level']}")
            rk4.metric(
                f"Est. Salary ({selected_city})",
                format_money(res_pred_disp, currency, fx_rates),
                delta="ML estimate (display adj.)" if city_info["is_india"] else "ML estimate",
            )

            st.markdown("**Detected Resume Skills:** " + " · ".join(f"`{s}`" for s in ext_skills))

            # 1) Personalized Direct Apply Table for Resume's Best-Fit Roles & Skills
            st.markdown(f"### 🎯 Direct Apply for Your Resume in **{selected_city}**")
            res_apply_rows: list[dict[str, Any]] = []
            for r_info in profile["role_rankings"][:3]:
                role_name = r_info["role"]
                umap_r = build_portal_url_map(
                    role_name, selected_city, int(profile["experience_years"]), res_mode, res_fresh
                )
                row_r: dict[str, Any] = {
                    "Match Target": f"Role: {role_name}",
                    "Fit": f"{r_info['fit_score']:.0f}%",
                    "City": selected_city,
                }
                row_r.update(umap_r)
                res_apply_rows.append(row_r)

            for sk in profile["core_skills"][:6]:
                q = f"{top_role} {sk}"
                umap_s = build_portal_url_map(
                    q, selected_city, int(profile["experience_years"]), res_mode, res_fresh
                )
                row_s: dict[str, Any] = {
                    "Match Target": f"Skill: {sk}",
                    "Fit": "On Resume",
                    "City": selected_city,
                }
                row_s.update(umap_s)
                res_apply_rows.append(row_s)

            res_apply_df = pd.DataFrame(res_apply_rows)
            if city_info["is_india"]:
                r_pcols = [
                    c for c in ["LinkedIn Jobs", "Naukri.com", "Indeed India", "Foundit (Monster)", "Internshala Jobs", "Google Jobs"]
                    if c in res_apply_df.columns
                ]
                r_plabels = {
                    "LinkedIn Jobs": "LinkedIn",
                    "Naukri.com": "Naukri",
                    "Indeed India": "Indeed",
                    "Foundit (Monster)": "Foundit",
                    "Internshala Jobs": "Internshala",
                    "Google Jobs": "Google Jobs",
                }
            else:
                r_pcols = [
                    c for c in ["LinkedIn Jobs", "Indeed", "Glassdoor", "Wellfound", "Google Jobs"]
                    if c in res_apply_df.columns
                ]
                r_plabels = {
                    "LinkedIn Jobs": "LinkedIn",
                    "Indeed": "Indeed",
                    "Glassdoor": "Glassdoor",
                    "Wellfound": "Wellfound",
                    "Google Jobs": "Google Jobs",
                }
            r_cfg: dict[str, Any] = {
                "Match Target": st.column_config.TextColumn("Role / Skill", width="medium"),
                "Fit": st.column_config.TextColumn("Resume Fit", width="small"),
                "City": st.column_config.TextColumn("Location", width="small"),
            }
            for pc in r_pcols:
                r_cfg[pc] = st.column_config.LinkColumn(r_plabels[pc], display_text="Apply ↗")

            st.dataframe(
                res_apply_df[["Match Target", "Fit", "City"] + r_pcols],
                use_container_width=True,
                hide_index=True,
                column_config=r_cfg,
            )

            # 2) Top Matched Live Jobs from API Feed
            st.markdown("### 🔥 Best Matching Live Jobs (from API Feed)")
            if not jobs_df.empty:
                scored_df = score_jobs_against_resume(
                    jobs_df, profile, prefer_india=prefer_india_rank
                )
                rf1, rf2 = st.columns([1.2, 2])
                min_match = rf1.slider("Minimum Match %", 0, 90, 25, step=5, key="res_min_match")
                only_india_match = rf2.checkbox("Show only India / Worldwide eligible live jobs", value=False, key="res_only_india")

                show_match = scored_df[scored_df["match_score"] >= min_match].copy()
                if only_india_match:
                    show_match = show_match[
                        show_match["region_group"].isin(["India / Hyderabad", "Remote (Worldwide / APAC)"])
                    ]

                if show_match.empty:
                    st.info("No live API jobs above that threshold. Lower **Minimum Match %** or use the **Direct Apply** links above for Hyderabad!")
                else:
                    show_match = show_match.head(40).copy()
                    show_match["Salary"] = show_match["salary_mid_usd"].apply(
                        lambda v: format_money(v, currency, fx_rates) if pd.notna(v) else "Not disclosed"
                    )
                    show_match["city_apply_url"] = show_match["title"].apply(
                        lambda t: build_portal_url_map(
                            str(t), selected_city, int(profile["experience_years"]), res_mode, res_fresh
                        ).get("LinkedIn Jobs", "")
                    )
                    st.dataframe(
                        show_match[
                            [
                                "match_score",
                                "title",
                                "company",
                                "region_group",
                                "Salary",
                                "matched_skills",
                                "missing_skills",
                                "url",
                                "city_apply_url",
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "match_score": st.column_config.ProgressColumn(
                                "Match %", format="%.0f%%", min_value=0, max_value=100
                            ),
                            "title": "Job Title",
                            "company": "Company",
                            "region_group": "Region",
                            "Salary": f"Est. ({currency})",
                            "matched_skills": "Matched Skills ✅",
                            "missing_skills": "Missing Skills",
                            "url": st.column_config.LinkColumn("Direct", display_text="Apply ↗"),
                            "city_apply_url": st.column_config.LinkColumn(
                                f"In {selected_city}", display_text=f"{selected_city} ↗"
                            ),
                        },
                    )

                # 3) Live Market Skill-Gap Charts
                st.markdown("### 📊 Your Skill-Gap Analysis vs Live Job Market")
                have_df, miss_df = compute_skill_gap(jobs_df, profile, top_n=10)
                sg1, sg2 = st.columns(2)
                with sg1:
                    st.markdown("#### ✅ High-Demand Skills You Already Have")
                    if not have_df.empty:
                        fig_have = px.bar(
                            have_df.iloc[::-1],
                            x="Live Jobs",
                            y="Skill",
                            orientation="h",
                            color="Live Jobs",
                            color_continuous_scale="Greens",
                        )
                        fig_have.update_layout(height=300, showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=10, t=10, b=10))
                        st.plotly_chart(fig_have, use_container_width=True)
                    else:
                        st.info("No overlapping skills found yet.")

                with sg2:
                    st.markdown("#### 🚀 Top Missing Skills to Learn Next")
                    if not miss_df.empty:
                        fig_miss = px.bar(
                            miss_df.iloc[::-1],
                            x="Live Jobs",
                            y="Skill",
                            orientation="h",
                            color="Live Jobs",
                            color_continuous_scale="Oranges",
                        )
                        fig_miss.update_layout(height=300, showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=10, t=10, b=10))
                        st.plotly_chart(fig_miss, use_container_width=True)
                    else:
                        st.success("Your resume already covers the top live skills!")
    else:
        st.info("👆 Upload your **PDF / DOCX / TXT** resume (or paste your skills above) to instantly see **matching live jobs**, **Match % scores**, **missing skills**, **ML salary estimate**, and **Hyderabad Direct Apply links**!")

# =========================== TAB 1: LIVE JOB MARKET =========================
with tab_live:
    st.subheader(f"Skills → Direct Apply ({selected_city})")
    st.caption(
        f"Pick your role or skills below — every row gives instant live **Apply ↗** links in **{selected_city}** "
        "across official portals (no scraping, zero stale listings)."
    )

    p_c1, p_c2, p_c3, p_c4 = st.columns([2.2, 1, 1, 1])
    target_role = p_c1.text_input(
        "Target Role (optional — combines with skills)",
        value="Data Analyst",
        placeholder="e.g. Data Analyst, Data Scientist, AI Engineer",
        key="portal_kw",
    )
    portal_exp = p_c2.number_input("Experience (yrs)", min_value=0, max_value=20, value=0, step=1, key="portal_exp")
    portal_mode = p_c3.selectbox("Work Mode", ["Any", "Remote", "Hybrid", "On-site"], key="portal_mode")
    portal_fresh = p_c4.selectbox("Posted Within", list(FRESHNESS_OPTIONS.keys()), index=1, key="portal_fresh")

    # Compute live demand counts per skill from API snapshot
    all_skill_counts_df = extract_skill_counts(jobs_df)
    skill_demand_map = (
        dict(zip(all_skill_counts_df["Skill"], all_skill_counts_df["Job Count"]))
        if not all_skill_counts_df.empty
        else {}
    )
    default_skills = [
        "Python",
        "SQL",
        "Machine Learning",
        "AI / GenAI",
        "Power BI",
        "Excel",
        "AWS",
        "Tableau",
    ]
    skill_options = sorted(set(default_skills + list(skill_demand_map.keys())))
    selected_skills = st.multiselect(
        "Your Skills (each skill gets direct Apply links right next to it)",
        options=skill_options,
        default=["Python", "SQL", "Machine Learning", "AI / GenAI", "Power BI", "Excel"],
        key="apply_skills_multi",
    )

    # Build unified Skills -> Direct Apply rows
    apply_rows: list[dict[str, Any]] = []
    if target_role.strip() or selected_skills:
        combined_query = " ".join(
            [p for p in [target_role.strip(), " ".join(selected_skills[:3])] if p]
        )
        umap = build_portal_url_map(combined_query, selected_city, int(portal_exp), portal_mode, portal_fresh)
        row_combined: dict[str, Any] = {
            "Skill / Target": f"🎯 {target_role.strip() or 'All'} + Top Skills",
            "City": selected_city,
            "Live Demand": "Combined",
        }
        row_combined.update(umap)
        apply_rows.append(row_combined)

    if target_role.strip():
        umap_role = build_portal_url_map(target_role.strip(), selected_city, int(portal_exp), portal_mode, portal_fresh)
        row_role: dict[str, Any] = {
            "Skill / Target": f"Role: {target_role.strip()}",
            "City": selected_city,
            "Live Demand": f"{int(jobs_df['role_category'].str.lower().eq(target_role.strip().lower()).sum())} API jobs" if not jobs_df.empty else "Live",
        }
        row_role.update(umap_role)
        apply_rows.append(row_role)

    for sk in selected_skills:
        q = f"{target_role.strip()} {sk}".strip() if target_role.strip() else sk
        umap_sk = build_portal_url_map(q, selected_city, int(portal_exp), portal_mode, portal_fresh)
        cnt = skill_demand_map.get(sk)
        row_sk: dict[str, Any] = {
            "Skill / Target": sk,
            "City": selected_city,
            "Live Demand": f"{cnt} API jobs" if cnt is not None else "Live Search",
        }
        row_sk.update(umap_sk)
        apply_rows.append(row_sk)

    if apply_rows:
        apply_df = pd.DataFrame(apply_rows)
        if city_info["is_india"]:
            portal_cols = [
                c
                for c in ["LinkedIn Jobs", "Naukri.com", "Indeed India", "Foundit (Monster)", "Internshala Jobs", "Google Jobs"]
                if c in apply_df.columns
            ]
            col_labels = {
                "LinkedIn Jobs": "LinkedIn",
                "Naukri.com": "Naukri",
                "Indeed India": "Indeed",
                "Foundit (Monster)": "Foundit",
                "Internshala Jobs": "Internshala",
                "Google Jobs": "Google Jobs",
            }
        else:
            portal_cols = [
                c
                for c in ["LinkedIn Jobs", "Indeed", "Glassdoor", "Wellfound", "Google Jobs"]
                if c in apply_df.columns
            ]
            col_labels = {
                "LinkedIn Jobs": "LinkedIn",
                "Indeed": "Indeed",
                "Glassdoor": "Glassdoor",
                "Wellfound": "Wellfound",
                "Google Jobs": "Google Jobs",
            }

        col_cfg: dict[str, Any] = {
            "Skill / Target": st.column_config.TextColumn("Skill / Role", width="medium"),
            "City": st.column_config.TextColumn("Location", width="small"),
            "Live Demand": st.column_config.TextColumn("Signal", width="small"),
        }
        for pc in portal_cols:
            col_cfg[pc] = st.column_config.LinkColumn(col_labels[pc], display_text="Apply ↗")

        st.dataframe(
            apply_df[["Skill / Target", "City", "Live Demand"] + portal_cols],
            use_container_width=True,
            hide_index=True,
            column_config=col_cfg,
        )

    st.divider()
    st.subheader("Global Live API Feed (Remotive · Jobicy · Arbeitnow)")
    st.caption(
        "Real-time JSON feed updated daily. Every row shows **Detected Skills**, direct **Apply ↗**, "
        f"and a **`Find in {selected_city} ↗`** button (LinkedIn / Naukri) right next to it!"
    )

    if jobs_df.empty:
        st.warning("No live job postings available right now. Click **Refresh Live Data Now** in the sidebar.")
    else:
        if "region_group" not in jobs_df.columns:
            jobs_df["region_group"] = jobs_df.apply(
                lambda r: classify_region(str(r.get("location", "")), str(r.get("title", "")), str(r.get("source", ""))),
                axis=1,
            )

        f1, f2, f3, f4 = st.columns([2, 1.3, 1.3, 1])
        keyword = f1.text_input("Search API feed (title, company, skill)", placeholder="e.g. Python, Data Analyst, AI")
        role_opts = ["All Roles"] + sorted(jobs_df["role_category"].dropna().unique().tolist())
        sel_role = f2.selectbox("Role Category", role_opts)
        region_opts = ["All Regions", "India / Worldwide Eligible"] + sorted(
            jobs_df["region_group"].dropna().unique().tolist()
        )
        sel_region = f3.selectbox("Region Eligibility", region_opts, index=0)
        only_sal = f4.checkbox("Salary disclosed only", value=False)

        f5, f6, f7 = st.columns([2, 1.3, 1])
        loc_keyword = f5.text_input("Filter by location text", placeholder="e.g. Hyderabad, India, APAC, Worldwide, Europe")
        src_opts = ["All Sources"] + sorted(jobs_df["source"].dropna().unique().tolist())
        sel_source = f6.selectbox("Source", src_opts)
        only_remote = f7.checkbox("Remote only", value=False)

        fdf = jobs_df.copy()
        if keyword.strip():
            kw = keyword.strip().lower()
            mask = (
                fdf["title"].fillna("").str.lower().str.contains(kw, regex=False)
                | fdf["company"].fillna("").str.lower().str.contains(kw, regex=False)
                | fdf["skills"].fillna("").str.lower().str.contains(kw, regex=False)
            )
            fdf = fdf[mask]
        if sel_role != "All Roles":
            fdf = fdf[fdf["role_category"] == sel_role]
        if sel_region == "India / Worldwide Eligible":
            fdf = fdf[fdf["region_group"].isin(["India / Hyderabad", "Remote (Worldwide / APAC)"])]
        elif sel_region != "All Regions":
            fdf = fdf[fdf["region_group"] == sel_region]
        if sel_source != "All Sources":
            fdf = fdf[fdf["source"] == sel_source]
        if loc_keyword.strip():
            fdf = fdf[fdf["location"].fillna("").str.lower().str.contains(loc_keyword.strip().lower(), regex=False)]
        if only_remote:
            fdf = fdf[fdf["remote"].astype(str).str.lower() == "yes"]
        if only_sal:
            fdf = fdf[fdf["salary_mid_usd"].notna()]

        skill_df = extract_skill_counts(fdf)
        sal_series = fdf["salary_mid_usd"].dropna()
        med_sal_str = format_money(float(sal_series.median()), currency, fx_rates) if not sal_series.empty else "N/A"
        top_company = (
            fdf["company"].dropna().value_counts().index[0]
            if not fdf["company"].dropna().empty
            else "N/A"
        )
        top_skill = skill_df.iloc[0]["Skill"] if not skill_df.empty else "N/A"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Filtered Live Jobs", f"{len(fdf):,}")
        m2.metric("Median Disclosed Salary", med_sal_str)
        m3.metric("Top Hiring Company", str(top_company)[:24])
        m4.metric("Top In-Demand Skill", top_skill)

        ch1, ch2 = st.columns(2)
        with ch1:
            st.subheader("Top In-Demand Skills (Live)")
            if not skill_df.empty:
                fig_skills = px.bar(
                    skill_df.head(12).iloc[::-1],
                    x="Job Count",
                    y="Skill",
                    orientation="h",
                    color="Job Count",
                    color_continuous_scale="Tealgrn",
                )
                fig_skills.update_layout(height=360, showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_skills, use_container_width=True)
            else:
                st.info("No skills detected in current filtered subset.")

        with ch2:
            st.subheader("Live Postings by Role Category")
            role_counts = fdf["role_category"].value_counts().head(10).reset_index()
            role_counts.columns = ["Role", "Jobs"]
            if not role_counts.empty:
                fig_roles = px.bar(
                    role_counts.iloc[::-1],
                    x="Jobs",
                    y="Role",
                    orientation="h",
                    color="Jobs",
                    color_continuous_scale="Blues",
                )
                fig_roles.update_layout(height=360, showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_roles, use_container_width=True)
            else:
                st.info("No matching roles found.")

        ch3, ch4 = st.columns(2)
        with ch3:
            st.subheader(f"Disclosed Live Salaries ({currency})")
            sal_df = fdf[fdf["salary_mid_usd"].notna()].copy()
            if not sal_df.empty:
                sal_df["salary_display"] = sal_df["salary_mid_usd"].apply(
                    lambda v: convert_amount(v, currency, fx_rates)
                )
                fig_sal = px.box(
                    sal_df,
                    x="role_category",
                    y="salary_display",
                    color="source",
                    points="all",
                    labels={"role_category": "Role Category", "salary_display": currency_unit_label(currency)},
                )
                fig_sal.update_layout(height=340, xaxis_tickangle=-25, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_sal, use_container_width=True)
            else:
                st.info("No disclosed salary postings in the current filter. Uncheck filters to see live salary ranges.")

        with ch4:
            st.subheader("Live Source Breakdown")
            src_counts = fdf["source"].value_counts().reset_index()
            src_counts.columns = ["Source", "Jobs"]
            if not src_counts.empty:
                fig_src = px.pie(src_counts, names="Source", values="Jobs", hole=0.52)
                fig_src.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_src, use_container_width=True)

        st.subheader(f"Live Job Listings ({len(fdf):,} matches)")
        display_df = fdf.sort_values(by=["published_at"], ascending=False).head(100).copy()
        display_df["Salary"] = display_df["salary_mid_usd"].apply(
            lambda v: format_money(v, currency, fx_rates) if pd.notna(v) else "Not disclosed"
        )
        display_df["city_linkedin_url"] = display_df["title"].apply(
            lambda t: build_portal_url_map(str(t), selected_city, int(portal_exp), portal_mode, portal_fresh).get("LinkedIn Jobs", "")
        )
        show_cols = [
            "published_at",
            "title",
            "company",
            "location",
            "region_group",
            "Salary",
            "skills",
            "url",
            "city_linkedin_url",
        ]
        st.dataframe(
            display_df[show_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "published_at": "Posted",
                "title": "Job Title",
                "company": "Company",
                "location": "Location",
                "region_group": "Region",
                "Salary": f"Est. Annual ({currency})",
                "skills": "Detected Skills",
                "url": st.column_config.LinkColumn("Direct Apply", display_text="Apply ↗"),
                "city_linkedin_url": st.column_config.LinkColumn(
                    f"In {selected_city}",
                    display_text=f"{selected_city} ↗",
                ),
            },
        )


# ======================= TAB 2: LIVE ML PREDICTOR ===========================
with tab_predict:
    st.subheader("Predict Your Market Salary (Live ML Inference)")
    st.caption(
        f"Powered by HistGradientBoostingRegressor (R² = {hgb_metrics['r2']:.4f}) & Linear Regression "
        f"trained on {model_meta['rows_total']:,} job records across 9 features."
    )

    cats = model_meta["categories"]
    num_rng = model_meta["numeric_ranges"]

    c_left, c_right = st.columns([1.05, 1.15], gap="large")
    with c_left:
        st.markdown("#### Candidate & Role Profile")
        r1, r2 = st.columns(2)
        job_title = r1.selectbox("Job Title", cats["job_title"], index=cats["job_title"].index("Data Scientist") if "Data Scientist" in cats["job_title"] else 0)
        education_level = r2.selectbox("Education Level", cats["education_level"], index=cats["education_level"].index("Bachelor") if "Bachelor" in cats["education_level"] else 0)

        r3, r4 = st.columns(2)
        location = r3.selectbox("Location", cats["location"], index=cats["location"].index("India") if "India" in cats["location"] else 0)
        remote_work = r4.selectbox("Work Mode (Remote)", cats["remote_work"])

        r5, r6 = st.columns(2)
        industry = r5.selectbox("Industry", cats["industry"], index=cats["industry"].index("Technology") if "Technology" in cats["industry"] else 0)
        company_size = r6.selectbox("Company Size", cats["company_size"], index=cats["company_size"].index("Large") if "Large" in cats["company_size"] else 0)

        experience_years = st.slider(
            "Experience (Years)",
            min_value=int(num_rng["experience_years"]["min"]),
            max_value=int(num_rng["experience_years"]["max"]),
            value=2,
        )
        skills_count = st.slider(
            "Technical Skills Count",
            min_value=int(num_rng["skills_count"]["min"]),
            max_value=int(num_rng["skills_count"]["max"]),
            value=8,
        )
        certifications = st.slider(
            "Certifications",
            min_value=int(num_rng["certifications"]["min"]),
            max_value=int(num_rng["certifications"]["max"]),
            value=2,
        )

    input_row = pd.DataFrame(
        [
            {
                "job_title": job_title,
                "education_level": education_level,
                "industry": industry,
                "company_size": company_size,
                "location": location,
                "remote_work": remote_work,
                "experience_years": experience_years,
                "skills_count": skills_count,
                "certifications": certifications,
            }
        ]
    )[model_meta["feature_cols"]]

    pred_hgb_usd = float(hgb_model.predict(input_row)[0])
    pred_lr_usd = float(lr_model.predict(input_row)[0])
    low_usd = max(0.0, pred_hgb_usd + float(hgb_metrics.get("p10_residual", -hgb_metrics["mae"])))
    high_usd = pred_hgb_usd + float(hgb_metrics.get("p90_residual", hgb_metrics["mae"]))

    with c_right:
        st.markdown("#### Predicted Compensation")
        p1, p2 = st.columns(2)
        p1.metric(
            "HistGradientBoosting (Best)",
            format_money(pred_hgb_usd, currency, fx_rates),
            delta=f"Alt: {format_money(pred_hgb_usd, 'INR' if currency == 'USD' else 'USD', fx_rates)}",
        )
        p2.metric(
            "Linear Regression Baseline",
            format_money(pred_lr_usd, currency, fx_rates),
            delta=f"Diff: {format_money(abs(pred_hgb_usd - pred_lr_usd), currency, fx_rates)}",
            delta_color="off",
        )
        st.info(
            f"**Calibrated 80% Expected Range:** "
            f"{format_money(low_usd, currency, fx_rates)} – {format_money(high_usd, currency, fx_rates)} "
            f"(± residual P10/P90 from held-out {model_meta['rows_test']:,}-row test set)"
        )

        # Experience curve what-if simulation
        st.markdown("#### What-If Salary Growth by Experience")
        exp_range = list(range(0, 21))
        curve_df = pd.concat([input_row] * len(exp_range), ignore_index=True)
        curve_df["experience_years"] = exp_range
        curve_hgb = hgb_model.predict(curve_df)
        curve_plot = pd.DataFrame(
            {
                "Experience (Years)": exp_range,
                "Predicted": [convert_amount(v, currency, fx_rates) for v in curve_hgb],
            }
        )
        fig_curve = px.line(
            curve_plot,
            x="Experience (Years)",
            y="Predicted",
            markers=True,
            labels={"Predicted": currency_unit_label(currency)},
        )
        fig_curve.add_vline(
            x=experience_years,
            line_dash="dash",
            line_color="#10b981",
            annotation_text=f"You ({experience_years} yrs)",
        )
        fig_curve.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_curve, use_container_width=True)

    st.divider()
    st.markdown(f"#### Apply Live for `{job_title}` in `{selected_city}` ({experience_years} yrs exp)")
    pred_portals = build_portal_links(
        keyword=job_title,
        city_key=selected_city,
        experience_years=int(experience_years),
        work_mode="Remote" if remote_work == "Yes" else ("Hybrid" if remote_work == "Hybrid" else "Any"),
        freshness="Last 7 days",
    )
    btn_cols = st.columns(min(4, len(pred_portals)))
    for col, portal in zip(btn_cols, pred_portals[:4]):
        with col:
            st.link_button(
                f"{portal['name']} ↗",
                url=portal["url"],
                use_container_width=True,
            )

    if city_info["is_india"]:
        mult = float(city_info["salary_multiplier"])
        adj_hgb_usd = pred_hgb_usd * mult
        st.caption(
            f"📍 **{selected_city} City Benchmark (display adjustment ×{mult:.2f} vs India ML baseline):** "
            f"**{format_money(adj_hgb_usd, currency, fx_rates)}** — "
            f"raw ML model outputs country-level prediction ({format_money(pred_hgb_usd, currency, fx_rates)}) because the training dataset is country-level."
        )

    st.divider()
    ex1, ex2 = st.columns([1.2, 1], gap="large")
    with ex1:
        st.markdown("#### Why This Salary? (Explainable ML Breakdown)")
        st.caption("Step-by-step counterfactual impact from median baseline profile to your exact prediction.")
        base_usd, wf_steps = compute_salary_breakdown(hgb_model, input_row, model_meta)
        wf_labels = ["Baseline"] + [s["Feature"] for s in wf_steps] + ["Your Estimate"]
        wf_measures = ["absolute"] + ["relative"] * len(wf_steps) + ["total"]
        wf_vals = [convert_amount(base_usd, currency, fx_rates)] + [
            convert_amount(s["Delta_USD"], currency, fx_rates) for s in wf_steps
        ] + [0.0]
        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=wf_measures,
                x=wf_labels,
                y=wf_vals,
                increasing={"marker": {"color": "#10b981"}},
                decreasing={"marker": {"color": "#ef4444"}},
                totals={"marker": {"color": "#3b82f6"}},
                connector={"line": {"color": "rgba(148,163,184,0.45)"}},
            )
        )
        fig_wf.update_layout(
            yaxis_title=currency_unit_label(currency),
            xaxis_tickangle=-30,
        )
        style_plotly(fig_wf, height=340)
        st.plotly_chart(fig_wf, use_container_width=True)

    with ex2:
        st.markdown("#### How to Boost This Salary (ML What-If)")
        st.caption("Simulated uplift on your current profile using the trained HGB model.")
        levers_df = compute_boost_levers(hgb_model, input_row, pred_hgb_usd, model_meta)
        if not levers_df.empty:
            show_levers = levers_df.copy()
            show_levers["Estimated Uplift"] = show_levers["Gain_USD"].apply(
                lambda g: ("+" if g >= 0 else "") + format_money(g, currency, fx_rates)
            )
            show_levers["New Salary"] = show_levers["New_USD"].apply(
                lambda v: format_money(v, currency, fx_rates)
            )
            st.dataframe(
                show_levers[["Action", "Estimated Uplift", "New Salary", "Change (%)"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Change (%)": st.column_config.NumberColumn("Δ %", format="%+.1f%%"),
                },
            )

    st.divider()
    st.markdown(f"#### ML Prediction vs Live Market Postings — `{job_title}`")
    matching_live = (
        jobs_df[jobs_df["role_category"] == job_title].copy() if not jobs_df.empty else pd.DataFrame()
    )
    matching_sal = matching_live[matching_live["salary_mid_usd"].notna()] if not matching_live.empty else pd.DataFrame()

    if not matching_sal.empty:
        live_med = float(matching_sal["salary_mid_usd"].median())
        gap_pct = (pred_hgb_usd - live_med) / live_med * 100
        cm1, cm2, cm3 = st.columns(3)
        cm1.metric("ML Model Estimate", format_money(pred_hgb_usd, currency, fx_rates))
        cm2.metric(
            "Live Market Median",
            format_money(live_med, currency, fx_rates),
            delta=f"{len(matching_sal)} live salary postings",
        )
        cm3.metric("Model vs Live Market", f"{gap_pct:+.1f}%")
    else:
        st.caption(
            f"Showing {len(matching_live)} live postings matching **{job_title}** "
            "(remote APIs do not always disclose salary for every listing)."
        )

    if not matching_live.empty:
        comp_show = matching_live.head(10).copy()
        comp_show["Salary"] = comp_show["salary_mid_usd"].apply(
            lambda v: format_money(v, currency, fx_rates) if pd.notna(v) else "Not disclosed"
        )
        st.dataframe(
            comp_show[["title", "company", "location", "source", "Salary", "skills", "url"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "title": "Live Job Title",
                "company": "Company",
                "location": "Location",
                "source": "Source",
                "Salary": f"Disclosed ({currency})",
                "skills": "Skills",
                "url": st.column_config.LinkColumn("Apply", display_text="Open ↗"),
            },
        )


# ==================== TAB 3: MODEL PERFORMANCE & INSIGHTS ===================
with tab_model:
    st.subheader("Model Evaluation (Computed on Held-Out Test Set)")
    st.caption(
        f"Dataset: {model_meta['dataset_source']} · {model_meta['rows_total']:,} rows "
        f"(Train: {model_meta['rows_train']:,} | Test: {model_meta['rows_test']:,}) · "
        f"Trained: {model_meta['trained_at_utc'][:10]}"
    )

    comp_df = pd.DataFrame(
        [
            {
                "Model": lr_metrics["name"],
                "R² Score": lr_metrics["r2"],
                "MAE (USD)": lr_metrics["mae"],
                "RMSE (USD)": lr_metrics["rmse"],
                "MAPE (%)": lr_metrics["mape"],
            },
            {
                "Model": hgb_metrics["name"] + " (Best)",
                "R² Score": hgb_metrics["r2"],
                "MAE (USD)": hgb_metrics["mae"],
                "RMSE (USD)": hgb_metrics["rmse"],
                "MAPE (%)": hgb_metrics["mape"],
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    mc1, mc2 = st.columns(2)
    with mc1:
        st.subheader("Permutation Feature Importance (R² Drop)")
        imp_df = pd.DataFrame(model_meta["feature_importance"]).iloc[::-1]
        fig_imp = px.bar(
            imp_df,
            x="importance_pct",
            y="feature",
            orientation="h",
            text="importance_pct",
            color="importance_pct",
            color_continuous_scale="Viridis",
            labels={"importance_pct": "Relative Importance (%)", "feature": "Feature"},
        )
        fig_imp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_imp.update_layout(height=380, showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=30, t=20, b=10))
        st.plotly_chart(fig_imp, use_container_width=True)

    with mc2:
        st.subheader("Actual vs Predicted Salaries (Test Sample)")
        avp_df = pd.DataFrame(model_meta["actual_vs_pred_sample"])
        avp_df["actual_disp"] = avp_df["actual"].apply(lambda v: convert_amount(v, currency, fx_rates))
        avp_df["pred_disp"] = avp_df["hgb_pred"].apply(lambda v: convert_amount(v, currency, fx_rates))
        min_v = min(avp_df["actual_disp"].min(), avp_df["pred_disp"].min())
        max_v = max(avp_df["actual_disp"].max(), avp_df["pred_disp"].max())
        fig_avp = px.scatter(
            avp_df,
            x="actual_disp",
            y="pred_disp",
            color="role",
            opacity=0.7,
            hover_data=["role", "location"],
            labels={
                "actual_disp": f"Actual {currency_unit_label(currency)}",
                "pred_disp": f"Predicted {currency_unit_label(currency)}",
            },
        )
        fig_avp.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal (y = x)",
                line=dict(color="#10b981", dash="dash"),
            )
        )
        fig_avp.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_avp, use_container_width=True)

    st.subheader("250k Dataset Benchmark Explorer")
    bench_map = {
        "By Job Title": "by_job_title",
        "By Location": "by_location",
        "By Education Level": "by_education",
        "By Industry": "by_industry",
        "By Company Size": "by_company_size",
        "By Remote Work": "by_remote_work",
    }
    sel_bench = st.selectbox("Group salaries by", list(bench_map.keys()))
    bdf = pd.DataFrame(model_meta["benchmarks"][bench_map[sel_bench]])
    bdf["mean_disp"] = bdf["mean"].apply(lambda v: convert_amount(v, currency, fx_rates))
    bdf["median_disp"] = bdf["median"].apply(lambda v: convert_amount(v, currency, fx_rates))
    fig_bench = px.bar(
        bdf.sort_values("mean_disp"),
        x="mean_disp",
        y="label",
        orientation="h",
        color="mean_disp",
        color_continuous_scale="Teal",
        hover_data=["count", "median_disp"],
        labels={"mean_disp": f"Mean {currency_unit_label(currency)}", "label": sel_bench.replace("By ", "")},
    )
    fig_bench.update_layout(height=360, showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_bench, use_container_width=True)


# ==================== TAB 4: DATA PIPELINE & EXPORT =========================
with tab_pipeline:
    st.subheader("Automated Live Data Architecture")
    st.markdown(
        """
        **JobLens Live** combines real-time API ingestion, automated daily GitHub Actions ETL,
        and a trained 250,000-row Scikit-learn ML pipeline:

        1. **Real-Time API Layer (`live_jobs_fetcher.py`):** Pulls live job postings from **Remotive**, **Jobicy**,
           and **Arbeitnow** (zero API key required), plus live USD exchange rates from **Open ER-API**.
        2. **Automated Daily ETL (`.github/workflows/update_live_data.yml`):** Runs automatically every day at
           `03:30 UTC (09:00 IST)` — deduplicates new postings, updates `data/live_jobs_snapshot.csv`, and commits back to GitHub.
        3. **Graceful Fallback:** If any live API is slow or rate-limited, the app seamlessly uses the latest verified snapshot.
        4. **Production ML Inference (`models/model_hgb.joblib`):** Pre-trained `ColumnTransformer` + `HistGradientBoostingRegressor`
           pipeline serves instant predictions without retraining on every page load.
        5. **Optional Adzuna India/US Extension:** Set `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` in Streamlit Cloud Secrets
           to automatically unlock live India & US salary listings too.
        """
    )

    st.subheader("API Source Status")
    src_rows = []
    for name, info in live_meta.get("sources", {}).items():
        src_rows.append(
            {
                "Source": name,
                "Status": "Healthy" if info.get("ok") else "Error / Fallback",
                "Jobs Fetched": info.get("count", 0),
                "Notes": info.get("error") or "OK",
            }
        )
    if src_rows:
        st.dataframe(pd.DataFrame(src_rows), use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    with d1:
        if not jobs_df.empty:
            st.download_button(
                "⬇️ Download Live Jobs Snapshot (CSV)",
                data=jobs_df.to_csv(index=False).encode("utf-8"),
                file_name="joblens_live_jobs.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with d2:
        st.download_button(
            "⬇️ Download ML Model Metadata (JSON)",
            data=json.dumps(model_meta, indent=2).encode("utf-8"),
            file_name="joblens_model_metadata.json",
            mime="application/json",
            use_container_width=True,
        )

st.divider()
st.caption(
    "JobLens Live · Built by Reshma Begum · "
    "Source: https://github.com/breshmabegum/JobLens-Salary-Prediction · "
    "Live APIs: Remotive, Jobicy, Arbeitnow, Open ER-API · ML Dataset: Kaggle (hosan707)"
)
