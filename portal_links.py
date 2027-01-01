"""Dynamic live job-portal search link builder for India cities & global roles.

Builds accurate, pre-filtered, zero-scraping direct apply/search URLs for:
LinkedIn, Naukri, Indeed India, Foundit, Internshala, Glassdoor, Wellfound,
Instahyre, and Google Jobs.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote, quote_plus

CITY_OPTIONS: dict[str, dict[str, Any]] = {
    "Hyderabad": {
        "display": "Hyderabad, Telangana, India",
        "country": "India",
        "is_india": True,
        "linkedin_loc": "Hyderabad, Telangana, India",
        "naukri_slug": "hyderabad-secunderabad",
        "naukri_loc": "hyderabad",
        "indeed_domain": "in.indeed.com",
        "indeed_loc": "Hyderabad, Telangana",
        "foundit_loc": "Hyderabad",
        "internshala_slug": "hyderabad",
        "glassdoor_domain": "www.glassdoor.co.in",
        "salary_multiplier": 1.00,
    },
    "Bengaluru": {
        "display": "Bengaluru, Karnataka, India",
        "country": "India",
        "is_india": True,
        "linkedin_loc": "Bengaluru, Karnataka, India",
        "naukri_slug": "bengaluru",
        "naukri_loc": "bengaluru",
        "indeed_domain": "in.indeed.com",
        "indeed_loc": "Bengaluru, Karnataka",
        "foundit_loc": "Bengaluru",
        "internshala_slug": "bangalore",
        "glassdoor_domain": "www.glassdoor.co.in",
        "salary_multiplier": 1.15,
    },
    "Chennai": {
        "display": "Chennai, Tamil Nadu, India",
        "country": "India",
        "is_india": True,
        "linkedin_loc": "Chennai, Tamil Nadu, India",
        "naukri_slug": "chennai",
        "naukri_loc": "chennai",
        "indeed_domain": "in.indeed.com",
        "indeed_loc": "Chennai, Tamil Nadu",
        "foundit_loc": "Chennai",
        "internshala_slug": "chennai",
        "glassdoor_domain": "www.glassdoor.co.in",
        "salary_multiplier": 0.98,
    },
    "Pune": {
        "display": "Pune, Maharashtra, India",
        "country": "India",
        "is_india": True,
        "linkedin_loc": "Pune, Maharashtra, India",
        "naukri_slug": "pune",
        "naukri_loc": "pune",
        "indeed_domain": "in.indeed.com",
        "indeed_loc": "Pune, Maharashtra",
        "foundit_loc": "Pune",
        "internshala_slug": "pune",
        "glassdoor_domain": "www.glassdoor.co.in",
        "salary_multiplier": 1.04,
    },
    "Mumbai": {
        "display": "Mumbai, Maharashtra, India",
        "country": "India",
        "is_india": True,
        "linkedin_loc": "Mumbai, Maharashtra, India",
        "naukri_slug": "mumbai",
        "naukri_loc": "mumbai",
        "indeed_domain": "in.indeed.com",
        "indeed_loc": "Mumbai, Maharashtra",
        "foundit_loc": "Mumbai",
        "internshala_slug": "mumbai",
        "glassdoor_domain": "www.glassdoor.co.in",
        "salary_multiplier": 1.12,
    },
    "Delhi NCR": {
        "display": "Delhi NCR (Gurugram / Noida), India",
        "country": "India",
        "is_india": True,
        "linkedin_loc": "Delhi, India",
        "naukri_slug": "delhi-ncr",
        "naukri_loc": "delhi-ncr",
        "indeed_domain": "in.indeed.com",
        "indeed_loc": "New Delhi, Delhi",
        "foundit_loc": "Delhi NCR",
        "internshala_slug": "delhi",
        "glassdoor_domain": "www.glassdoor.co.in",
        "salary_multiplier": 1.08,
    },
    "Remote (India)": {
        "display": "Remote — India",
        "country": "India",
        "is_india": True,
        "linkedin_loc": "India",
        "naukri_slug": "remote",
        "naukri_loc": "work from home",
        "indeed_domain": "in.indeed.com",
        "indeed_loc": "Remote",
        "foundit_loc": "Remote",
        "internshala_slug": "work-from-home",
        "glassdoor_domain": "www.glassdoor.co.in",
        "salary_multiplier": 1.02,
    },
    "All India": {
        "display": "All India",
        "country": "India",
        "is_india": True,
        "linkedin_loc": "India",
        "naukri_slug": "india",
        "naukri_loc": "",
        "indeed_domain": "in.indeed.com",
        "indeed_loc": "India",
        "foundit_loc": "India",
        "internshala_slug": "",
        "glassdoor_domain": "www.glassdoor.co.in",
        "salary_multiplier": 1.00,
    },
    "USA": {
        "display": "United States",
        "country": "USA",
        "is_india": False,
        "linkedin_loc": "United States",
        "naukri_slug": "",
        "naukri_loc": "",
        "indeed_domain": "www.indeed.com",
        "indeed_loc": "United States",
        "foundit_loc": "",
        "internshala_slug": "",
        "glassdoor_domain": "www.glassdoor.com",
        "salary_multiplier": 1.00,
    },
    "UK": {
        "display": "United Kingdom",
        "country": "UK",
        "is_india": False,
        "linkedin_loc": "United Kingdom",
        "naukri_slug": "",
        "naukri_loc": "",
        "indeed_domain": "uk.indeed.com",
        "indeed_loc": "United Kingdom",
        "foundit_loc": "",
        "internshala_slug": "",
        "glassdoor_domain": "www.glassdoor.co.uk",
        "salary_multiplier": 1.00,
    },
    "Remote (Worldwide)": {
        "display": "Remote — Worldwide",
        "country": "Remote",
        "is_india": False,
        "linkedin_loc": "Worldwide",
        "naukri_slug": "",
        "naukri_loc": "",
        "indeed_domain": "www.indeed.com",
        "indeed_loc": "Remote",
        "foundit_loc": "",
        "internshala_slug": "",
        "glassdoor_domain": "www.glassdoor.com",
        "salary_multiplier": 1.00,
    },
}

FRESHNESS_OPTIONS: dict[str, dict[str, str]] = {
    "Last 24 hours": {"linkedin": "r86400", "naukri": "1", "indeed": "1", "foundit": "1", "google": "today"},
    "Last 7 days": {"linkedin": "r604800", "naukri": "7", "indeed": "7", "foundit": "7", "google": "week"},
    "Last 30 days": {"linkedin": "r2592000", "naukri": "30", "indeed": "30", "foundit": "30", "google": "month"},
    "Any time": {"linkedin": "", "naukri": "", "indeed": "", "foundit": "", "google": ""},
}


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "data-analyst").strip().lower()).strip("-")
    return s or "data-analyst"


def build_portal_links(
    keyword: str,
    city_key: str = "Hyderabad",
    experience_years: int | None = None,
    work_mode: str = "Any",
    freshness: str = "Last 7 days",
) -> list[dict[str, str]]:
    """Return a list of portal cards with real, pre-filtered live search URLs."""
    query = (keyword or "Data Analyst").strip()
    q_slug = _slugify(query)
    city = CITY_OPTIONS.get(city_key, CITY_OPTIONS["Hyderabad"])
    fresh = FRESHNESS_OPTIONS.get(freshness, FRESHNESS_OPTIONS["Last 7 days"])

    # LinkedIn
    li_params = [f"keywords={quote_plus(query)}", f"location={quote_plus(city['linkedin_loc'])}"]
    if fresh["linkedin"]:
        li_params.append(f"f_TPR={fresh['linkedin']}")
    if work_mode == "Remote" or "Remote" in city_key:
        li_params.append("f_WT=2")
    elif work_mode == "Hybrid":
        li_params.append("f_WT=3")
    elif work_mode == "On-site":
        li_params.append("f_WT=1")
    if experience_years is not None:
        if experience_years <= 1:
            li_params.append("f_E=1%2C2")
        elif experience_years <= 3:
            li_params.append("f_E=2%2C3")
        elif experience_years <= 7:
            li_params.append("f_E=4")
        else:
            li_params.append("f_E=5%2C6")
    linkedin_url = "https://www.linkedin.com/jobs/search/?" + "&".join(li_params)

    # Indeed
    ind_params = [f"q={quote_plus(query)}", f"l={quote_plus(city['indeed_loc'])}"]
    if fresh["indeed"]:
        ind_params.append(f"fromage={fresh['indeed']}")
    if work_mode == "Remote" or "Remote" in city_key:
        ind_params.append("sc=0kf%3Aattr(DSQF7)%3B")
    indeed_url = f"https://{city['indeed_domain']}/jobs?" + "&".join(ind_params)

    # Google Jobs
    g_query = f"{query} jobs in {city['display']}"
    if work_mode == "Remote" or "Remote" in city_key:
        g_query = f"{query} remote jobs in {city['country']}"
    google_url = f"https://www.google.com/search?q={quote_plus(g_query)}&ibp=htl;jobs"

    # Glassdoor
    gd_url = (
        f"https://{city['glassdoor_domain']}/Job/jobs.htm"
        f"?sc.keyword={quote_plus(query)}&locKeyword={quote_plus(city['display'])}"
    )

    portals: list[dict[str, str]] = [
        {
            "name": "LinkedIn Jobs",
            "badge": "Top Pick",
            "description": f"Live {query} openings in {city_key} ({freshness}).",
            "url": linkedin_url,
        }
    ]

    if city["is_india"]:
        # Naukri
        nk_path = (
            f"https://www.naukri.com/{q_slug}-jobs"
            if not city["naukri_slug"] or city["naukri_slug"] == "india"
            else f"https://www.naukri.com/{q_slug}-jobs-in-{city['naukri_slug']}"
        )
        nk_params = [f"k={quote(query)}"]
        if city["naukri_loc"]:
            nk_params.append(f"l={quote(city['naukri_loc'])}")
        if experience_years is not None:
            nk_params.append(f"experience={int(experience_years)}")
        if fresh["naukri"]:
            nk_params.append(f"jobAge={fresh['naukri']}")
        if work_mode == "Remote" or "Remote" in city_key:
            nk_params.append("wfhType=2")
        elif work_mode == "Hybrid":
            nk_params.append("wfhType=3")
        naukri_url = nk_path + "?" + "&".join(nk_params)

        # Foundit (Monster India)
        fn_params = [f"query={quote_plus(query)}"]
        if city["foundit_loc"] and city["foundit_loc"] != "India":
            fn_params.append(f"locations={quote_plus(city['foundit_loc'])}")
        if fresh["foundit"]:
            fn_params.append(f"jobFreshness={fresh['foundit']}")
        if experience_years is not None:
            hi_exp = int(experience_years) + 2
            fn_params.append(f"experienceRanges={int(experience_years)}~{hi_exp}")
        foundit_url = "https://www.foundit.in/srp/results?" + "&".join(fn_params)

        # Internshala
        if city["internshala_slug"]:
            if city["internshala_slug"] == "work-from-home":
                internshala_url = f"https://internshala.com/jobs/work-from-home-{q_slug}-jobs/"
            else:
                internshala_url = f"https://internshala.com/jobs/{q_slug}-jobs-in-{city['internshala_slug']}/"
        else:
            internshala_url = f"https://internshala.com/jobs/{q_slug}-jobs/"

        portals.extend(
            [
                {
                    "name": "Naukri.com",
                    "badge": "India #1",
                    "description": f"Direct Naukri listings for {query} in {city_key}.",
                    "url": naukri_url,
                },
                {
                    "name": "Indeed India",
                    "badge": "Fast Apply",
                    "description": f"Verified employer posts in {city_key}.",
                    "url": indeed_url,
                },
                {
                    "name": "Foundit (Monster)",
                    "badge": "India",
                    "description": f"Filtered by role, {city_key} & experience.",
                    "url": foundit_url,
                },
                {
                    "name": "Internshala Jobs",
                    "badge": "Freshers",
                    "description": f"Entry-level & fresher roles in {city_key}.",
                    "url": internshala_url,
                },
                {
                    "name": "Glassdoor India",
                    "badge": "Reviews + Pay",
                    "description": f"Jobs with company reviews & salaries in {city_key}.",
                    "url": gd_url,
                },
                {
                    "name": "Google Jobs",
                    "badge": "All Career Sites",
                    "description": f"Aggregates company career pages + portals for {city_key}.",
                    "url": google_url,
                },
                {
                    "name": "Instahyre",
                    "badge": "Tech Hiring",
                    "description": "Curated product & AI/ML company hiring in India.",
                    "url": f"https://www.instahyre.com/search-jobs/?job_functions=&skills={quote_plus(query)}",
                },
            ]
        )
    else:
        portals.extend(
            [
                {
                    "name": "Indeed",
                    "badge": "Fast Apply",
                    "description": f"Live postings in {city_key}.",
                    "url": indeed_url,
                },
                {
                    "name": "Glassdoor",
                    "badge": "Reviews + Pay",
                    "description": f"Listings with salary estimates in {city_key}.",
                    "url": gd_url,
                },
                {
                    "name": "Google Jobs",
                    "badge": "All Career Sites",
                    "description": f"Aggregates company career pages for {city_key}.",
                    "url": google_url,
                },
                {
                    "name": "Wellfound",
                    "badge": "Startups",
                    "description": "Live startup roles (remote & global).",
                    "url": f"https://wellfound.com/jobs?q={quote_plus(query)}",
                },
            ]
        )

    return portals


def build_portal_url_map(
    keyword: str,
    city_key: str = "Hyderabad",
    experience_years: int | None = None,
    work_mode: str = "Any",
    freshness: str = "Last 7 days",
) -> dict[str, str]:
    """Return a {portal_name: url} mapping for compact skill-by-portal tables."""
    return {
        p["name"]: p["url"]
        for p in build_portal_links(
            keyword=keyword,
            city_key=city_key,
            experience_years=experience_years,
            work_mode=work_mode,
            freshness=freshness,
        )
    }

