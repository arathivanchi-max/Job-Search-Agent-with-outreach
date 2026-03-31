"""
Job Search Agent
----------------
Pipeline:
  1. Search  — Claude uses web_search + web_fetch to find open roles
  2. Extract — Structured Pydantic parsing of raw results
  3. Outreach — Tailored email/message per top role (streamed)

Usage:
    python agent.py
"""

import anthropic
from pydantic import BaseModel
from typing import Optional


# ── Preferences ───────────────────────────────────────────────────────────────

class UserPreferences(BaseModel):
    role: str                           # e.g. "Senior Software Engineer"
    location: str                       # e.g. "San Francisco, CA" or "Remote"
    target_companies: list[str] = []    # e.g. ["Stripe", "Anthropic"]
    salary_min: Optional[int] = None    # e.g. 150000
    skills: list[str] = []              # e.g. ["Python", "distributed systems"]
    resume_summary: str = ""            # short bio for tailored outreach


# ── Structured output schemas ─────────────────────────────────────────────────

class JobListing(BaseModel):
    title: str
    company: str
    location: str
    link: str
    salary_range: Optional[str] = None
    key_requirements: list[str]
    relevance_score: int                # 1–10 match to user preferences


class JobSearchResults(BaseModel):
    jobs: list[JobListing]
    search_summary: str                 # 1–2 sentence overview of findings


# ── Agent ─────────────────────────────────────────────────────────────────────

class JobSearchAgent:
    def __init__(self):
        self.client = anthropic.Anthropic()
        self.model = "claude-opus-4-6"

    # Step 1: web search → raw text
    def _search_raw(self, prefs: UserPreferences) -> str:
        companies = ", ".join(prefs.target_companies) if prefs.target_companies else "leading tech companies"
        salary_hint = f" with salary above ${prefs.salary_min:,}" if prefs.salary_min else ""
        skills_hint = f" requiring {', '.join(prefs.skills)}" if prefs.skills else ""

        prompt = f"""Search for currently open {prefs.role} positions in {prefs.location}{salary_hint}{skills_hint}.

Priority companies: {companies}

Search LinkedIn Jobs, Indeed, Greenhouse boards, Lever boards, and direct company career pages.
Find 5–8 relevant open positions.

For each role record:
- Exact job title
- Company name
- Location (note remote/hybrid if mentioned)
- Direct application URL
- Salary range (if listed)
- 3–5 key requirements from the job description

List all results clearly."""

        # Stream the search — web calls can be slow
        with self.client.messages.stream(
            model=self.model,
            max_tokens=8192,
            tools=[
                {"type": "web_search_20260209", "name": "web_search"},
                {"type": "web_fetch_20260209",  "name": "web_fetch"},
            ],
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            final = stream.get_final_message()

        return "\n".join(b.text for b in final.content if b.type == "text")

    # Step 2: raw text → structured JobSearchResults
    def _extract_structured(self, raw: str, prefs: UserPreferences) -> JobSearchResults:
        salary_criterion = f"- Salary at least ${prefs.salary_min:,}\n" if prefs.salary_min else ""
        skills_str = ", ".join(prefs.skills) if prefs.skills else "any"

        prompt = f"""Here are raw job search results:

{raw}

Extract and structure every job listing. For each, assign a relevance_score (1–10) based on:
- Role match: {prefs.role}
- Location: {prefs.location}
- Skills: {skills_str}
{salary_criterion}
Also write a 1–2 sentence search_summary."""

        response = self.client.messages.parse(
            model=self.model,
            max_tokens=4096,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": prompt}],
            output_format=JobSearchResults,
        )
        return response.parsed_output

    # Step 3: generate tailored outreach for one role
    def _generate_outreach(self, job: JobListing, prefs: UserPreferences) -> str:
        candidate = prefs.resume_summary or f"An experienced {prefs.role} based in {prefs.location}."
        skills = ", ".join(prefs.skills) if prefs.skills else "strong relevant background"

        prompt = f"""Write a personalized outreach email for this job:

Role:         {job.title} at {job.company}
Location:     {job.location}
Requirements: {', '.join(job.key_requirements)}
Link:         {job.link}

Candidate:    {candidate}
Skills:       {skills}

Write a professional, warm message (150–200 words) that:
1. Opens with a specific hook about this company or role (not generic)
2. Connects the candidate's background to 2–3 key requirements
3. Shows genuine interest — avoid clichés like "I am excited to apply"
4. Ends with a clear, low-friction call to action

Include a Subject line. Format it ready to send."""

        with self.client.messages.stream(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            final = stream.get_final_message()
        return next(b.text for b in final.content if b.type == "text")

    # Full pipeline
    def run(self, prefs: UserPreferences) -> None:
        print(f"\nSearching for {prefs.role} roles in {prefs.location}...")
        if prefs.target_companies:
            print(f"Target companies: {', '.join(prefs.target_companies)}")
        print()

        # 1. Search
        raw = self._search_raw(prefs)

        # 2. Structure
        results = self._extract_structured(raw, prefs)
        print(f"Summary: {results.search_summary}\n")

        sorted_jobs = sorted(results.jobs, key=lambda j: j.relevance_score, reverse=True)
        print(f"Found {len(sorted_jobs)} roles:\n")
        print("=" * 62)

        for i, job in enumerate(sorted_jobs, 1):
            salary = f"  |  {job.salary_range}" if job.salary_range else ""
            print(f"{i}. [{job.relevance_score}/10]  {job.title} — {job.company}")
            print(f"     {job.location}{salary}")
            print(f"     {job.link}")
            print(f"     Reqs: {' • '.join(job.key_requirements[:3])}")
            print()

        # 3. Outreach for top 3
        top_jobs = sorted_jobs[:3]
        print("=" * 62)
        print("Tailored outreach for top 3 roles")
        print("=" * 62)

        for job in top_jobs:
            print(f"\n── {job.title} @ {job.company} ──\n")
            print(self._generate_outreach(job, prefs))
            print()


# ── Configure and run ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    prefs = UserPreferences(
        role="Senior Software Engineer",
        location="San Francisco, CA",
        target_companies=["Anthropic", "Stripe", "Linear", "Vercel"],
        salary_min=180_000,
        skills=["Python", "distributed systems", "API design"],
        resume_summary=(
            "5 years building backend infrastructure at scale. "
            "Led the API platform team at a Series B startup, shipping features "
            "used by 10K+ developers. Strong Python, Go, and PostgreSQL. "
            "Passionate about developer tooling and clean API design."
        ),
    )

    agent = JobSearchAgent()
    agent.run(prefs)
