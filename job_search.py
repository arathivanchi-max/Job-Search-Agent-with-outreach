"""
Job Search Agent — Planner · Tools · Memory
--------------------------------------------
Memory   UserPreferences injected as system-prompt context on every API call,
         plus mutable session state (raw results, listings, outreach drafts).

Planner  Claude runs a tool-use loop, deciding which tools to call and in
         what order based on the task description and current state.

Tools    Four discrete, independently callable units:
           search_jobs      — web search + fetch via Claude's server-side tools
           filter_jobs      — title / location / salary filter pass
           extract_listings — structured Pydantic extraction with adaptive thinking
           generate_outreach — personalised email or LinkedIn message (streamed)
"""

import json
import time
import yaml
import anthropic
from pathlib import Path
from urllib.parse import urlparse
from pydantic import BaseModel, field_validator
from typing import Optional, Union


def api_call(fn, *args, **kwargs):
    """Call an Anthropic SDK method, retrying on 429 using the retry-after header."""
    for attempt in range(6):
        try:
            return fn(*args, **kwargs)
        except anthropic.RateLimitError as e:
            retry_after = int(getattr(e.response, "headers", {}).get("retry-after", 60))
            wait = retry_after + 2          # small buffer
            print(f"\n  ⏳ Rate limited — waiting {wait}s (attempt {attempt + 1}/6)...")
            time.sleep(wait)
    return fn(*args, **kwargs)              # final attempt, let it raise if it fails


# ════════════════════════════════════════════════════════════════════════════
# Memory
# ════════════════════════════════════════════════════════════════════════════

class JobBoard(BaseModel):
    name: str
    url: str
    site_query: str


class UserPreferences(BaseModel):
    role: str
    location: str
    target_companies: list[str] = []
    salary_min: Optional[str] = None   # e.g. "150k", "$150,000", or "200k"
    skills: list[str] = []
    resume_summary: str = ""
    outreach_style: str = "email"   # "email" | "linkedin"
    top_n: int = 3
    min_results: int = 5            # keep searching until this many roles found
    max_iterations: int = 3         # hard cap on search rounds
    job_boards: list[JobBoard] = [] # boards to search, in priority order
    planner_model: str = "claude-sonnet-4-6"  # model for the planner loop

    @field_validator("role", "location", mode="before")
    @classmethod
    def join_list(cls, v: Union[str, list]) -> str:
        """Accept a list from YAML and join into a single string."""
        if isinstance(v, list):
            return " / ".join(str(x) for x in v)
        return v

    @field_validator("salary_min", mode="before")
    @classmethod
    def normalize_salary(cls, v) -> Optional[str]:
        """Accept int, str, or list — normalise to a single string."""
        if v is None:
            return None
        if isinstance(v, list):
            return " or ".join(str(x) for x in v)
        return str(v)


class AgentMemory:
    """
    Holds the candidate's preferences (static) and accumulated session state
    (dynamic) so every tool call has full context without re-passing arguments.
    """

    def __init__(self, prefs: UserPreferences):
        self.prefs = prefs
        # Mutable state built up across tool calls
        self.raw_results: str = ""
        self.filtered_results: str = ""
        self.job_listings: list[dict] = []      # accumulates across all search rounds
        self.outreach: dict[str, str] = {}      # company -> generated message
        self.search_iterations: int = 0         # how many search rounds have run
        self.tried_queries: list[str] = []      # queries already used (avoid repeats)

    def system_prompt(self) -> str:
        """Render preferences as a system prompt the planner receives every turn."""
        p = self.prefs
        lines = [
            "Job search assistant. Candidate profile:",
            f"Role: {p.role} | Location: {p.location}",
        ]
        if p.target_companies:
            lines.append(f"Companies: {', '.join(p.target_companies)}")
        if p.salary_min:
            lines.append(f"Salary min: {p.salary_min}")
        if p.skills:
            lines.append(f"Skills: {', '.join(p.skills)}")
        if p.resume_summary:
            summary = p.resume_summary[:200] + "..." if len(p.resume_summary) > 200 else p.resume_summary
            lines.append(f"Background: {summary}")
        lines += [
            "Rules: match title+location only; ask_user if profile incomplete; no fabrication.",
            f"Loop (goal={p.min_results} roles, max={p.max_iterations} rounds): ask_user→search_jobs→extract_listings; repeat with synonyms if needed; then generate_outreach top {p.top_n}.",
            f"Output: A) numbered list title|company|location|link|why  B) {p.outreach_style} draft for top {p.top_n}.",
        ]
        return "\n".join(lines)


# ════════════════════════════════════════════════════════════════════════════
# Structured schemas (used by the extract_listings tool)
# ════════════════════════════════════════════════════════════════════════════

class JobListing(BaseModel):
    title: str
    company: str
    location: str
    link: str
    salary_range: Optional[str] = None
    key_requirements: list[str]     # up to 3 bullets from the JD
    relevance_score: int            # 1-10


class JobSearchResults(BaseModel):
    jobs: list[JobListing]
    search_summary: str             # 1-2 sentence overview


# ════════════════════════════════════════════════════════════════════════════
# Tool schemas  (what the planner sees)
# ════════════════════════════════════════════════════════════════════════════

TOOL_SCHEMAS = [
    {
        "name": "ask_user",
        "description": "Ask the candidate a clarifying question. Use if profile is incomplete or ambiguous.",
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"}
            },
            "required": ["question"],
            "additionalProperties": False,
        }
    },
    {
        "name": "search_jobs",
        "description": "Search configured job boards for open roles. Returns raw listing text.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "role + location + key skills"}
            },
            "required": ["query"],
            "additionalProperties": False,
        }
    },
    {
        "name": "extract_listings",
        "description": "Filter and parse latest search results into structured records. No input needed. Call after search_jobs.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }
    },
    {
        "name": "generate_outreach",
        "description": "Generate personalised outreach for a listing (sorted by relevance, highest first).",
        "input_schema": {
            "type": "object",
            "properties": {
                "job_index": {"type": "integer", "description": "0-based index into relevance-sorted listings"},
                "style": {"type": "string", "enum": ["email", "linkedin"]}
            },
            "required": ["job_index", "style"],
            "additionalProperties": False,
        }
    },
]


# ════════════════════════════════════════════════════════════════════════════
# Tool implementations
# ════════════════════════════════════════════════════════════════════════════

def ask_user(question: str) -> str:
    """Print a clarifying question and return the candidate's answer."""
    print(f"\n[Clarification needed]\n{question}")
    answer = input("Your answer: ").strip()
    return answer or "(no answer provided)"


def search_jobs(query: str, memory: AgentMemory, client: anthropic.Anthropic, model: str) -> str:
    """Search job boards via Claude's server-side web_search + web_fetch tools."""
    p = memory.prefs
    role = p.role
    location = p.location
    companies = ", ".join(p.target_companies) if p.target_companies else ""

    boards = p.job_boards
    board_lines = "\n".join(
        f"{i+1}. {b.name} — search: {b.site_query} {role} {location}  ({b.url})"
        for i, b in enumerate(boards)
    )
    if not board_lines:
        board_lines = "LinkedIn Jobs, Indeed, Glassdoor, Greenhouse, Lever"
    company_line = f"\nAlso check direct career pages for: {companies}" if companies else ""

    # Build an explicit domain allowlist so web_fetch stays on configured boards
    allowed_domains = list({
        urlparse(b.url).netloc.lstrip("www.")
        for b in boards
        if urlparse(b.url).netloc
    })
    if companies:
        # Allow direct company career pages too (e.g. careers.stripe.com)
        allowed_domains.append("careers pages of: " + companies)
    domain_restriction = (
        f"\nIMPORTANT: Only use web_fetch on URLs from these domains: {', '.join(allowed_domains)}. "
        "Do NOT fetch URLs from any other domain (e.g. greenhouse.io, lever.co, workday.com). "
        "If a search result links to a different domain, skip it — record only what the search snippet shows."
        if allowed_domains else ""
    )

    prompt = (
        f"{query}\n\n"
        f"Search for '{role}' in '{location}' on:\n{board_lines}{company_line}\n\n"
        f"For each open role record: title, company, location, URL, salary (if shown), 3-5 requirements. "
        f"Stop at {p.min_results + 2} real positions. No fabrication."
        f"{domain_restriction}"
    )

    board_names = ", ".join(b.name for b in boards) if boards else "job boards"
    iteration = memory.search_iterations + 1
    print(f"\n  Searching {board_names}...")

    searches_done: set[str] = set()
    fetches_done: set[str] = set()

    with client.messages.stream(
        model="claude-haiku-4-5",   # Haiku has higher TPM limits; search is I/O not reasoning
        max_tokens=4096,
        tools=[
            {"type": "web_search_20260209", "name": "web_search", "allowed_callers": ["direct"]},
            {"type": "web_fetch_20260209",  "name": "web_fetch",  "allowed_callers": ["direct"]},
        ],
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for event in stream:
            if event.type == "content_block_start":
                block = event.content_block
                if block.type == "server_tool_use":
                    if block.name == "web_search":
                        q = (getattr(block, "input", {}) or {}).get("query", "")
                        if q and q not in searches_done:
                            searches_done.add(q)
                            print(f"  🔍 {q}")
                    elif block.name == "web_fetch":
                        url = (getattr(block, "input", {}) or {}).get("url", "")
                        if url and url not in fetches_done:
                            fetches_done.add(url)
                            domain = urlparse(url).netloc or url
                            print(f"  🌐 {domain}")
        final = stream.get_final_message()

    print(f"  ✓ Round {iteration} complete — {len(searches_done)} searches, {len(fetches_done)} pages fetched")
    memory.raw_results = "\n".join(b.text for b in final.content if b.type == "text")
    memory.search_iterations += 1
    memory.tried_queries.append(query)
    # Return compact ack — raw text stays in memory, not in conversation history
    return f"Search complete. {len(searches_done)} queries run, {len(fetches_done)} pages fetched. Call extract_listings next."


def extract_listings(
    memory: AgentMemory, client: anthropic.Anthropic
) -> str:
    """Filter + parse raw_results from memory using Haiku (cheap structured extraction)."""
    p = memory.prefs
    salary_criterion = f"- Drop roles that don't meet salary: {p.salary_min}. Keep unlisted.\n" if p.salary_min else ""
    skills_str = ", ".join(p.skills) if p.skills else "relevant background"

    prompt = (
        f"Keep only '{p.role}' roles in '{p.location}' (remote/hybrid ok). {salary_criterion}"
        f"Extract: title, company, location, link, salary_range, key_requirements (≤3), relevance_score 1-10. "
        f"Include a 1-sentence search_summary.\n\nListings:\n{memory.raw_results[:3000]}"
    )

    response = api_call(
        client.messages.parse,
        model="claude-haiku-4-5",
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
        output_format=JobSearchResults,
    )
    results: JobSearchResults = response.parsed_output

    # Accumulate — merge new listings, deduplicating by link
    existing_links = {j["link"] for j in memory.job_listings}
    new_jobs = [j.model_dump() for j in results.jobs if j.link not in existing_links]
    memory.job_listings.extend(new_jobs)

    total = len(memory.job_listings)
    iteration = memory.search_iterations
    need_more = total < p.min_results and iteration < p.max_iterations

    # Print top 3 to terminal for the user
    all_sorted = sorted(memory.job_listings, key=lambda j: j["relevance_score"], reverse=True)
    print(f"\n  Top jobs so far ({total} total):")
    for job in all_sorted[:3]:
        salary = f"  |  {job['salary_range']}" if job.get("salary_range") else ""
        print(f"    [{job['relevance_score']}/10] {job['title']} — {job['company']}")
        print(f"           {job['location']}{salary}")
        print(f"           {job['link']}")

    # Return a compact summary to the planner (saves tokens)
    lines = [
        f"Round {iteration} complete. New: {len(new_jobs)}. Total: {total}/{p.min_results}.",
        f"Summary: {results.search_summary}",
        "",
    ]
    for i, job in enumerate(all_sorted[:3]):
        salary = f" | {job['salary_range']}" if job.get("salary_range") else ""
        lines.append(f"[{i}] [{job['relevance_score']}/10] {job['title']} -- {job['company']} | {job['location']}{salary}")
        lines.append(f"     {job['link']}")
        lines.append("")

    if need_more:
        lines += [
            f"LOOP STATUS: CONTINUE — only {total}/{p.min_results} results so far "
            f"({p.max_iterations - iteration} round(s) remaining).",
            "Run another search_jobs with a broader or synonym query.",
            f"Queries already tried: {memory.tried_queries}",
        ]
    else:
        reason = (
            f"reached {total}/{p.min_results} required roles"
            if total >= p.min_results
            else f"hit max iterations ({p.max_iterations})"
        )
        lines.append(f"LOOP STATUS: DONE — {reason}. Proceed to generate_outreach.")

    return "\n".join(lines)


def generate_outreach(
    job_index: int,
    style: str,
    memory: AgentMemory,
    client: anthropic.Anthropic,
    model: str,
) -> str:
    """Stream a personalised outreach message for one listing."""
    sorted_jobs = sorted(memory.job_listings, key=lambda j: j["relevance_score"], reverse=True)
    if job_index >= len(sorted_jobs):
        return f"Error: job_index {job_index} out of range ({len(sorted_jobs)} listings available)"

    job = sorted_jobs[job_index]
    p = memory.prefs
    candidate = p.resume_summary or f"An experienced {p.role} based in {p.location}."
    skills = ", ".join(p.skills) if p.skills else "strong relevant background"

    format_instructions = (
        "LinkedIn: connection note (≤300 chars) then follow-up message (100-150 words). Label each."
        if style == "linkedin"
        else "Email: subject + 150-200 word professional outreach, ready to send."
    )

    prompt = (
        f"Outreach for: {job['title']} at {job['company']} ({job['location']})\n"
        f"Requirements: {', '.join(job['key_requirements'])}\n"
        f"Link: {job['link']}\n"
        f"Candidate: {candidate} | Skills: {skills}\n\n"
        f"{format_instructions}\n"
        "Hook: specific to this role/company. Connect background to 2-3 requirements. "
        "No cliches. Clear call to action."
    )

    parts: list[str] = []
    with api_call(
        client.messages.stream,
        model="claude-haiku-4-5",
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
            parts.append(text)
    print()

    result = "".join(parts)
    memory.outreach[job["company"]] = result
    return result


# ════════════════════════════════════════════════════════════════════════════
# Planner
# ════════════════════════════════════════════════════════════════════════════

def _dispatch(
    name: str,
    inp: dict,
    memory: AgentMemory,
    client: anthropic.Anthropic,
    model: str,
) -> str:
    """Route a tool call from the planner to the correct implementation."""
    if name == "ask_user":
        return ask_user(inp["question"])
    if name == "search_jobs":
        return search_jobs(inp["query"], memory, client, model)
    if name == "extract_listings":
        return extract_listings(memory, client)
    if name == "generate_outreach":
        return generate_outreach(
            inp["job_index"],
            inp.get("style", memory.prefs.outreach_style),
            memory, client, model,
        )
    return f"Unknown tool: {name}"


class Planner:
    """
    Drives the agentic loop.  Claude sees the candidate memory as its system
    prompt and chooses which tools to call -- and in what order -- until the
    task is complete.
    """

    def __init__(self, memory: AgentMemory):
        self.memory = memory
        self.client = anthropic.Anthropic(max_retries=5)   # auto retry with backoff
        self.model = memory.prefs.planner_model

    def run(self, task: str) -> None:
        messages: list[dict] = [{"role": "user", "content": task}]

        print(f"\n{'='*62}")
        print("Job Search Agent  --  Planner | Tools | Memory")
        print(f"{'='*62}")
        print(f"Task: {task}\n")

        step = 0
        while True:
            response = api_call(
                self.client.messages.create,
                model=self.model,
                max_tokens=1024,
                system=[{
                    "type": "text",
                    "text": self.memory.system_prompt(),
                    "cache_control": {"type": "ephemeral"},  # cache across planner turns
                }],
                tools=TOOL_SCHEMAS,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                for block in response.content:
                    if block.type == "text" and block.text.strip():
                        print(f"\n{block.text}")
                break

            if response.stop_reason != "tool_use":
                break

            # Execute every tool the planner requested this turn
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                step += 1
                print(f"\n[Step {step}]  {block.name}")
                # Echo a compact input preview (skip large text blobs)
                if block.name not in ("filter_jobs", "extract_listings"):
                    preview = json.dumps(block.input)[:120]
                    print(f"  -> {preview}")

                result = _dispatch(block.name, block.input, self.memory, self.client, self.model)

                # Echo result preview (outreach is already streamed inline)
                if block.name not in ("generate_outreach",):
                    preview = result[:200].replace("\n", " ")
                    print(f"  ok {preview}...")

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

            # Trim previous tool_result turns to a short stub — they're already
            # processed and don't need to stay in full in the context window.
            for msg in messages:
                if msg["role"] == "user" and isinstance(msg["content"], list):
                    for item in msg["content"]:
                        if isinstance(item, dict) and item.get("type") == "tool_result":
                            text = item.get("content", "")
                            if isinstance(text, str) and len(text) > 120:
                                item["content"] = text[:120] + " …[truncated]"

            messages.append({"role": "user", "content": tool_results})


# ════════════════════════════════════════════════════════════════════════════
# Configure and run
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    config_path = Path(__file__).parent / "config.yaml"
    with config_path.open() as f:
        prefs = UserPreferences(**yaml.safe_load(f))

    memory = AgentMemory(prefs)
    planner = Planner(memory)

    board_names = ", ".join(b.name for b in prefs.job_boards) or "job boards"
    planner.run(
        f"Search {board_names} for currently open {prefs.role} positions in {prefs.location}. "
        f"Filter, extract the top {prefs.top_n} matches, and generate personalised "
        f"{prefs.outreach_style}s for each."
    )
