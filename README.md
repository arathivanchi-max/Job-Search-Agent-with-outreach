# Job Search Agent with Outreach

An agentic job search tool powered by Claude. It searches job boards, filters and extracts matching listings, and generates personalised outreach messages — all driven by a single `config.yaml`.

## How it works

The agent runs a **Planner → Tools → Memory** loop:

1. **Planner** (Claude Sonnet) decides which tools to call and in what order.
2. **Tools** do the actual work — web search, filtering, extraction, outreach writing.
3. **Memory** (`AgentMemory`) holds your preferences and accumulates results across search rounds.

### Tools

| Tool | Description |
|---|---|
| `ask_user` | Asks a clarifying question if the profile is incomplete |
| `search_jobs` | Searches configured job boards via live web search + fetch (Claude Haiku) |
| `extract_listings` | Filters and parses raw results into structured records (Pydantic) |
| `generate_outreach` | Writes a personalised email or LinkedIn message for a listing (streamed) |

### Search loop

```
ask_user (if needed) → search_jobs → extract_listings → check count
  └─ if < min_results and rounds remain: repeat with synonym/broader query
  └─ once done: generate_outreach for top N
```

## Setup

```bash
pip install anthropic pydantic pyyaml
export ANTHROPIC_API_KEY=your_key_here
```

## Configuration

Edit `config.yaml` before running:

```yaml
role:
  - "Staff Software Engineer"
location:
  - "San Francisco Bay Area"
  - "Remote"
target_companies: []          # leave empty to search all companies
salary_min:
  - "150k"
skills:
  - "C++"
  - "Embedded Linux"
  - "AI"
resume_summary: >
  Brief background used to personalise outreach messages.

job_boards:
  - name: "LinkedIn Jobs"
    url: "https://www.linkedin.com/jobs/search/"
    site_query: "site:linkedin.com/jobs"

outreach_style: "email"       # "email" or "linkedin"
top_n: 3                      # number of outreach messages to generate
min_results: 5                # keep searching until this many roles found
max_iterations: 3             # hard cap on search rounds
planner_model: "claude-sonnet-4-6"
```

## Usage

```bash
python job_search.py
```

The agent will print each step as it runs — searches, pages fetched, top listings found, and the final outreach drafts.

## Models

| Task | Model | Reason |
|---|---|---|
| Planner loop | `claude-sonnet-4-6` (configurable) | Reasoning and tool orchestration |
| Job search (web) | `claude-haiku-4-5` | High TPM limits; I/O-bound task |
| Extract listings | `claude-haiku-4-5` | Cheap structured extraction |
| Generate outreach | `claude-haiku-4-5` | Writing task; fast and cost-effective |
