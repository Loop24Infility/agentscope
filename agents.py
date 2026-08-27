"""
Multi-agent orchestration for the Market & Competitive Research Assistant.

Pipeline:
    Planner Agent   -> decomposes the research question into focused sub-queries
    Search Agent    -> runs ALL sub-queries in PARALLEL via ThreadPoolExecutor
    Analyst Agent   -> synthesizes all findings into a structured report
    Critic Agent    -> reviews the report, flags gaps, optionally triggers
                       one extra round of targeted search (also parallel)

Each step is a plain function so the Streamlit UI can call them one at a
time and render live progress (this is what makes it feel like a real
"agent trace" rather than a single black-box call).
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Iterator

from openai import OpenAI, APIStatusError

MODEL = "openai/gpt-oss-120b"
SEARCH_MODEL = "groq/compound-mini"


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class SearchResult:
    query: str
    snippets: list[dict] = field(default_factory=list)  # {title, url, content}


@dataclass
class AgentState:
    question: str
    sub_queries: list[str] = field(default_factory=list)
    search_results: list[SearchResult] = field(default_factory=list)
    report: str = ""
    critique: str = ""
    follow_up_queries: list[str] = field(default_factory=list)
    follow_up_results: list[SearchResult] = field(default_factory=list)
    final_report: str = ""


# --------------------------------------------------------------------------
# Clients
# --------------------------------------------------------------------------

def get_clients() -> OpenAI:
    groq_key = os.environ.get("GROQ_API_KEY")
    if not groq_key:
        raise RuntimeError("Missing API key. Set GROQ_API_KEY in your environment or .env file.")
    return OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")


# --------------------------------------------------------------------------
# Agent 1: Planner
# --------------------------------------------------------------------------

def _response_text(response) -> str:
    return (response.choices[0].message.content or "").strip()


def _complete(client: OpenAI, prompt: str, max_tokens: int, model: str = MODEL):
    for attempt in range(4):
        try:
            return client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
        except APIStatusError as e:
            if attempt == 3 or e.status_code not in (413, 429, 500, 502, 503):
                raise
            time.sleep(6)


def _stream_complete(client: OpenAI, prompt: str, max_tokens: int, model: str = MODEL) -> Iterator[str]:
    """Streaming version of _complete — yields text chunks as they arrive."""
    stream = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def plan(client: OpenAI, question: str, n_queries: int = 4) -> list[str]:
    """Decompose the research question into focused, independently-searchable sub-queries."""
    prompt = f"""You are a research planning agent. A user wants a market/competitive
research report on the following topic:

"{question}"

Break this down into exactly {n_queries} focused sub-questions that, together, would
let an analyst write a comprehensive report. Cover distinct angles such as:
market size/trends, key competitors, recent news/funding/M&A, pricing/positioning,
regulatory or risk factors -- pick whichever are most relevant to this topic.

Respond ONLY with a JSON array of strings, no preamble, no markdown fences.
Example: ["sub-question 1", "sub-question 2"]
"""
    resp = _complete(client, prompt, max_tokens=500)
    text = _response_text(resp)
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
        if isinstance(data, str):
            return [data]
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return [f"General research on: {question}"]


# --------------------------------------------------------------------------
# Agent 2: Search  (parallel-capable)
# --------------------------------------------------------------------------

def search(client: OpenAI, sub_query: str, max_results: int = 5) -> SearchResult:
    """Run one sub-query with Groq Compound's built-in browser search."""

    # Truncate overly long queries that cause 413 Request Entity Too Large
    if len(sub_query) > 400:
        sub_query = sub_query[:400] + "..."

    prompt = f"""Search the web for: {sub_query}

Return a concise, factual evidence summary with the most relevant source URLs.
Use no more than {max_results} sources and clearly separate each source."""
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(
                model=SEARCH_MODEL,
                messages=[{"role": "user", "content": prompt}],
                extra_body={"compound_custom": {"tools": {"enabled_tools": ["web_search"]}}},
            )
            snippets = [{"title": "Groq web search", "url": "", "content": _response_text(resp)}]
            return SearchResult(query=sub_query, snippets=snippets)
        except APIStatusError as e:
            if attempt == 3:
                snippets = [{"title": "Search API Error", "url": "", "content": f"Search failed persistently with error {e.status_code}. Skipping."}]
                return SearchResult(query=sub_query, snippets=snippets)
            if e.status_code not in (413, 429, 500, 502, 503):
                snippets = [{"title": "Search API Error", "url": "", "content": f"Search failed with fatal error {e.status_code}. Skipping."}]
                return SearchResult(query=sub_query, snippets=snippets)
            time.sleep(6)

    # Fallback just in case
    return SearchResult(query=sub_query, snippets=[{"title": "Error", "url": "", "content": "Unknown error"}])


def search_parallel(
    client: OpenAI,
    queries: list[str],
    max_workers: int = 4,
    progress_cb: Callable[[SearchResult], None] | None = None,
) -> list[SearchResult]:
    """Run multiple search queries in parallel using a thread pool.
    
    Returns results in the same order as `queries` (not completion order).
    Calls `progress_cb(result)` as each individual result arrives so the
    UI can render live updates.
    """
    results: dict[int, SearchResult] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Map future -> original index so we can re-order later
        future_to_idx = {
            executor.submit(search, client, q): i
            for i, q in enumerate(queries)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            result = future.result()
            results[idx] = result
            if progress_cb:
                progress_cb(result)

    # Return in original query order
    return [results[i] for i in range(len(queries))]


# --------------------------------------------------------------------------
# Agent 3: Analyst
# --------------------------------------------------------------------------

def _format_results_for_prompt(results: list[SearchResult], max_chars: int = 12000) -> str:
    blocks = []
    for r in results:
        block = f"### Sub-question: {r.query}\n"
        for i, s in enumerate(r.snippets, 1):
            block += f"[{i}] {s['title']} ({s['url']})\n{s['content']}\n\n"
        blocks.append(block)
    full_text = "\n".join(blocks)
    if len(full_text) > max_chars:
        return full_text[:max_chars] + "\n...[EVIDENCE TRUNCATED DUE TO TOKEN LIMITS]"
    return full_text


def analyze(client: OpenAI, question: str, results: list[SearchResult]) -> str:
    """Synthesize all gathered search results into a structured report."""
    evidence = _format_results_for_prompt(results)
    prompt = f"""You are a senior market research analyst. Using ONLY the evidence below,
write a structured research report answering this question:

"{question}"

EVIDENCE:
{evidence}

Write the report with these sections:
1. Executive Summary (3-4 sentences)
2. Key Findings (one subsection per sub-question, with inline citation markers
   like [1], [2] referencing the numbered sources under each sub-question)
3. Risks & Open Questions
4. Conclusion (a proper wrap-up)
5. Sources (list all unique URLs used)

Be concrete and quantitative where the evidence supports it. Do not invent
facts not present in the evidence. If evidence is thin on a point, say so
explicitly rather than filling the gap.
"""
    resp = _complete(client, prompt, max_tokens=3500)
    return _response_text(resp)


def analyze_stream(client: OpenAI, question: str, results: list[SearchResult]) -> Iterator[str]:
    """Streaming version of analyze — yields text chunks for live UI rendering."""
    evidence = _format_results_for_prompt(results)
    prompt = f"""You are a senior market research analyst. Using ONLY the evidence below,
write a structured research report answering this question:

"{question}"

EVIDENCE:
{evidence}

Write the report with these sections:
1. Executive Summary (3-4 sentences)
2. Key Findings (one subsection per sub-question, with inline citation markers
   like [1], [2] referencing the numbered sources under each sub-question)
3. Risks & Open Questions
4. Conclusion (a proper wrap-up)
5. Sources (list all unique URLs used)

Be concrete and quantitative where the evidence supports it. Do not invent
facts not present in the evidence. If evidence is thin on a point, say so
explicitly rather than filling the gap.
"""
    yield from _stream_complete(client, prompt, max_tokens=3500)


# --------------------------------------------------------------------------
# Agent 4: Critic
# --------------------------------------------------------------------------

def critique(client: OpenAI, question: str, report: str) -> dict:
    """Review the draft report; flag gaps and propose follow-up search queries."""
    prompt = f"""You are a skeptical research editor reviewing a draft report on:

"{question}"

DRAFT REPORT:
{report}

Identify up to 3 concrete gaps, unsupported claims, or missing angles.
Then propose up to 3 follow-up search queries that would fill those gaps.
If the report is already solid and no follow-up is needed, return an empty
list for follow_up_queries.

Respond ONLY with JSON in this exact shape, no markdown fences:
{{"critique": "short paragraph", "follow_up_queries": ["...", "..."]}}
"""
    resp = _complete(client, prompt, max_tokens=500)
    text = _response_text(resp)
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            if isinstance(data.get("follow_up_queries"), str):
                data["follow_up_queries"] = [data["follow_up_queries"]]
            return data
        return {"critique": "Draft seems okay.", "follow_up_queries": []}
    except json.JSONDecodeError:
        return {"critique": "Draft looks okay, but JSON parsing failed.", "follow_up_queries": []}


def finalize(
    client: OpenAI,
    question: str,
    report: str,
    follow_up_results: list[SearchResult],
) -> str:
    """Merge follow-up evidence into the final report."""
    if not follow_up_results:
        return report

    evidence = _format_results_for_prompt(follow_up_results, max_chars=8000)

    # Truncate report just in case it ballooned, to stay under 8k tokens total
    safe_report = report if len(report) < 10000 else report[:10000] + "\n...[TRUNCATED]"

    prompt = f"""You previously drafted this research report on "{question}":

{safe_report}

New follow-up evidence has been gathered to address gaps:
{evidence}

Revise and return the FULL final report, integrating this new evidence
where relevant. Keep the same section structure. Update the Sources list
to include any new URLs used.
"""
    resp = _complete(client, prompt, max_tokens=3500)
    return _response_text(resp)


def finalize_stream(
    client: OpenAI,
    question: str,
    report: str,
    follow_up_results: list[SearchResult],
) -> Iterator[str]:
    """Streaming version of finalize."""
    if not follow_up_results:
        yield report
        return

    evidence = _format_results_for_prompt(follow_up_results, max_chars=8000)
    safe_report = report if len(report) < 10000 else report[:10000] + "\n...[TRUNCATED]"

    prompt = f"""You previously drafted this research report on "{question}":

{safe_report}

New follow-up evidence has been gathered to address gaps:
{evidence}

Revise and return the FULL final report, integrating this new evidence
where relevant. Keep the same section structure. Update the Sources list
to include any new URLs used.
"""
    yield from _stream_complete(client, prompt, max_tokens=3500)


# --------------------------------------------------------------------------
# Full pipeline (used by non-Streamlit callers / testing)
# --------------------------------------------------------------------------

def run_pipeline(question: str, progress_cb: Callable[[str], None] | None = None) -> AgentState:
    def log(msg: str):
        if progress_cb:
            progress_cb(msg)

    client = get_clients()
    state = AgentState(question=question)

    log("Planning sub-queries...")
    state.sub_queries = plan(client, question)

    log("Searching (parallel)...")
    state.search_results = search_parallel(client, state.sub_queries)

    log("Drafting report...")
    state.report = analyze(client, question, state.search_results)

    log("Critiquing report...")
    crit = critique(client, question, state.report)
    state.critique = crit.get("critique", "")
    state.follow_up_queries = crit.get("follow_up_queries", [])

    if state.follow_up_queries:
        log("Running follow-up searches (parallel)...")
        state.follow_up_results = search_parallel(client, state.follow_up_queries)
        log("Finalizing report...")
        state.final_report = finalize(client, question, state.report, state.follow_up_results)
    else:
        state.final_report = state.report

    return state
