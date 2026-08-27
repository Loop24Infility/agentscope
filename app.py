import os

import streamlit as st
from dotenv import load_dotenv

from agents import (
    AgentState,
    analyze,
    critique,
    finalize,
    get_clients,
    plan,
    search,
)

load_dotenv()

st.set_page_config(page_title="AgentScope — Market Research Assistant", page_icon="🔎", layout="wide")

st.title("🔎 AgentScope")
st.caption("A multi-agent research assistant: Planner → Search → Analyst → Critic → Final Report")

# --------------------------------------------------------------------------
# Sidebar: API key config
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Configuration")
    groq_key = st.text_input(
        "Groq API Key", value=os.environ.get("GROQ_API_KEY", ""), type="password"
    )
    n_queries = st.slider("Number of sub-queries", min_value=2, max_value=6, value=4)
    st.divider()
    st.markdown(
        "**About**\n\n"
        "This app orchestrates 4 specialized agents to turn one research "
        "question into a sourced, structured report:\n\n"
        "1. **Planner** — decomposes the question\n"
        "2. **Search** — pulls live web evidence with Groq\n"
        "3. **Analyst** — synthesizes a structured, cited report\n"
        "4. **Critic** — reviews for gaps, triggers follow-up search"
    )

if groq_key:
    os.environ["GROQ_API_KEY"] = groq_key

# --------------------------------------------------------------------------
# Main input
# --------------------------------------------------------------------------

question = st.text_area(
    "Research question",
    placeholder="e.g. How is Notion positioned against Coda and Airtable in the SMB market in 2026?",
    height=80,
)

run_btn = st.button("Run research pipeline", type="primary", use_container_width=False)

# --------------------------------------------------------------------------
# Pipeline execution with live trace
# --------------------------------------------------------------------------

if run_btn:
    if "final_report" in st.session_state:
        del st.session_state["final_report"]
    if not question.strip():
        st.warning("Enter a research question first.")
        st.stop()
    try:
        client = get_clients()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()

    state = AgentState(question=question)

    trace = st.container(border=True)
    trace.subheader("Agent trace")

    # --- Planner ---
    with trace.status("🧠 Planner agent: decomposing question...", expanded=True) as s:
        state.sub_queries = plan(client, question, n_queries=n_queries)
        for q in state.sub_queries:
            st.write(f"- {q}")
        s.update(label="🧠 Planner agent: done", state="complete")

    # --- Search ---
    with trace.status("🌐 Search agent: gathering evidence...", expanded=True) as s:
        state.search_results = []
        for q in state.sub_queries:
            st.write(f"Searching: *{q}*")
            result = search(client, q)
            state.search_results.append(result)
            for snip in result.snippets[:3]:
                st.caption(f"→ {snip['title']} ({snip['url']})")
        s.update(label="🌐 Search agent: done", state="complete")

    # --- Analyst ---
    with trace.status("📊 Analyst agent: drafting report...", expanded=False) as s:
        state.report = analyze(client, question, state.search_results)
        s.update(label="📊 Analyst agent: draft complete", state="complete")

    # --- Critic ---
    with trace.status("🧐 Critic agent: reviewing draft...", expanded=True) as s:
        crit = critique(client, question, state.report)
        state.critique = crit.get("critique", "")
        state.follow_up_queries = crit.get("follow_up_queries", [])
        st.write(state.critique)
        if state.follow_up_queries:
            st.write("Follow-up queries triggered:")
            for q in state.follow_up_queries:
                st.write(f"- {q}")
        s.update(label="🧐 Critic agent: review complete", state="complete")

    # --- Follow-up search + finalize ---
    if state.follow_up_queries:
        with trace.status("🌐 Search agent: follow-up round...", expanded=True) as s:
            state.follow_up_results = [search(client, q) for q in state.follow_up_queries]
            s.update(label="🌐 Follow-up search: done", state="complete")

        with trace.status("📊 Analyst agent: finalizing report...", expanded=False) as s:
            state.final_report = finalize(client, question, state.report, state.follow_up_results)
            s.update(label="📊 Analyst agent: final report ready", state="complete")
    else:
        state.final_report = state.report
        
    st.session_state.final_report = state.final_report

if "final_report" in st.session_state:
    st.divider()
    st.subheader("📄 Final Report")
    st.markdown(st.session_state.final_report)

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "⬇️ Download as Markdown",
            data=st.session_state.final_report,
            file_name="research_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    with col2:
        try:
            import io
            from markdown_pdf import MarkdownPdf, Section

            pdf = MarkdownPdf(toc_level=2)
            pdf.add_section(Section(st.session_state.final_report))
            buf = io.BytesIO()
            pdf.save(buf)
            pdf_bytes = buf.getvalue()

            st.download_button(
                "⬇️ Download as PDF",
                data=pdf_bytes,
                file_name="research_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as e:
            st.warning(f"PDF generation failed: {e}")
