import io
import os
import threading

import streamlit as st
from dotenv import load_dotenv

from agents import (
    AgentState,
    analyze_stream,
    critique,
    finalize_stream,
    get_clients,
    plan,
    search_parallel,
    SearchResult,
)

load_dotenv()

st.set_page_config(
    page_title="AgentScope — Market Research Assistant",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 AgentScope")
st.caption("A multi-agent research assistant: Planner → Search (parallel) → Analyst (streaming) → Critic → Final Report")

# --------------------------------------------------------------------------
# Sidebar: API key config
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Configuration")
    groq_key = st.text_input(
        "Groq API Key", value=os.environ.get("GROQ_API_KEY", ""), type="password"
    )
    n_queries = st.slider("Number of sub-queries", min_value=2, max_value=6, value=4)
    st.divider()
    st.markdown(
        "**How it works**\n\n"
        "1. 🧠 **Planner** — decomposes your question\n"
        "2. ⚡ **Search** — runs all queries in **parallel**\n"
        "3. ✍️ **Analyst** — streams the report live\n"
        "4. 🧐 **Critic** — reviews for gaps\n"
        "5. 🔁 **Follow-up** — parallel re-search if needed"
    )
    st.divider()
    st.caption("Powered by [Groq](https://groq.com)")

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

run_btn = st.button("🚀 Run research pipeline", type="primary", use_container_width=False)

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
    trace.subheader("🔍 Agent Trace")

    # --- Planner ---
    with trace.status("🧠 Planner: decomposing question...", expanded=True) as s:
        state.sub_queries = plan(client, question, n_queries=n_queries)
        for q in state.sub_queries:
            st.write(f"- {q}")
        s.update(label=f"🧠 Planner: {len(state.sub_queries)} sub-queries planned", state="complete")

    # --- Parallel Search ---
    with trace.status(f"⚡ Search: running {len(state.sub_queries)} queries in parallel...", expanded=True) as s:
        completed_count = 0
        lock = threading.Lock()
        search_status = st.empty()
        search_status.info(f"⏳ 0 / {len(state.sub_queries)} queries completed...")
        search_log = st.container()

        def on_result(result: SearchResult):
            nonlocal completed_count
            with lock:
                completed_count += 1
                search_status.info(f"⏳ {completed_count} / {len(state.sub_queries)} queries completed...")
                with search_log:
                    st.write(f"✅ **{result.query[:80]}{'...' if len(result.query) > 80 else ''}**")

        state.search_results = search_parallel(
            client,
            state.sub_queries,
            max_workers=min(len(state.sub_queries), 4),
            progress_cb=on_result,
        )
        search_status.success(f"✅ All {len(state.sub_queries)} queries done")
        s.update(label=f"⚡ Search: {len(state.sub_queries)} queries completed in parallel", state="complete")

    # --- Analyst (streaming) ---
    with trace.status("✍️ Analyst: writing report...", expanded=True) as s:
        report_placeholder = st.empty()
        streamed_text = ""
        for chunk in analyze_stream(client, question, state.search_results):
            streamed_text += chunk
            report_placeholder.markdown(streamed_text + "▌")  # blinking cursor effect
        report_placeholder.markdown(streamed_text)
        state.report = streamed_text
        s.update(label="✍️ Analyst: draft report complete", state="complete")

    # --- Critic ---
    with trace.status("🧐 Critic: reviewing draft...", expanded=True) as s:
        crit = critique(client, question, state.report)
        state.critique = crit.get("critique", "")
        state.follow_up_queries = crit.get("follow_up_queries", [])
        st.info(f"**Critique:** {state.critique}")
        if state.follow_up_queries:
            st.write("**Follow-up searches triggered:**")
            for q in state.follow_up_queries:
                st.write(f"- {q}")
        else:
            st.write("✅ No follow-up needed.")
        s.update(label="🧐 Critic: review complete", state="complete")

    # --- Follow-up parallel search + streaming finalize ---
    if state.follow_up_queries:
        with trace.status(f"⚡ Follow-up search: {len(state.follow_up_queries)} queries in parallel...", expanded=True) as s:
            fu_completed = 0
            fu_lock = threading.Lock()
            fu_status = st.empty()
            fu_status.info(f"⏳ 0 / {len(state.follow_up_queries)} follow-up queries completed...")

            def on_fu_result(result: SearchResult):
                nonlocal fu_completed
                with fu_lock:
                    fu_completed += 1
                    fu_status.info(f"⏳ {fu_completed} / {len(state.follow_up_queries)} follow-up queries completed...")
                    st.write(f"✅ {result.query[:80]}")

            state.follow_up_results = search_parallel(
                client,
                state.follow_up_queries,
                max_workers=min(len(state.follow_up_queries), 4),
                progress_cb=on_fu_result,
            )
            fu_status.success(f"✅ All follow-up queries done")
            s.update(label="⚡ Follow-up search: complete", state="complete")

        with trace.status("✍️ Analyst: finalizing report...", expanded=True) as s:
            final_placeholder = st.empty()
            final_text = ""
            for chunk in finalize_stream(client, question, state.report, state.follow_up_results):
                final_text += chunk
                final_placeholder.markdown(final_text + "▌")
            final_placeholder.markdown(final_text)
            state.final_report = final_text
            s.update(label="✍️ Analyst: final report complete", state="complete")
    else:
        state.final_report = state.report

    st.session_state.final_report = state.final_report

# --------------------------------------------------------------------------
# Report output + downloads
# --------------------------------------------------------------------------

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
