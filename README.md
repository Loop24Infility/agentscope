# AgentScope — Multi-Agent Research Assistant

> A Streamlit app powered by **Groq** that orchestrates four specialized LLM agents to turn a single research question into a structured, sourced report — with a live "agent trace" showing each step in real time.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?logo=streamlit)
![Groq](https://img.shields.io/badge/Groq-API-f55036)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

---

## ✨ What it does

Most "chatbot" demos call an LLM once. This project demonstrates **real agent orchestration**:

1. **Planner Agent** — Decomposes your question into focused sub-queries
2. **Search Agent** — Runs live web search per sub-query using Groq Compound
3. **Analyst Agent** — Synthesizes a structured, cited report (no hallucinations — evidence-only prompting)
4. **Critic Agent** — Reviews the draft, flags gaps, triggers a second search round if needed

---

## 🏗️ Architecture

```
User question
     │
     ▼
Planner Agent  ──► decomposes into N focused sub-questions
     │
     ▼
Search Agent   ──► Groq Compound web search per sub-question (live data)
     │
     ▼
Analyst Agent  ──► synthesizes structured Markdown report, cites sources inline
     │
     ▼
Critic Agent   ──► reviews draft, flags gaps, proposes follow-up queries
     │
     ├── (if gaps found) ──► Search Agent (round 2) ──► Analyst re-synthesizes
     │
     ▼
Final Report   ──► Download as PDF or Markdown
```

**Models used:**
| Role | Model |
|---|---|
| Planner / Analyst / Critic | `openai/gpt-oss-120b` via Groq |
| Search | `groq/compound-mini` (built-in web search) |

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/Loop24Infility/agentscope.git
cd agentscope
python -m venv venv && source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure your API key

```bash
cp .env.example .env
# Open .env and set GROQ_API_KEY=gsk_...
```

Get a free Groq API key at [console.groq.com/keys](https://console.groq.com/keys).

> **Tip:** You can also paste the key directly into the sidebar at runtime — no `.env` needed.

### 3. Run

```bash
streamlit run app.py
```

---

## 📦 Project Structure

```
agentscope/
├── app.py            # Streamlit UI — orchestrates agents step-by-step
├── agents.py         # All agent logic: plan, search, analyze, critique, finalize
├── requirements.txt  # Python dependencies
├── .env.example      # Template for secrets
└── .gitignore
```

---

## ⚠️ Groq Rate Limits

On the free `on_demand` tier, Groq enforces an **8,000 TPM (tokens per minute)** limit. The app handles this with:

- Automatic **retry with backoff** on 429 / 413 errors
- Evidence **character truncation** to keep prompts under the TPM ceiling
- A **2-second pause** between sequential search calls

To remove these constraints, [upgrade to Groq Dev Tier](https://console.groq.com/settings/billing).

---

## 🛠️ Possible Extensions

See the [upgrade suggestions](#-upgrade-roadmap) below for ideas on turning this into a production-grade ML project.

---

## 📄 License

MIT
