# PLANNING.md — Natural Language Data Agent

## Project Summary

A Python-based agentic AI pipeline that bridges natural language and structured data analysis. The user asks a plain-English question; the agent autonomously decides what to query, executes pandas operations, and returns a structured answer with reasoning. Demonstrates agentic AI applied to real data work — the single strongest differentiator in Michael Keen's portfolio for AI-forward roles.

---

## Problem Statement

Data analysis today requires either writing code (barrier for non-technical users) or using rigid BI tools with fixed query interfaces (barrier for technical users who need flexibility). Neither approach scales to ad-hoc, exploratory questions asked in natural language. This project demonstrates how an LLM agent with tool use can close that gap — dynamically reasoning about a dataset's structure and writing the right queries on demand.

---

## Goals

| Goal | Success Metric |
|------|---------------|
| Demonstrate agentic loop with tool use | Agent completes multi-step queries without human guidance |
| Show real pandas execution (not mock) | Queries run against actual DataFrame; results are accurate |
| Portfolio-ready code quality | Clean architecture, error handling, documented tools |
| Reproducible demo | Notebook runs end-to-end with no external dependencies beyond API key |

---

## Target Audience

- **Hiring managers at AI-first companies** (Anthropic, OpenAI, AI deployment roles) evaluating technical AI fluency
- **Technical interviewers** assessing ability to build production-quality agentic systems
- **Data engineering / analytics peers** evaluating code quality and system design

---

## Functional Requirements

### Core Agent (`agent.py`)
- [ ] Accept a natural language question as input (CLI + importable function)
- [ ] Drive a full agentic loop: model → tool call → result → model → repeat until `end_turn`
- [ ] Return a structured dict: `{question, answer, queries_executed, confidence}`
- [ ] Handle tool errors gracefully (invalid pandas syntax, empty results)
- [ ] Support multi-step reasoning (agent may call multiple tools before answering)

### Tool Definitions (`tools.py`)
- [ ] `describe_dataframe` — shape, dtypes, sample rows
- [ ] `list_columns` — column names + dtypes
- [ ] `run_pandas_query` — execute arbitrary pandas expression against loaded DataFrame
- [ ] All tools return clean string output suitable for LLM consumption
- [ ] Error output captured and returned (not raised) so agent can recover

### Data (`data/sales_data.csv`)
- [ ] 500 rows, 12 columns, realistic distributions
- [ ] Supports aggregation, groupby, filter, correlation, time-series questions
- [ ] Reproducible via `generate_data.py`

### Demo (`demo.ipynb`)
- [ ] Six queries spanning simple aggregation → complex multi-metric analysis
- [ ] Each cell shows: question → queries executed → answer
- [ ] Runnable with a single `Run All` (given API key in env)

---

## Technical Requirements

- Python 3.9+
- `anthropic>=0.25.0` — tool use API
- Model: `claude-sonnet-4-6` for reasoning quality
- No database required — pandas DataFrame as in-memory store
- API key via environment variable (`ANTHROPIC_API_KEY`)
- No hardcoded query logic — all queries written dynamically by the model

---

## Out of Scope (v1)

- Multi-dataset joins (single DataFrame only)
- Persistent memory across sessions
- Web UI or Streamlit front-end (see future roadmap)
- Write operations (agent is read-only)
- Authentication or multi-user support

---

## Development Phases

### Phase 1 — Core (complete)
- [x] Synthetic dataset generation
- [x] Tool definitions with execution logic
- [x] Agentic loop with tool use
- [x] Structured output format
- [x] Demo notebook (6 queries)
- [x] README

### Phase 2 — Robustness (future)
- [ ] Multi-DataFrame support (join capability)
- [ ] Conversation memory (follow-up questions in context)
- [ ] Streamed output for long-running queries
- [ ] Token usage tracking and cost estimation

### Phase 3 — Deployment (future)
- [ ] Streamlit front-end with file upload
- [ ] Deploy to Streamlit Community Cloud (public URL)
- [ ] Support CSV, Excel, and Parquet input formats

---

## Dependencies

| Dependency | Version | Purpose |
|---|---|---|
| `anthropic` | >=0.25.0 | Anthropic API client + tool use |
| `pandas` | >=2.0.0 | DataFrame operations and query execution |
| `numpy` | >=1.24.0 | Synthetic data generation |
| `jupyter` | >=1.0.0 | Demo notebook runtime |

---

## Notes

- The agent uses `claude-sonnet-4-6` for the best reasoning-to-cost ratio on multi-step queries
- `run_pandas_query` supports both single-expression `eval()` and multi-line `exec()` blocks, giving the agent flexibility to write complex logic
- Confidence scoring is heuristic: high if answer is direct + short query chain, medium if multiple retries, low if error recovery was needed