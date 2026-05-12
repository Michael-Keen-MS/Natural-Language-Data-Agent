# Natural Language Data Agent

An agentic AI pipeline that answers natural language questions about datasets using the Anthropic API, Claude's tool use capability, and pandas execution.

---

## How It Works

The agent receives a plain-English question, then runs an agentic loop where Claude autonomously decides which tools to call, inspects the dataset, writes and executes pandas queries, and synthesizes a final answer.

```
User Question
     |
     v
Claude (claude-sonnet-4-6)
     |
     |-- tool_call: describe_dataframe --> shape, dtypes, sample rows
     |-- tool_call: list_columns        --> column names + dtypes
     |-- tool_call: run_pandas_query    --> execute pandas expression
     |        (loop until answer ready)
     v
Structured Answer
  { question, answer, queries_executed, confidence }
```

---

## Architecture

| File | Purpose |
|------|---------|
| `agent.py` | Core agent: loads data, drives the agentic loop, returns structured result |
| `tools.py` | Tool definitions (schema + execution logic) for the Anthropic tool-use API |
| `data/sales_data.csv` | 500-row synthetic sales dataset |
| `demo.ipynb` | Jupyter notebook with 6 example queries across complexity levels |

### Tools Available to the Agent

1. **`describe_dataframe`** — Returns shape, dtypes, and sample rows so Claude can understand the dataset structure before querying.
2. **`run_pandas_query`** — Accepts a pandas expression string and executes it against the live DataFrame. Results are returned as a formatted string.
3. **`list_columns`** — Returns all column names with their data types for quick reference.

---

## Example Queries

**Q: Which sales rep had the highest average deal size?**
```
Queries executed:
  df.groupby('sales_rep')['revenue'].mean().sort_values(ascending=False).head(1)

Answer: Jordan Mitchell had the highest average deal size at $4,823.
```

**Q: What is the return rate by product category?**
```
Queries executed:
  df.groupby('product_category')['returned'].mean().sort_values(ascending=False)

Answer: Electronics has the highest return rate at 18.4%, followed by Furniture at 14.1%.
```

**Q: Which customer segment has the highest discount rate?**
```
Queries executed:
  df.groupby('customer_segment')['discount_pct'].mean().sort_values(ascending=False)
  df.groupby('customer_segment')[['discount_pct','returned']].mean().corr()

Answer: Enterprise customers receive the highest average discount (22.3%) and also show
a moderate positive correlation with returns (r=0.41).
```

---

## Setup

```bash
git clone https://github.com/Michael-Keen-MS/Natural-Language-Data-Agent.git
cd Natural-Language-Data-Agent
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here   # Windows: set ANTHROPIC_API_KEY=your_key_here
```

### Run the agent

```bash
python agent.py "What was total revenue last month?"
```

### Run the demo notebook

```bash
jupyter notebook demo.ipynb
```

---

## Tech Stack

- **[Anthropic Python SDK](https://github.com/anthropic-ai/anthropic-sdk-python)** — API client with tool use support
- **Claude claude-sonnet-4-6** — The model driving the agentic reasoning loop
- **pandas** — DataFrame operations and query execution
- **numpy** — Numerical support for synthetic data generation
- **Tool Use API** — Claude natively decides when and how to call each tool

---

## About This Project

Built as a portfolio demonstration of agentic AI applied to data engineering — combining LLM reasoning with real data analysis tooling. The agent does not rely on pre-written SQL or hard-coded logic; it dynamically determines what to query based on the question and dataset structure.
