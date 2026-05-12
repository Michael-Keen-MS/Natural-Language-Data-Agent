"""
agent.py
--------
Natural Language Data Agent

Accepts a plain-English question about the sales dataset and returns a
structured answer by running an agentic loop with Claude claude-sonnet-4-6:

  1. Load data/sales_data.csv into a pandas DataFrame.
  2. Send the question + tool definitions to the Anthropic API.
  3. Execute any tool calls Claude makes (describe_dataframe, list_columns,
     run_pandas_query) and feed the results back.
  4. Repeat until Claude produces a final text answer.
  5. Return a structured dict: {question, answer, queries_executed, confidence}.

Usage
-----
  # As a module
  from agent import ask
  result = ask("Which region had the highest revenue last quarter?")

  # From the command line
  python agent.py "What was the total revenue in April 2026?"
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv()

import pandas as pd

# ------------------------------------------------------------------
# Ensure anthropic is installed
# ------------------------------------------------------------------
try:
    import anthropic
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "anthropic"])
    import anthropic  # type: ignore

from tools import ALL_TOOLS, TOOL_EXECUTORS

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
MODEL = "claude-sonnet-4-6"
DATA_PATH = Path(__file__).parent / "data" / "sales_data.csv"
MAX_ITERATIONS = 20   # safety cap on the agentic loop

SYSTEM_PROMPT = """\
You are a data analyst assistant. You have access to a sales DataFrame (`df`) \
via tool calls. When asked a question about the data:

1. First, use describe_dataframe or list_columns to understand the dataset.
2. Use run_pandas_query to compute exactly what is needed.
3. Synthesize the tool results into a clear, concise natural-language answer.
4. Be specific — include actual numbers, percentages, and names from the data.
5. If a query fails, adjust your approach and try again.

Always prefer simple, correct pandas over complex one-liners. \
Break multi-step analyses into separate tool calls."""

# ------------------------------------------------------------------
# Data loading (singleton)
# ------------------------------------------------------------------
_df: pd.DataFrame | None = None


def _load_dataframe() -> pd.DataFrame:
    global _df
    if _df is None:
        if not DATA_PATH.exists():
            raise FileNotFoundError(
                f"Dataset not found at {DATA_PATH}. "
                "Run `python generate_data.py` first."
            )
        _df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    return _df


# ------------------------------------------------------------------
# Core agent function
# ------------------------------------------------------------------

def ask(question: str, verbose: bool = False) -> dict[str, Any]:
    """
    Ask a natural-language question about the sales dataset.

    Parameters
    ----------
    question : str
        A plain-English question about the data.
    verbose : bool
        If True, print the agentic loop steps to stdout.

    Returns
    -------
    dict with keys:
      question         : str   — the original question
      answer           : str   — Claude's final synthesized answer
      queries_executed : list  — pandas queries that were run
      confidence       : str   — "high" | "medium" | "low"
    """
    df = _load_dataframe()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Set it before running the agent."
        )

    client = anthropic.Anthropic(api_key=api_key)

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": question}
    ]

    queries_executed: list[str] = []
    final_answer: str = ""
    iterations = 0

    if verbose:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print(f"{'='*60}")

    while iterations < MAX_ITERATIONS:
        iterations += 1

        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=ALL_TOOLS,
            messages=messages,
        )

        if verbose:
            print(f"\n[Iteration {iterations}] stop_reason={response.stop_reason}")

        # ---- Collect tool calls from this response turn ----
        tool_calls_this_turn = []
        text_blocks = []

        for block in response.content:
            if block.type == "tool_use":
                tool_calls_this_turn.append(block)
                if verbose:
                    print(f"  Tool call: {block.name}({json.dumps(block.input, indent=2)})")
            elif block.type == "text":
                text_blocks.append(block.text)

        # Append assistant turn to messages
        messages.append({"role": "assistant", "content": response.content})

        # ---- If no tool calls, Claude is done ----
        if response.stop_reason == "end_turn" or not tool_calls_this_turn:
            final_answer = "\n".join(text_blocks).strip()
            break

        # ---- Execute tool calls and build tool_result blocks ----
        tool_results = []
        for tool_call in tool_calls_this_turn:
            tool_name = tool_call.name
            tool_input = tool_call.input or {}

            executor = TOOL_EXECUTORS.get(tool_name)
            if executor is None:
                result_str = f"Unknown tool: {tool_name}"
            else:
                try:
                    result_str = executor(df=df, **tool_input)
                    # Track pandas queries specifically
                    if tool_name == "run_pandas_query" and "query" in tool_input:
                        queries_executed.append(tool_input["query"])
                except Exception as exc:
                    result_str = f"Tool execution error: {exc}"

            if verbose:
                preview = result_str[:300] + ("..." if len(result_str) > 300 else "")
                print(f"  Result preview: {preview}")

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_call.id,
                "content": result_str,
            })

        # Append tool results as a user turn
        messages.append({"role": "user", "content": tool_results})

        # Small backoff to be kind to rate limits on rapid loops
        if iterations > 5:
            time.sleep(0.5)

    if not final_answer:
        final_answer = "The agent reached the maximum number of iterations without a definitive answer."

    # ---- Assess confidence ----
    confidence = _assess_confidence(final_answer, queries_executed, iterations)

    result = {
        "question": question,
        "answer": final_answer,
        "queries_executed": queries_executed,
        "confidence": confidence,
    }

    if verbose:
        print(f"\n{'='*60}")
        print(f"Answer: {final_answer}")
        print(f"Queries executed ({len(queries_executed)}): {queries_executed}")
        print(f"Confidence: {confidence}")
        print(f"{'='*60}\n")

    return result


def _assess_confidence(answer: str, queries: list[str], iterations: int) -> str:
    """
    Heuristic confidence scoring:
      high   — answer contains numbers AND queries were executed
      medium — answer contains some data references but fewer queries
      low    — no queries run, or answer is very short / generic
    """
    has_numbers = any(char.isdigit() for char in answer)
    has_queries = len(queries) > 0

    if has_numbers and has_queries and len(answer) > 50:
        return "high"
    elif has_queries or has_numbers:
        return "medium"
    else:
        return "low"


# ------------------------------------------------------------------
# CLI / __main__
# ------------------------------------------------------------------

def _print_result(result: dict[str, Any]) -> None:
    """Pretty-print a result dict."""
    print("\n" + "=" * 60)
    print(f"QUESTION:  {result['question']}")
    print("-" * 60)
    print(f"ANSWER:\n{result['answer']}")
    print("-" * 60)
    print(f"QUERIES EXECUTED ({len(result['queries_executed'])}):")
    for q in result["queries_executed"]:
        print(f"  > {q}")
    print(f"CONFIDENCE: {result['confidence']}")
    print("=" * 60 + "\n")


DEMO_QUESTIONS = [
    "What was the total revenue across all orders?",
    "Which sales rep had the highest average deal size?",
    "What is the return rate by product category?",
]

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Single question from CLI argument
        question = " ".join(sys.argv[1:])
        result = ask(question, verbose=True)
        _print_result(result)
    else:
        # Run the three demo questions
        print("Running demo questions (set ANTHROPIC_API_KEY to run live)...\n")
        for q in DEMO_QUESTIONS:
            try:
                result = ask(q, verbose=True)
                _print_result(result)
            except EnvironmentError as e:
                print(f"Skipping (no API key): {e}")
                break
            except Exception as e:
                print(f"Error on question '{q}': {e}")
