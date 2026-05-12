"""
tools.py
--------
Tool definitions for the Natural Language Data Agent.

Each tool has two parts:
  1. A schema dict consumed by the Anthropic tool-use API (passed in the `tools=` list).
  2. An executor function that accepts the tool's input kwargs and a reference to the
     live pandas DataFrame, then returns a plain-string result.

The agent (agent.py) maps tool names -> executor functions via TOOL_EXECUTORS.
"""

from __future__ import annotations

import traceback
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Tool schemas (Anthropic tool-use API format)
# ---------------------------------------------------------------------------

TOOL_DESCRIBE_DATAFRAME = {
    "name": "describe_dataframe",
    "description": (
        "Return a summary of the loaded DataFrame including its shape, column names, "
        "data types, and the first 5 rows. Call this first to understand the dataset "
        "structure before writing queries."
    ),
    "input_schema": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}

TOOL_LIST_COLUMNS = {
    "name": "list_columns",
    "description": (
        "Return a concise list of every column name alongside its data type. "
        "Useful when you need a quick reference to column names and types without "
        "the full describe_dataframe output."
    ),
    "input_schema": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}

TOOL_RUN_PANDAS_QUERY = {
    "name": "run_pandas_query",
    "description": (
        "Execute a pandas expression against the DataFrame (available as `df`) and "
        "return the result as a formatted string. Use standard pandas syntax. "
        "Examples:\n"
        "  df['revenue'].sum()\n"
        "  df.groupby('region')['revenue'].sum().sort_values(ascending=False)\n"
        "  df[df['returned'] == True].shape[0]\n"
        "  df[df['date'] >= '2026-04-01'].groupby('product_category')['revenue'].mean()\n"
        "Always assign multi-step computations to intermediate variables if needed. "
        "The expression must be a single evaluable Python expression or a short "
        "block of statements ending with a value expression."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "A pandas expression or short code block to execute. "
                    "The DataFrame is accessible as `df`. "
                    "The final expression's value will be returned as a string."
                ),
            }
        },
        "required": ["query"],
    },
}

# All schemas in one list — passed directly to the Anthropic API
ALL_TOOLS = [TOOL_DESCRIBE_DATAFRAME, TOOL_LIST_COLUMNS, TOOL_RUN_PANDAS_QUERY]


# ---------------------------------------------------------------------------
# Executor functions
# ---------------------------------------------------------------------------

def execute_describe_dataframe(df: pd.DataFrame, **_kwargs: Any) -> str:
    """Return shape, dtypes, and head(5) as a readable string."""
    lines = [
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns",
        "",
        "Column dtypes:",
    ]
    for col, dtype in df.dtypes.items():
        lines.append(f"  {col}: {dtype}")

    lines.append("")
    lines.append("First 5 rows:")
    lines.append(df.head(5).to_string(index=False))

    lines.append("")
    lines.append("Numeric summary (revenue, unit_price, quantity, discount_pct):")
    numeric_cols = ["revenue", "unit_price", "quantity", "discount_pct"]
    available = [c for c in numeric_cols if c in df.columns]
    if available:
        lines.append(df[available].describe().round(2).to_string())

    return "\n".join(lines)


def execute_list_columns(df: pd.DataFrame, **_kwargs: Any) -> str:
    """Return column names with data types."""
    lines = ["Columns and data types:"]
    for col, dtype in df.dtypes.items():
        sample = df[col].dropna().iloc[0] if not df[col].dropna().empty else "N/A"
        lines.append(f"  {col:<25} {str(dtype):<15}  sample: {sample!r}")
    return "\n".join(lines)


def execute_run_pandas_query(df: pd.DataFrame, query: str, **_kwargs: Any) -> str:
    """
    Execute a pandas expression against `df`.

    Supports:
      - Single expressions:  df['revenue'].sum()
      - Multi-line blocks ending with a value expression

    Returns the result as a formatted string, or an error message.
    """
    if not query or not query.strip():
        return "Error: empty query string."

    # Build execution namespace
    import numpy as np  # noqa: F401 — available inside exec context

    namespace: dict[str, Any] = {"df": df, "pd": pd, "np": np}

    query = query.strip()

    try:
        # Try eval first (single expression)
        result = eval(query, namespace)  # noqa: S307
    except SyntaxError:
        # Multi-line block: exec and capture last expression
        lines = query.splitlines()
        *preamble, last_line = lines

        try:
            if preamble:
                exec("\n".join(preamble), namespace)  # noqa: S102
            result = eval(last_line, namespace)  # noqa: S307
        except Exception as exc:
            return (
                f"Error executing query:\n  {exc}\n\n"
                f"Query attempted:\n{query}\n\n"
                f"Traceback:\n{traceback.format_exc()}"
            )
    except Exception as exc:
        return (
            f"Error executing query:\n  {exc}\n\n"
            f"Query attempted:\n{query}\n\n"
            f"Traceback:\n{traceback.format_exc()}"
        )

    # Serialize result to a readable string
    return _format_result(result, query)


def _format_result(result: Any, query: str) -> str:
    """Convert a pandas/numpy/Python result to a human-readable string."""
    if result is None:
        return "(query returned None)"

    if isinstance(result, pd.DataFrame):
        if result.empty:
            return "Result: empty DataFrame"
        preview = result.head(50)
        out = f"DataFrame ({result.shape[0]} rows x {result.shape[1]} cols)"
        if result.shape[0] > 50:
            out += f" — showing first 50 rows"
        out += ":\n" + preview.to_string()
        return out

    if isinstance(result, pd.Series):
        if result.empty:
            return "Result: empty Series"
        preview = result.head(50)
        out = f"Series (length {len(result)})"
        if len(result) > 50:
            out += " — showing first 50"
        out += ":\n" + preview.to_string()
        return out

    if isinstance(result, (int, float)):
        return f"Result: {result:,.4f}" if isinstance(result, float) else f"Result: {result:,}"

    # numpy scalar
    try:
        import numpy as np
        if isinstance(result, (np.integer, np.floating)):
            return f"Result: {float(result):,.4f}"
    except ImportError:
        pass

    return f"Result: {result}"


# ---------------------------------------------------------------------------
# Dispatch map used by agent.py
# ---------------------------------------------------------------------------

TOOL_EXECUTORS: dict[str, Any] = {
    "describe_dataframe": execute_describe_dataframe,
    "list_columns": execute_list_columns,
    "run_pandas_query": execute_run_pandas_query,
}
