"""Gemini-powered AI features for InsightIQ.

Exact dataset calculations are performed locally with Pandas first. Gemini is
used only to explain the verified calculation results and broader context.
"""
from __future__ import annotations

import json
import os
import re
from typing import Iterable

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def _read_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        return key or None
    except Exception:
        return None


def _model_name() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"


@st.cache_resource(show_spinner=False)
def _client(api_key: str):
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=30_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def get_ai_status() -> tuple[bool, str]:
    api_key = _read_api_key()
    if not api_key:
        return False, "Gemini is not configured yet. No API key was found."
    try:
        _client(api_key)
        return True, f"Gemini is configured ({_model_name()})."
    except Exception:
        return False, "Gemini client could not be initialized. Check your google-genai installation and API key."


def _safe_scalar(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def build_dataset_context(df: pd.DataFrame) -> str:
    """Build a bounded context: metadata, aggregates, top categories, and 8 rows."""
    if df is None or df.empty:
        raise ValueError("The dataset is empty. Upload a dataset with at least one row.")

    profile = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [],
        "numeric_summary": {},
        "sample_rows": [],
        "top_categorical_values": {},
    }

    for col in df.columns:
        series = df[col]
        profile["columns"].append({
            "name": str(col),
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "unique_non_null": int(series.nunique(dropna=True)),
        })

    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        desc = numeric.describe().replace({float("inf"): None, float("-inf"): None})
        profile["numeric_summary"] = desc.round(3).to_dict()

    profile["sample_rows"] = [
        {str(k): _safe_scalar(v) for k, v in row.items()}
        for row in df.head(8).to_dict(orient="records")
    ]

    for col in df.select_dtypes(exclude="number").columns[:12]:
        counts = df[col].astype("string").fillna("(missing)").value_counts().head(8)
        profile["top_categorical_values"][str(col)] = {
            str(k): int(v) for k, v in counts.items()
        }

    return json.dumps(profile, ensure_ascii=False, default=str)


def _generate(prompt: str, max_output_tokens: int = 500) -> str:
    api_key = _read_api_key()
    if not api_key:
        raise RuntimeError("Gemini API key is missing. Configure GEMINI_API_KEY first.")
    try:
        response = _client(api_key).models.generate_content(
            model=_model_name(),
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=max_output_tokens,
                temperature=0.2,
                http_options=types.HttpOptions(
                    timeout=30_000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            ),
        )
    except TimeoutError as exc:
        raise RuntimeError(
            "Gemini did not respond within 30 seconds. Check your internet connection "
            "or try again in a moment."
        ) from exc
    text = getattr(response, "text", None)
    if not text or not str(text).strip():
        raise RuntimeError("Gemini returned an empty response. Please try again.")
    return str(text).strip()


def generate_business_insights(df: pd.DataFrame) -> str:
    context = build_dataset_context(df)
    prompt = f"""
You are InsightIQ, a careful senior data analyst.
Analyze the dataset context below.

Rules:
- Use only evidence in the supplied context. Do not invent facts or calculations.
- Identify 3 to 5 notable patterns, comparisons, or trends that are supported.
- Mention data-quality concerns.
- Label recommendations as suggestions.
- If context is insufficient, say so clearly.
- Use concise Markdown headings and bullets.

DATASET CONTEXT (JSON):
{context}
"""
    return _generate(prompt, max_output_tokens=700)


def _normal(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _find_mentioned_column(df: pd.DataFrame, question: str, columns) -> str | None:
    q = _normal(question)
    matches = []
    for col in columns:
        name = _normal(str(col))
        if name and re.search(rf"\b{re.escape(name)}\b", q):
            matches.append(str(col))
    return max(matches, key=len) if matches else None


def _select_metric_column(df: pd.DataFrame, question: str) -> str | None:
    numeric_cols = list(df.select_dtypes(include="number").columns)
    if not numeric_cols:
        return None
    mentioned = _find_mentioned_column(df, question, numeric_cols)
    if mentioned:
        return mentioned

    q = _normal(question)
    semantic_hints = {
        "sales": ["sales", "revenue", "turnover", "income"],
        "profit": ["profit", "margin", "earnings"],
        "units": ["units", "quantity", "qty", "volume"],
        "price": ["price", "cost", "amount", "value"],
    }
    for col in numeric_cols:
        col_norm = _normal(col)
        if any(hint in col_norm for hints in semantic_hints.values() for hint in hints):
            if any(re.search(rf"\b{re.escape(hint)}\b", q) for hint in semantic_hints.get(
                next((key for key, hints in semantic_hints.items()
                      if any(h in col_norm for h in hints)), ""), []
            )):
                return col

    # Use a column name mentioned in the question even if it is not one of the common metrics.
    return None


def _select_group_column(df: pd.DataFrame, question: str, metric: str | None) -> str | None:
    categorical_cols = [
        c for c in df.columns
        if c != metric and (
            pd.api.types.is_object_dtype(df[c])
            or pd.api.types.is_string_dtype(df[c])
            or isinstance(df[c].dtype, pd.CategoricalDtype)
        )
    ]
    mentioned = _find_mentioned_column(df, question, categorical_cols)
    if mentioned:
        return mentioned

    q = _normal(question)
    preferred = [
        ("region", ["region", "area", "location", "territory"]),
        ("category", ["category", "product category", "type"]),
        ("segment", ["segment", "customer segment"]),
        ("product", ["product", "item"]),
        ("department", ["department", "team"]),
    ]
    for _, hints in preferred:
        for col in categorical_cols:
            col_norm = _normal(col)
            if any(hint in col_norm for hint in hints):
                return col
    return categorical_cols[0] if len(categorical_cols) == 1 else None


def calculate_dataset_answer(df: pd.DataFrame, question: str) -> dict | None:
    """Perform common exact questions locally. Returns None if intent is ambiguous."""
    if df is None or df.empty:
        raise ValueError("The dataset is empty.")
    q = _normal(question)
    if not q:
        return None

    # Simple row/quality questions.
    if any(term in q for term in ["how many rows", "number of rows", "row count", "records count"]):
        return {"kind": "exact", "result": f"The dataset contains **{len(df):,} rows**.", "data": {"rows": len(df)}}
    if any(term in q for term in ["how many columns", "number of columns", "column count"]):
        return {"kind": "exact", "result": f"The dataset contains **{len(df.columns):,} columns**.", "data": {"columns": len(df.columns)}}
    if "duplicate" in q:
        count = int(df.duplicated().sum())
        return {"kind": "exact", "result": f"The dataset contains **{count:,} duplicate rows**.", "data": {"duplicate_rows": count}}
    if "missing" in q or "null value" in q or "null values" in q:
        total = int(df.isna().sum().sum())
        by_col = df.isna().sum()
        details = {str(k): int(v) for k, v in by_col[by_col > 0].items()}
        return {
            "kind": "exact",
            "result": f"The dataset contains **{total:,} missing cells** overall.\n\n" +
                      ("\n".join(f"- **{k}:** {v}" for k, v in details.items()) if details else "No columns contain missing values."),
            "data": {"missing_cells": total, "by_column": details},
        }

    numeric = list(df.select_dtypes(include="number").columns)
    metric = _select_metric_column(df, question)
    if metric is None and len(numeric) == 1:
        metric = numeric[0]

    wants_highest = any(x in q for x in ["highest", "maximum", "max", "most", "top", "best"])
    wants_lowest = any(x in q for x in ["lowest", "minimum", "min", "least", "bottom", "worst"])
    wants_average = any(x in q for x in ["average", "mean"])
    top_match = re.search(r"\btop\s+(\d+)\b", q)
    bottom_match = re.search(r"\bbottom\s+(\d+)\b", q)
    ranking_limit = int(top_match.group(1)) if top_match else (int(bottom_match.group(1)) if bottom_match else None)
    ranking_limit = min(max(ranking_limit, 1), 20) if ranking_limit is not None else None
    wants_count = any(x in q for x in ["count", "how many"])
    wants_total = any(x in q for x in ["total", "sum"])
    wants_compare = any(x in q for x in ["compare", "comparison", "breakdown", "compare across"])

    # A plain "compare X by Y" request means compare grouped totals unless
    # the user explicitly asks for average, count, or another aggregation.
    group = _select_group_column(df, question, metric)
    if metric is not None and group is not None and (
        wants_highest or wants_lowest or wants_average or wants_total or wants_count or wants_compare
    ):
        valid = df[[group, metric]].dropna(subset=[group])
        if valid.empty:
            return {"kind": "exact", "result": f"There are no usable values to compare for **{metric}** by **{group}**.", "data": {}}
        if wants_count:
            table = valid.groupby(group, dropna=False)[metric].count().sort_values(ascending=False)
            operation = "count"
        elif wants_average:
            table = valid.groupby(group, dropna=False)[metric].mean().sort_values(ascending=not wants_highest)
            operation = "average"
        else:
            table = valid.groupby(group, dropna=False)[metric].sum().sort_values(ascending=not wants_highest)
            operation = "total"
        if ranking_limit is not None:
            ranked = table.head(ranking_limit)
            heading = "Top" if top_match else "Bottom"
            rows = [
                f"| {index} | {str(group_name)} | {float(value):,.2f} |"
                for index, (group_name, value) in enumerate(ranked.items(), start=1)
            ]
            result = (
                f"**{heading} {len(ranked)} {group} by {operation} {metric}**\n\n"
                f"| Rank | {group} | {operation.title()} {metric} |\n"
                f"|---:|---|---:|\n" + "\n".join(rows)
            )
            return {
                "kind": "exact",
                "result": result,
                "data": {"group_column": str(group), "metric": str(metric), "operation": operation,
                         "ranking": [{"rank": i, "group": str(k), "value": float(v)}
                                     for i, (k, v) in enumerate(ranked.items(), start=1)]},
            }
        if wants_highest or wants_lowest:
            target = table.index[0]
            value = float(table.iloc[0])
            direction = "highest" if wants_highest else "lowest"
            return {
                "kind": "exact",
                "result": f"**{target}** has the {direction} {operation} **{metric}**: **{value:,.2f}** (grouped by **{group}**).",
                "data": {"group_column": str(group), "metric": str(metric), "operation": operation,
                         "winning_group": str(target), "value": value,
                         "ranking": [{"group": str(k), "value": float(v)} for k, v in table.head(10).items()]},
            }
        ranking = [{"group": str(k), "value": float(v)} for k, v in table.head(10).items()]
        return {
            "kind": "exact",
            "result": f"Here are the {operation} values for **{metric}** grouped by **{group}**:\n\n" +
                      "\n".join(f"- **{item['group']}:** {item['value']:,.2f}" for item in ranking),
            "data": {"group_column": str(group), "metric": str(metric), "operation": operation, "ranking": ranking},
        }

    if metric is not None and (wants_total or wants_average or "median" in q or "maximum" in q or "minimum" in q):
        series = pd.to_numeric(df[metric], errors="coerce").dropna()
        if series.empty:
            return {"kind": "exact", "result": f"Column **{metric}** has no numeric values.", "data": {}}
        if "median" in q:
            label, value = "median", float(series.median())
        elif wants_average:
            label, value = "average", float(series.mean())
        elif "maximum" in q:
            label, value = "maximum", float(series.max())
        elif "minimum" in q:
            label, value = "minimum", float(series.min())
        else:
            label, value = "total", float(series.sum())
        return {"kind": "exact", "result": f"The {label} **{metric}** is **{value:,.2f}**.", "data": {"metric": metric, "operation": label, "value": value}}

    return None



def get_chart_data(df: pd.DataFrame, question: str) -> dict | None:
    """Return verified grouped calculation values for rendering a chart."""
    calculation = calculate_dataset_answer(df, question)
    if not calculation:
        return None

    data = calculation.get("data", {})
    ranking = data.get("ranking")
    if not ranking:
        return None

    rows = []
    for item in ranking:
        if "group" in item and "value" in item:
            rows.append({
                "group": str(item["group"]),
                "value": float(item["value"]),
            })

    if len(rows) < 2:
        return None

    return {
        "group_column": data.get("group_column", "Group"),
        "metric": data.get("metric", "Value"),
        "operation": data.get("operation", "total"),
        "rows": rows,
    }


def answer_data_question(
    df: pd.DataFrame,
    question: str,
    history: Iterable[dict] | None = None,
) -> str:
    question = (question or "").strip()
    if not question:
        raise ValueError("Enter a question first.")
    if len(question) > 1000:
        raise ValueError("Please keep the question under 1,000 characters.")

    # First: calculate against every row locally. This is the source of truth.
    calculation = calculate_dataset_answer(df, question)
    if calculation:
        verified_result = calculation["result"]
        try:
            explanation = _generate(
                "You are InsightIQ. Explain the verified calculation below in 1-3 useful sentences. "
                "Do not change its numbers, ranking, or conclusion. If useful, mention that the result "
                "was calculated from all dataset rows. Do not invent additional statistics.\n\n"
                f"USER QUESTION: {question}\n\nVERIFIED PANDAS RESULT:\n{verified_result}",
                max_output_tokens=220,
            )
            return f"{verified_result}\n\n**AI explanation**\n{explanation}"
        except Exception:
            # Keep the exact result useful even if Gemini is temporarily unavailable.
            return f"{verified_result}\n\n<small>Exact result calculated locally with Pandas. AI explanation was unavailable.</small>"

    # Fallback: Gemini can answer qualitative questions, but is told not to guess.
    context = build_dataset_context(df)
    recent_history = []
    for item in list(history or [])[-8:]:
        role = "User" if item.get("role") == "user" else "Assistant"
        content = str(item.get("content", ""))[:1000]
        recent_history.append(f"{role}: {content}")

    prompt = f"""
You are InsightIQ, an accurate AI data analyst.
Answer using only the supplied dataset context.
The full dataset is available to the application, but this context is a compact summary
and sample. Do not claim exact group rankings or calculations unless supplied here.
If exact computation is needed and not available, say so and suggest a supported question.
Distinguish observations from recommendations. Keep the answer concise.

DATASET CONTEXT (JSON):
{context}

RECENT CONVERSATION:
{chr(10).join(recent_history) if recent_history else "(none)"}

USER QUESTION:
{question}
"""
    return _generate(prompt, max_output_tokens=500)
