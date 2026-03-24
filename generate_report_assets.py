from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dataset_loader import load_workbook_sheets


BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "report_assets"
WORKBOOK_PATH = BASE_DIR / "marketplace_agent_eval_dataset.xlsx"

CHECK = chr(10003)
DASH = chr(8212)


def classify_trace_quality_band(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    if value <= 2.0:
        return "low_1_2"
    if value >= 3.0:
        return "high_3_4"
    return "mixed_2_to_3"


def build_assets() -> None:
    ASSETS_DIR.mkdir(exist_ok=True)

    sheets = load_workbook_sheets(WORKBOOK_PATH)
    golden = sheets["Offline_GoldenSet"].copy()
    trace = sheets["Offline_TraceEval"].copy()
    tool = sheets["Offline_ToolCallEval"].copy()
    metrics_reference = sheets["Metrics_Reference"].copy()

    trace["action_correct_bool"] = trace["action_correct"].astype(str).str.strip().eq(CHECK)
    trace["quality_score_num"] = pd.to_numeric(
        trace["reasoning_quality"].astype(str).str.extract(r"(\d+)")[0],
        errors="coerce",
    )
    tool["args_match_bool"] = tool["args_match"].astype(str).str.strip().eq(CHECK)
    tool["is_fail"] = tool["pass_fail"].astype(str).str.upper().eq("FAIL")
    tool["has_missing_args"] = (
        tool["missing_args"].astype(str).str.strip().ne(DASH)
        & tool["missing_args"].astype(str).str.strip().ne("")
    )
    tool["has_extra_args"] = (
        tool["extra_args"].astype(str).str.strip().ne(DASH)
        & tool["extra_args"].astype(str).str.strip().ne("")
    )
    tool["has_hallucinated_tool"] = (
        tool["hallucinated_tool"].astype(str).str.lower().eq("yes")
    )
    question_meta = golden[["question_id", "category", "difficulty"]].copy()

    trace_by_question = trace.merge(question_meta, on="question_id", how="left")

    difficulty_accuracy = (
        trace_by_question.groupby("difficulty", as_index=False)
        .agg(
            trace_steps=("step_num", "count"),
            correct_steps=("action_correct_bool", "sum"),
            trace_step_correctness=("action_correct_bool", "mean"),
        )
        .sort_values("difficulty")
    )
    difficulty_accuracy["trace_step_correctness_pct"] = (
        100 * difficulty_accuracy["trace_step_correctness"]
    )
    difficulty_accuracy.to_csv(ASSETS_DIR / "difficulty_accuracy.csv", index=False)

    trace_quality_by_question = trace.groupby("question_id", as_index=False).agg(
        avg_reasoning_score=("quality_score_num", "mean")
    )
    tool_precision_by_question = tool.groupby("question_id", as_index=False).agg(
        tool_calls=("eval_id", "count"),
        tool_precision=("args_match_bool", "mean"),
        fail_count=("is_fail", "sum"),
    )
    reasoning_tool = trace_quality_by_question.merge(
        tool_precision_by_question, on="question_id", how="inner"
    )
    reasoning_tool["tool_precision_pct"] = 100 * reasoning_tool["tool_precision"]
    reasoning_tool["reasoning_band"] = reasoning_tool["avg_reasoning_score"].apply(
        classify_trace_quality_band
    )
    reasoning_tool.to_csv(ASSETS_DIR / "reasoning_vs_tool_precision.csv", index=False)

    category_trace_by_question = trace_by_question.groupby(
        ["question_id", "category"], as_index=False
    ).agg(question_trace_step_correctness=("action_correct_bool", "mean"))
    category_trace_pooled = trace_by_question.groupby("category", as_index=False).agg(
        pooled_trace_step_correctness=("action_correct_bool", "mean")
    )
    category_tool = (
        tool.merge(question_meta[["question_id", "category"]], on="question_id", how="left")
        .groupby("category", as_index=False)
        .agg(
            tool_calls=("eval_id", "count"),
            pass_count=("args_match_bool", "sum"),
            fail_count=("is_fail", "sum"),
        )
    )
    category_tool["avg_tool_precision"] = (
        category_tool["pass_count"] / category_tool["tool_calls"]
    )
    category_tool["avg_tool_fail_rate"] = (
        category_tool["fail_count"] / category_tool["tool_calls"]
    )
    category_summary = (
        question_meta.groupby("category", as_index=False)
        .agg(question_count=("question_id", "nunique"))
        .merge(
            category_trace_by_question.groupby("category", as_index=False).agg(
                avg_trace_step_correctness_question_weighted=(
                    "question_trace_step_correctness",
                    "mean",
                )
            ),
            on="category",
            how="left",
        )
        .merge(category_trace_pooled, on="category", how="left")
        .merge(
            category_tool[["category", "avg_tool_precision", "avg_tool_fail_rate"]],
            on="category",
            how="left",
        )
    )
    category_summary["avg_trace_step_correctness_question_weighted_pct"] = (
        100 * category_summary["avg_trace_step_correctness_question_weighted"]
    )
    category_summary["pooled_trace_step_correctness_pct"] = (
        100 * category_summary["pooled_trace_step_correctness"]
    )
    category_summary["avg_tool_precision_pct"] = 100 * category_summary["avg_tool_precision"]
    category_summary["avg_tool_fail_rate_pct"] = 100 * category_summary["avg_tool_fail_rate"]
    category_summary = category_summary.sort_values(
        [
            "avg_tool_precision_pct",
            "avg_trace_step_correctness_question_weighted_pct",
            "avg_tool_fail_rate_pct",
        ],
        ascending=[True, True, False],
    )
    category_summary.to_csv(ASSETS_DIR / "category_summary.csv", index=False)

    fail_rows = tool[tool["is_fail"]].copy()
    failure_mode_counts = pd.DataFrame(
        {
            "failure_mode": ["missing_args", "extra_args", "hallucinated_tool"],
            "count": [
                int(fail_rows["has_missing_args"].sum()),
                int(fail_rows["has_extra_args"].sum()),
                int(fail_rows["has_hallucinated_tool"].sum()),
            ],
        }
    )
    failure_mode_counts.to_csv(ASSETS_DIR / "failure_mode_counts.csv", index=False)

    failure_mode_by_tool = (
        fail_rows.groupby("tool_name", as_index=False)
        .agg(
            fail_count=("eval_id", "count"),
            missing_arg_failures=("has_missing_args", "sum"),
            extra_arg_failures=("has_extra_args", "sum"),
            hallucinated_tool_failures=("has_hallucinated_tool", "sum"),
        )
        .sort_values(
            ["fail_count", "missing_arg_failures", "extra_arg_failures"],
            ascending=[False, False, False],
        )
    )
    failure_mode_by_tool.to_csv(ASSETS_DIR / "failure_mode_by_tool.csv", index=False)

    total_tool_calls = len(tool)
    total_trace_steps = len(trace)
    overall_tool_precision_pct = 100 * tool["args_match_bool"].mean()
    overall_trace_step_correctness_pct = 100 * trace["action_correct_bool"].mean()
    overall_trace_quality = trace["quality_score_num"].mean()
    hallucination_rate_pct = 100 * tool["has_hallucinated_tool"].mean()
    critical_failure_rate_pct = 100 * fail_rows["severity"].astype(str).str.upper().eq("CRITICAL").sum() / max(len(tool), 1)
    weakest_category_tool_precision_pct = category_summary["avg_tool_precision_pct"].min()
    weakest_category_trace_question_weighted_pct = category_summary[
        "avg_trace_step_correctness_question_weighted_pct"
    ].dropna().min()

    def status_ge(value: float, green: float, red: float) -> str:
        if value >= green:
            return "GREEN"
        if value < red:
            return "RED"
        return "YELLOW"

    def status_le(value: float, green: float, red: float) -> str:
        if value <= green:
            return "GREEN"
        if value > red:
            return "RED"
        return "YELLOW"

    scorecard = pd.DataFrame(
        [
            {
                "metric": "Tool Precision",
                "value": round(overall_tool_precision_pct, 1),
                "unit": "percent",
                "status": status_ge(overall_tool_precision_pct, 85.0, 70.0),
                "green_threshold": ">= 85%",
                "red_threshold": "< 70%",
                "threshold_source": "Metrics_Reference M-01",
            },
            {
                "metric": "Trace Step Correctness",
                "value": round(overall_trace_step_correctness_pct, 1),
                "unit": "percent",
                "status": status_ge(overall_trace_step_correctness_pct, 80.0, 70.0),
                "green_threshold": ">= 80%",
                "red_threshold": "< 70%",
                "threshold_source": "Metrics_Reference M-03",
            },
            {
                "metric": "Trace Quality",
                "value": round(overall_trace_quality, 2),
                "unit": "score_1_to_4",
                "status": status_ge(overall_trace_quality, 3.0, 2.0),
                "green_threshold": ">= 3.0",
                "red_threshold": "< 2.0",
                "threshold_source": "Metrics_Reference M-04",
            },
            {
                "metric": "Hallucination Rate",
                "value": round(hallucination_rate_pct, 1),
                "unit": "percent",
                "status": status_le(hallucination_rate_pct, 5.0, 10.0),
                "green_threshold": "<= 5%",
                "red_threshold": "> 10%",
                "threshold_source": "Metrics_Reference M-05",
            },
            {
                "metric": "Critical Failure Rate",
                "value": round(critical_failure_rate_pct, 1),
                "unit": "percent",
                "status": status_le(critical_failure_rate_pct, 2.0, 5.0),
                "green_threshold": "<= 2%",
                "red_threshold": "> 5%",
                "threshold_source": "Metrics_Reference M-14",
                "status_note": "Boundary case: 5.0% equals the cutoff, so it remains YELLOW under the workbook rule (> 5% = fail).",
            },
            {
                "metric": "Weakest Category Tool Precision",
                "value": round(weakest_category_tool_precision_pct, 1),
                "unit": "percent",
                "status": status_ge(weakest_category_tool_precision_pct, 70.0, 50.0),
                "green_threshold": ">= 70%",
                "red_threshold": "< 50%",
                "threshold_source": "Custom diagnostic threshold",
                "status_note": "",
            },
            {
                "metric": "Weakest Category Trace Correctness (Question-Weighted)",
                "value": round(weakest_category_trace_question_weighted_pct, 1),
                "unit": "percent",
                "status": status_ge(
                    weakest_category_trace_question_weighted_pct, 70.0, 50.0
                ),
                "green_threshold": ">= 70%",
                "red_threshold": "< 50%",
                "threshold_source": "Custom diagnostic threshold",
                "status_note": "",
            },
        ]
    )
    scorecard["status_note"] = scorecard["status_note"].fillna("")
    scorecard.to_csv(ASSETS_DIR / "evaluation_scorecard.csv", index=False)

    corrections_summary = pd.DataFrame(
        [
            {
                "area": "Table 2",
                "issue": "Trace quality scores were previously summarized with the wrong averaging scope.",
                "correction": "Use the average quality score across all trace steps for each question.",
                "current_value": "QID-001=3.75, QID-003=2.33, QID-006=2.25, QID-009=1.67, QID-013=3.75",
            },
            {
                "area": "Table 3",
                "issue": "Category tool precision was previously averaged at the question level.",
                "correction": "Compute tool precision at the tool-call level using pass_count / tool_calls.",
                "current_value": "Experiment Design=66.7%, Seller Pricing=66.7%, Stat Significance=66.7%",
            },
            {
                "area": "Table 4",
                "issue": "Failure-mode counts previously overstated extra-argument errors.",
                "correction": "Normalize the em-dash placeholder correctly before counting missing or extra args.",
                "current_value": "missing_args=8, extra_args=2, hallucinated_tool=0",
            },
        ]
    )
    corrections_summary.to_csv(ASSETS_DIR / "corrections_summary.csv", index=False)

    plt.style.use("ggplot")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        difficulty_accuracy["difficulty"],
        difficulty_accuracy["trace_step_correctness_pct"],
        color=["#4C78A8", "#F58518"],
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Trace Step Correctness (%)")
    ax.set_title("Difficulty vs Trace Step Correctness")
    for i, value in enumerate(difficulty_accuracy["trace_step_correctness_pct"]):
        ax.text(i, value + 2, f"{value:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "difficulty_vs_trace_correctness.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(
        reasoning_tool["avg_reasoning_score"],
        reasoning_tool["tool_precision_pct"],
        s=80,
        color="#54A24B",
    )
    for _, row in reasoning_tool.iterrows():
        ax.annotate(
            row["question_id"],
            (row["avg_reasoning_score"], row["tool_precision_pct"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    ax.set_xlim(1, 4.2)
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Average Trace Quality Score")
    ax.set_ylabel("Tool Precision (%)")
    ax.set_title("Trace Quality vs Tool Precision")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "reasoning_vs_tool_precision.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    cat_plot = category_summary.sort_values("avg_tool_precision_pct")
    ax.barh(cat_plot["category"], cat_plot["avg_tool_precision_pct"], color="#E45756")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Tool Precision (%) at Tool-Call Level")
    ax.set_title("Category-Level Tool Precision")
    for i, value in enumerate(cat_plot["avg_tool_precision_pct"]):
        ax.text(value + 2, i, f"{value:.0f}%", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "category_tool_precision.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        failure_mode_counts["failure_mode"],
        failure_mode_counts["count"],
        color=["#4C78A8", "#F58518", "#72B7B2"],
    )
    ax.set_ylabel("FAIL Rows")
    ax.set_title("Failure Modes in ToolCallEval FAIL Rows")
    for i, value in enumerate(failure_mode_counts["count"]):
        ax.text(i, value + 0.2, str(value), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "failure_mode_counts.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    build_assets()
    print(ASSETS_DIR)
