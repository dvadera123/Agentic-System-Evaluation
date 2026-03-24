from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "report_assets"
OUTPUT_PATH = BASE_DIR / "offline_eval_analysis_writeup.docx"
FALLBACK_OUTPUT_PATH = BASE_DIR / "offline_eval_analysis_writeup_corrected.docx"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def style_document(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10.5)

    for style_name in ["Title", "Heading 1", "Heading 2", "Heading 3"]:
        style = doc.styles[style_name]
        style.font.name = "Aptos"


def add_title(doc: Document) -> None:
    title = doc.add_paragraph()
    title.style = "Title"
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Offline Agent Evaluation Write-Up")
    run.bold = True

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run("Dataset: ").bold = True
    meta.add_run("marketplace_agent_eval_dataset.xlsx\n")
    meta.add_run("Generated from workbook + notebook analysis in Agentic System Evaluation\n")
    meta.add_run("Version: Corrected")


def add_paragraphs(doc: Document, paragraphs: list[str]) -> None:
    for text in paragraphs:
        doc.add_paragraph(text)


def add_bullets(doc: Document, bullets: list[str]) -> None:
    for item in bullets:
        doc.add_paragraph(item, style="List Bullet")


def add_table_from_df(doc: Document, df: pd.DataFrame, title: str, percent_cols: set[str] | None = None) -> None:
    doc.add_paragraph(title).runs[0].bold = True
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    percent_cols = percent_cols or set()

    for idx, col in enumerate(df.columns):
        cell = table.rows[0].cells[idx]
        cell.text = str(col)
        set_cell_shading(cell, "D9EAF7")

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for idx, col in enumerate(df.columns):
            value = row[col]
            if pd.isna(value):
                text = "n/a"
            elif col in percent_cols:
                text = f"{float(value):.1f}%"
            elif isinstance(value, float):
                text = f"{value:.2f}"
            else:
                text = str(value)
            cells[idx].text = text

    doc.add_paragraph()


def add_image(doc: Document, image_name: str, caption: str, width: float = 6.5) -> None:
    image_path = ASSETS_DIR / image_name
    if not image_path.exists():
        return
    doc.add_picture(str(image_path), width=Inches(width))
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if p.runs:
        p.runs[0].italic = True


def add_scorecard_table(doc: Document, df: pd.DataFrame, title: str) -> None:
    doc.add_paragraph(title).runs[0].bold = True
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    for idx, col in enumerate(df.columns):
        cell = table.rows[0].cells[idx]
        cell.text = str(col)
        set_cell_shading(cell, "D9EAF7")

    status_fill = {"GREEN": "C6EFCE", "YELLOW": "FFEB9C", "RED": "FFC7CE"}

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for idx, col in enumerate(df.columns):
            value = row[col]
            text = "n/a" if pd.isna(value) else str(value)
            cells[idx].text = text
            if col == "status":
                fill = status_fill.get(text.upper())
                if fill:
                    set_cell_shading(cells[idx], fill)

    doc.add_paragraph()


def build_report() -> Path:
    difficulty = pd.read_csv(ASSETS_DIR / "difficulty_accuracy.csv")
    reasoning = pd.read_csv(ASSETS_DIR / "reasoning_vs_tool_precision.csv")
    category = pd.read_csv(ASSETS_DIR / "category_summary.csv")
    failure_counts = pd.read_csv(ASSETS_DIR / "failure_mode_counts.csv")
    failure_by_tool = pd.read_csv(ASSETS_DIR / "failure_mode_by_tool.csv")
    corrections_summary = pd.read_csv(ASSETS_DIR / "corrections_summary.csv")
    scorecard = pd.read_csv(ASSETS_DIR / "evaluation_scorecard.csv")

    doc = Document()
    style_document(doc)
    add_title(doc)

    doc.add_heading("Scope", level=1)
    add_paragraphs(
        doc,
        [
            "This report summarizes four offline analyses on the current agent evaluation workbook: difficulty vs. trace-step correctness, trace quality vs. tool precision, category-level performance, and failure-mode analysis.",
            "The objective is to identify where the agent degrades and translate those patterns into concrete training and reliability signals.",
            "This document reflects the corrected version of the analysis after validating the workbook against the earlier draft.",
        ],
    )

    doc.add_heading("Key Findings", level=1)
    corr = reasoning["avg_reasoning_score"].corr(reasoning["tool_precision"])
    add_bullets(
        doc,
        [
            f"Trace quality and tool precision are strongly coupled in this sample (correlation = {corr:.2f}).",
            "Metric Selection is the weakest category by current tool precision.",
            "The dominant failure mode is missing required arguments, not hallucinated tool use.",
            "recommend_next_steps is the most frequent failing tool, while configure_guardrails is a high-priority reliability target because of its policy and safety impact.",
            "The corrected failure-mode split shows under-specification dominates: missing arguments are much more common than extra arguments.",
        ],
    )

    doc.add_heading("1. Difficulty vs. Accuracy", level=1)
    add_paragraphs(
        doc,
        [
            "In the current trace sample, medium questions underperform hard questions on trace-step correctness. Because the trace set is still small and uneven, this is more directional than definitive.",
        ],
    )
    add_table_from_df(
        doc,
        difficulty[["difficulty", "trace_steps", "correct_steps", "trace_step_correctness_pct"]],
        "Table 1. Difficulty vs. Trace Step Correctness",
        percent_cols={"trace_step_correctness_pct"},
    )
    add_image(doc, "difficulty_vs_trace_correctness.png", "Figure 1. Trace-step correctness by difficulty")

    doc.add_heading("2. Trace Quality vs. Tool Precision", level=1)
    add_paragraphs(
        doc,
        [
            "Lower-quality traces have materially worse tool precision than stronger traces. That suggests weak tool use is not independent; it likely follows from weaker task decomposition and decision-making.",
            "This table uses the average quality score across all trace steps for each question.",
        ],
    )
    add_table_from_df(
        doc,
        reasoning[
            [
                "question_id",
                "avg_reasoning_score",
                "tool_calls",
                "tool_precision_pct",
                "fail_count",
                "reasoning_band",
            ]
        ],
        "Table 2. Question-Level Trace Quality and Tool Precision",
        percent_cols={"tool_precision_pct"},
    )
    add_image(doc, "reasoning_vs_tool_precision.png", "Figure 2. Trace quality vs. tool precision")
    add_paragraphs(
        doc,
        [
            "Banding note: trace-quality bands are now labeled as low_1_2 (<= 2.0), high_3_4 (>= 3.0), and mixed_2_to_3 for values that fall between those ranges.",
        ],
    )

    doc.add_heading("3. Category-Level Performance", level=1)
    add_paragraphs(
        doc,
        [
            "Tool precision is the strongest category-level signal right now because trace coverage is incomplete for several categories.",
            "Metric Selection is the clearest knowledge gap in the current offline set. Guardrail Policy is also important because failures there can affect experiment safety.",
            "This section now shows both question-weighted and pooled step-weighted trace correctness.",
            "The tool precision values in this section are computed at the tool-call level.",
        ],
    )
    add_table_from_df(
        doc,
        category[
            [
                "category",
                "question_count",
                "avg_trace_step_correctness_question_weighted_pct",
                "pooled_trace_step_correctness_pct",
                "avg_tool_precision_pct",
                "avg_tool_fail_rate_pct",
            ]
        ],
        "Table 3. Category-Level Performance",
        percent_cols={
            "avg_trace_step_correctness_question_weighted_pct",
            "pooled_trace_step_correctness_pct",
            "avg_tool_precision_pct",
            "avg_tool_fail_rate_pct",
        },
    )
    add_image(doc, "category_tool_precision.png", "Figure 3. Average tool precision by category")
    add_paragraphs(
        doc,
        [
            "Interpretation note: question-weighted trace correctness gives each evaluation question equal weight, while pooled trace correctness gives each traced step equal weight.",
            "For example, Experiment Design is 50.0% question-weighted but 57.1% pooled because its fully correct trace has more logged steps than its fully incorrect trace.",
        ],
    )

    doc.add_heading("4. Failure Mode Analysis", level=1)
    add_paragraphs(
        doc,
        [
            "The current FAIL set is dominated by missing required arguments. There are no hallucinated tools in this sample.",
            "Extra-argument mistakes exist, but they are much less common than missing-argument mistakes in this workbook.",
            "Only one FAIL row shows both a missing expected argument and an extra incorrect argument at the same time.",
        ],
    )
    add_table_from_df(
        doc,
        failure_counts,
        "Table 4. Overall Failure Mode Counts",
    )
    add_table_from_df(
        doc,
        failure_by_tool,
        "Table 5. Failure Modes by Tool",
    )
    add_image(doc, "failure_mode_counts.png", "Figure 4. Failure mode counts in ToolCallEval FAIL rows", width=5.8)

    doc.add_heading("Corrections Summary", level=1)
    add_paragraphs(
        doc,
        [
            "The following items summarize the main corrections applied relative to the earlier draft.",
        ],
    )
    add_table_from_df(
        doc,
        corrections_summary[["area", "issue", "correction", "current_value"]],
        "Table 6. Summary of Corrections Applied",
    )

    doc.add_heading("Conclusions", level=1)
    add_bullets(
        doc,
        [
            "Improve joint reasoning and tool-use examples, not just tool schema memorization.",
            "Prioritize Metric Selection and Guardrail Policy in the next round of offline data expansion.",
            "Add pre-dispatch argument validation for high-risk tools such as configure_guardrails, with specific checks for under-specified calls.",
            "Emphasize complete argument coverage in fine-tuning and evaluation prompts, because under-specification is the dominant observed tool failure mode.",
            "Expand trace coverage so difficulty and category comparisons are less sample-sensitive.",
        ],
    )

    doc.add_heading("Evaluation Scorecard", level=1)
    add_paragraphs(
        doc,
        [
            "Status legend: GREEN = performing at or above the target threshold, YELLOW = below target but above fail threshold, RED = failing against the threshold.",
            "Core offline metrics use thresholds from the workbook reference sheet. Category-level weakest-case rows use explicit custom diagnostic thresholds.",
        ],
    )
    add_scorecard_table(
        doc,
        scorecard[
            [
                "metric",
                "value",
                "unit",
                "status",
                "green_threshold",
                "red_threshold",
                "threshold_source",
                "status_note",
            ]
        ],
        "Table 7. Evaluation Scorecard",
    )

    doc.add_section(WD_SECTION.NEW_PAGE)
    doc.add_heading("Appendix", level=1)
    add_paragraphs(
        doc,
        [
            "Source files used for this report:",
            str(BASE_DIR / "offline_eval_analysis_writeup.md"),
            str(BASE_DIR / "agentic_system_eval_starter.ipynb"),
            str(BASE_DIR / "marketplace_agent_eval_dataset.xlsx"),
        ],
    )

    try:
        doc.save(OUTPUT_PATH)
        return OUTPUT_PATH
    except PermissionError:
        doc.save(FALLBACK_OUTPUT_PATH)
        return FALLBACK_OUTPUT_PATH


if __name__ == "__main__":
    path = build_report()
    print(path)
