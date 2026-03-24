from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Dict, List
from xml.etree import ElementTree as ET

import pandas as pd


NS = {
    "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def _col_to_index(col_ref: str) -> int:
    value = 0
    for char in col_ref:
        if char.isalpha():
            value = (value * 26) + (ord(char.upper()) - 64)
    return value - 1


def _parse_shared_strings(zf: zipfile.ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []

    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    shared: List[str] = []
    for item in root.findall("a:si", NS):
        text_parts = [node.text or "" for node in item.findall(".//a:t", NS)]
        shared.append("".join(text_parts))
    return shared


def _cell_value(cell: ET.Element, shared_strings: List[str]) -> str:
    cell_type = cell.attrib.get("t")

    if cell_type == "s":
        value_node = cell.find("a:v", NS)
        return shared_strings[int(value_node.text)] if value_node is not None else ""

    if cell_type == "inlineStr":
        text_parts = [node.text or "" for node in cell.findall(".//a:t", NS)]
        return "".join(text_parts)

    value_node = cell.find("a:v", NS)
    return value_node.text if value_node is not None else ""


def _sheet_target_map(zf: zipfile.ZipFile) -> Dict[str, str]:
    workbook = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}

    targets: Dict[str, str] = {}
    for sheet in workbook.find("a:sheets", NS):
        name = sheet.attrib["name"]
        rel_id = sheet.attrib[
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        ]
        targets[name] = "xl/" + rel_map[rel_id]
    return targets


def _sheet_rows(zf: zipfile.ZipFile, target: str, shared_strings: List[str]) -> List[List[str]]:
    worksheet = ET.fromstring(zf.read(target))
    rows: List[List[str]] = []

    for row in worksheet.findall(".//a:sheetData/a:row", NS):
        cell_map: Dict[int, str] = {}
        for cell in row.findall("a:c", NS):
            cell_ref = cell.attrib.get("r", "")
            col_ref = "".join(char for char in cell_ref if char.isalpha())
            if not col_ref:
                continue
            cell_map[_col_to_index(col_ref)] = _cell_value(cell, shared_strings)

        if not cell_map:
            rows.append([])
            continue

        max_index = max(cell_map)
        rows.append([cell_map.get(idx, "") for idx in range(max_index + 1)])

    return rows


def load_workbook_sheets(path: str | Path) -> Dict[str, pd.DataFrame]:
    workbook_path = Path(path)
    if not workbook_path.exists():
        raise FileNotFoundError(f"Workbook not found: {workbook_path.resolve()}")

    with zipfile.ZipFile(workbook_path) as zf:
        shared_strings = _parse_shared_strings(zf)
        targets = _sheet_target_map(zf)

        sheets: Dict[str, pd.DataFrame] = {}
        for sheet_name, target in targets.items():
            rows = _sheet_rows(zf, target, shared_strings)
            if not rows:
                sheets[sheet_name] = pd.DataFrame()
                continue

            header = rows[0]
            body = rows[1:]
            normalized_body = [
                row + [""] * (len(header) - len(row)) if len(row) < len(header) else row[: len(header)]
                for row in body
            ]
            sheets[sheet_name] = pd.DataFrame(normalized_body, columns=header)

    return sheets


def dataset_summary(sheets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in sheets.items():
        rows.append(
            {
                "sheet_name": name,
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": ", ".join(map(str, df.columns)),
            }
        )
    return pd.DataFrame(rows)


def export_sheets(sheets: Dict[str, pd.DataFrame], output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for name, df in sheets.items():
        safe_name = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in name)
        df.to_csv(output_path / f"{safe_name}.csv", index=False, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load the marketplace agent evaluation workbook without openpyxl."
    )
    parser.add_argument(
        "--workbook",
        default="marketplace_agent_eval_dataset.xlsx",
        help="Path to the XLSX workbook.",
    )
    parser.add_argument(
        "--export-dir",
        help="Optional output directory to export each sheet as CSV.",
    )
    parser.add_argument(
        "--summary-json",
        action="store_true",
        help="Print dataset summary as JSON instead of a table.",
    )
    args = parser.parse_args()

    sheets = load_workbook_sheets(args.workbook)
    summary = dataset_summary(sheets)

    if args.export_dir:
        export_sheets(sheets, args.export_dir)

    if args.summary_json:
        print(json.dumps(summary.to_dict(orient="records"), indent=2))
    else:
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
