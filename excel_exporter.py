"""
Styled Multi-Sheet Excel Report Generator (User-Only Web Edition).

Formats all accuracy, AUC, SD, overfitting gap, runtime, and importance metrics
strictly to 2 decimal places (e.g., 20.45).
"""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from ml_engine import AnalysisOutput

NAVY_FILL = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
ZEBRA_FILL = PatternFill(start_color="F7F9FC", end_color="F7F9FC", fill_type="solid")
BEST_ROW_FILL = PatternFill(start_color="E6F4EA", end_color="E6F4EA", fill_type="solid")
ERROR_ROW_FILL = PatternFill(start_color="FCE8E6", end_color="FCE8E6", fill_type="solid")

HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1B365D")
SUBTITLE_FONT = Font(name="Calibri", size=10, italic=True, color="4A5568")
SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1B365D")
BODY_FONT = Font(name="Calibri", size=10, color="1A202C")
BOLD_BODY_FONT = Font(name="Calibri", size=10, bold=True, color="1A202C")

THIN_SIDE = Side(style="thin", color="CBD5E0")
MED_NAVY = Side(style="medium", color="1B365D")
CELL_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)
HEADER_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=MED_NAVY, bottom=MED_NAVY)

NUMERIC_2DP_COLUMNS = {
    "Tuning Train CV Accuracy (%)",
    "Tuning Train CV SD (%)",
    "Tuning Test CV Accuracy (%)",
    "Tuning Test CV SD (%)",
    "Holdout Test Accuracy (%)",
    "Holdout Test AUC (%)",
    "Whole Dataset CV Accuracy (%)",
    "Whole Dataset CV Accuracy SD (%)",
    "Whole Dataset CV AUC (%)",
    "Whole Dataset CV AUC SD (%)",
    "Overfitting Gap (%)",
    "Runtime (s)",
    "Tuning Best CV Accuracy (%)",
    "Mean Importance (%)",
}


def _is_2dp_col(col_name: str) -> bool:
    return col_name in NUMERIC_2DP_COLUMNS or col_name.endswith("(%)")


def _auto_fit_columns(
    ws,
    min_width: int = 12,
    max_width: int = 48,
    wide_columns: Optional[Dict[str, int]] = None,
    header_row: int = 1,
) -> None:
    wide_columns = wide_columns or {}
    header_map: Dict[int, str] = {}
    for cell in ws[header_row]:
        if cell.value is not None:
            header_map[cell.column] = str(cell.value)

    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        col_title = header_map.get(col_idx, "")
        if col_title in wide_columns:
            ws.column_dimensions[col_letter].width = wide_columns[col_title]
            continue

        best_len = min_width
        for row_idx in range(header_row, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is None:
                continue
            longest = max((len(line) for line in str(val).splitlines()), default=0)
            best_len = max(best_len, min(longest + 4, max_width))
        ws.column_dimensions[col_letter].width = best_len


def _write_dataframe_table(
    ws,
    df: pd.DataFrame,
    start_row: int,
    highlight_first_ok_row: bool = False,
    wrap_columns: Optional[set] = None,
) -> int:
    wrap_columns = wrap_columns or set()
    cols = list(df.columns)

    for c_idx, col_name in enumerate(cols, start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=col_name)
        cell.font = HEADER_FONT
        cell.fill = NAVY_FILL
        cell.border = HEADER_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[start_row].height = 30

    best_highlighted = False
    for r_offset, (_, row) in enumerate(df.iterrows(), start=1):
        excel_row = start_row + r_offset
        status_val = str(row.get("Status", "OK")) if "Status" in df.columns else "OK"
        is_error = status_val == "ERROR"
        is_best = highlight_first_ok_row and (not best_highlighted) and (not is_error)
        if is_best:
            best_highlighted = True

        for c_idx, col_name in enumerate(cols, start=1):
            raw_val = row[col_name]
            val: Any = None if pd.isna(raw_val) else raw_val
            cell = ws.cell(row=excel_row, column=c_idx, value=val)
            cell.border = CELL_BORDER
            cell.font = BOLD_BODY_FONT if is_best else BODY_FONT

            if is_error:
                cell.fill = ERROR_ROW_FILL
            elif is_best:
                cell.fill = BEST_ROW_FILL
            elif r_offset % 2 == 0:
                cell.fill = ZEBRA_FILL

            if _is_2dp_col(col_name) and isinstance(val, (int, float)):
                cell.number_format = "0.00"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_name in wrap_columns:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            elif col_name == "Status":
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")

        ws.row_dimensions[excel_row].height = 24 if not wrap_columns else 32

    return start_row + len(df) + 2


def build_excel_workbook(
    output: AnalysisOutput,
    source_filename: str = "Uploaded Datasheet",
) -> Workbook:
    wb = Workbook()
    wb.properties.creator = "Shih-Yi Winnie Hsiung"
    wb.properties.title = "AutoAI 9-Model Machine Learning Analysis Results"
    meta = output.metadata
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Sheet 1: ML_Results_Summary
    ws_sum = wb.active
    ws_sum.title = "ML_Results_Summary"

    ws_sum["A1"] = "9-Model Machine Learning Analysis Results"
    ws_sum["A1"].font = TITLE_FONT
    ws_sum.row_dimensions[1].height = 24

    ws_sum["A2"] = (
        f"Source: {source_filename} | Target: {meta.get('target_column')} "
        f"| Samples: {meta.get('rows_after_class_filtering')} | Classes: {meta.get('n_classes')} "
        f"| Features: {meta.get('n_features')} | CV: {meta.get('effective_cv_splits')}-fold x {meta.get('cv_n_repeats')} repeats "
        f"| SMOTE: {meta.get('smote_note')} | Generated: {timestamp}"
    )
    ws_sum["A2"].font = SUBTITLE_FONT
    ws_sum.row_dimensions[2].height = 18

    ws_sum["A3"] = (
        "All Accuracy, AUC, SD, and Overfitting Gap values are percentages formatted to 2 decimal places (e.g., 20.45). "
        "Green row highlights the highest Whole Dataset CV Accuracy."
    )
    ws_sum["A3"].font = SUBTITLE_FONT
    ws_sum.row_dimensions[3].height = 18

    _write_dataframe_table(
        ws_sum,
        output.summary_df,
        start_row=5,
        highlight_first_ok_row=True,
        wrap_columns={"Best Hyperparameters", "Method / Tuning Details"},
    )
    ws_sum.freeze_panes = "B6"
    _auto_fit_columns(
        ws_sum,
        min_width=14,
        max_width=32,
        wide_columns={
            "Model": 32,
            "Best Hyperparameters": 52,
            "Method / Tuning Details": 42,
        },
        header_row=5,
    )

    # Sheet 2: Best_Hyperparameters
    ws_hp = wb.create_sheet(title="Best_Hyperparameters")
    ws_hp["A1"] = "Best Hyperparameters Identified During Training"
    ws_hp["A1"].font = TITLE_FONT
    ws_hp.row_dimensions[1].height = 24
    ws_hp["A2"] = f"Tuning Mode: {meta.get('tuning_mode')} | Tuning CV Folds: {meta.get('effective_tuning_cv')}"
    ws_hp["A2"].font = SUBTITLE_FONT

    _write_dataframe_table(
        ws_hp,
        output.hyperparams_df,
        start_row=4,
        wrap_columns={"Search Space", "Best Value"},
    )
    ws_hp.freeze_panes = "A5"
    _auto_fit_columns(
        ws_hp,
        min_width=16,
        max_width=46,
        wide_columns={"Model": 34, "Hyperparameter": 28, "Best Value": 20, "Search Space": 44},
        header_row=4,
    )

    # Sheet 3: Feature_Importance
    ws_fi = wb.create_sheet(title="Feature_Importance")
    ws_fi["A1"] = "Normalized Feature Importance Across Models (%)"
    ws_fi["A1"].font = TITLE_FONT
    ws_fi.row_dimensions[1].height = 24
    ws_fi["A2"] = "Each model's importances are normalized to sum to 100.00% (sorted by Mean Importance)."
    ws_fi["A2"].font = SUBTITLE_FONT

    _write_dataframe_table(ws_fi, output.feature_importance_df, start_row=4)
    ws_fi.freeze_panes = "B5"
    _auto_fit_columns(ws_fi, min_width=14, max_width=30, wide_columns={"Feature": 28}, header_row=4)

    # Sheet 4: Dataset_and_Config
    ws_cfg = wb.create_sheet(title="Dataset_and_Config")
    ws_cfg["A1"] = "Dataset Summary & Analysis Configuration"
    ws_cfg["A1"].font = TITLE_FONT
    ws_cfg.row_dimensions[1].height = 24

    config_rows = [
        ("Tool Creator", "Shih-Yi Winnie Hsiung"),
        ("Copyright & License", "Copyright © 2026 Shih-Yi Winnie Hsiung (MIT License)"),
        ("Source File", source_filename),
        ("Generated Timestamp", timestamp),
        ("Target Column", meta.get("target_column")),
        ("Original Rows", meta.get("original_rows")),
        ("Rows After Missing-Value Handling", meta.get("rows_after_missing_handling")),
        ("Rows After Rare-Class Filtering", meta.get("rows_after_class_filtering")),
        ("Stratified Subsampling Applied", "Yes" if meta.get("was_subsampled") else "No"),
        ("Min Samples Per Class Filter", meta.get("min_samples_per_class")),
        ("Number of Valid Classes", meta.get("n_classes")),
        ("Removed Rare Classes Count", meta.get("removed_classes_count")),
        ("Number of Features", meta.get("n_features")),
        ("Feature Columns", ", ".join(meta.get("feature_columns", []))),
        (
            "Train/Test Split Ratio",
            f"{int(round((1 - meta.get('test_size', 0.2)) * 100))}% / {int(round(meta.get('test_size', 0.2) * 100))}%",
        ),
        ("Train Samples (Before SMOTE)", meta.get("train_samples_before_smote")),
        ("Train Samples (After SMOTE)", meta.get("train_samples_after_smote")),
        ("Holdout Test Samples", meta.get("test_samples")),
        ("SMOTE Status", meta.get("smote_note")),
        ("Hyperparameter Tuning Mode", meta.get("tuning_mode")),
        ("Tuning CV Folds", meta.get("effective_tuning_cv")),
        (
            "Evaluation CV Strategy",
            f"RepeatedStratifiedKFold(n_splits={meta.get('effective_cv_splits')}, n_repeats={meta.get('cv_n_repeats')})",
        ),
        ("Random State", meta.get("random_state")),
    ]
    cfg_df = pd.DataFrame(config_rows, columns=["Setting", "Value"])
    next_row = _write_dataframe_table(ws_cfg, cfg_df, start_row=3, wrap_columns={"Value"})

    ws_cfg.cell(row=next_row, column=1, value="Class Distribution").font = SECTION_FONT
    class_rows = []
    filtered_counts = meta.get("class_counts_filtered", {})
    before_smote = meta.get("train_counts_before_smote", {})
    after_smote = meta.get("train_counts_after_smote", {})
    for cls_name in meta.get("classes", []):
        class_rows.append(
            {
                "Class": cls_name,
                "Whole Dataset Count": filtered_counts.get(cls_name, 0),
                "Train Count (Before SMOTE)": before_smote.get(cls_name, 0),
                "Train Count (After SMOTE)": after_smote.get(cls_name, 0),
            }
        )
    _write_dataframe_table(ws_cfg, pd.DataFrame(class_rows), start_row=next_row + 1)

    _auto_fit_columns(
        ws_cfg,
        min_width=18,
        max_width=60,
        wide_columns={"Setting": 34, "Value": 65},
        header_row=3,
    )

    return wb


def export_excel_bytes(
    output: AnalysisOutput, source_filename: str = "Uploaded Datasheet"
) -> bytes:
    wb = build_excel_workbook(output, source_filename=source_filename)
    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


def save_excel_report(
    output: AnalysisOutput,
    filepath: Union[str, Path],
    source_filename: str = "Uploaded Datasheet",
) -> Path:
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = build_excel_workbook(output, source_filename=source_filename)
    wb.save(out_path)
    return out_path


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    """Export a DataFrame to .xlsx bytes (used for the downloadable sample template)."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    buf.seek(0)
    return buf.getvalue()
