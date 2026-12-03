"""
Styled Multi-Sheet Excel Report Generator for the 9-Model ML Analysis Generator.

Produces a clean, publication-ready .xlsx workbook where all accuracy, AUC,
SD, overfitting gap, runtime, and importance values are formatted to 2 decimal
places (e.g., 20.45). Supports English ("en") and Traditional Chinese (Taiwan, "zh_TW").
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

from i18n import (
    DEFAULT_LANGUAGE,
    METHOD_CITATION,
    display_width,
    localize_dataframe,
    localize_smote_note,
    localize_tuning_mode_value,
    normalize_lang,
    t,
    translate_column_name,
)
from ml_engine import AnalysisOutput

# Styling palette
NAVY_FILL = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
SUBHEADER_FILL = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")
ZEBRA_FILL = PatternFill(start_color="F7F9FC", end_color="F7F9FC", fill_type="solid")
BEST_ROW_FILL = PatternFill(start_color="E6F4EA", end_color="E6F4EA", fill_type="solid")
ERROR_ROW_FILL = PatternFill(start_color="FCE8E6", end_color="FCE8E6", fill_type="solid")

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


def _make_fonts(lang: str) -> Dict[str, Font]:
    font_name = "Microsoft JhengHei" if normalize_lang(lang) == "zh_TW" else "Calibri"
    return {
        "header": Font(name=font_name, size=11, bold=True, color="FFFFFF"),
        "title": Font(name=font_name, size=14, bold=True, color="1B365D"),
        "subtitle": Font(name=font_name, size=10, italic=True, color="4A5568"),
        "section": Font(name=font_name, size=11, bold=True, color="1B365D"),
        "body": Font(name=font_name, size=10, color="1A202C"),
        "bold_body": Font(name=font_name, size=10, bold=True, color="1A202C"),
    }


def _is_2dp_col(col_name: str) -> bool:
    return (
        col_name in NUMERIC_2DP_COLUMNS
        or col_name.endswith("(%)")
        or col_name in {"Runtime (s)", "執行時間 (秒)"}
    )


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
            text = str(val)
            longest = max((display_width(line) for line in text.splitlines()), default=0)
            best_len = max(best_len, min(longest + 4, max_width))
        ws.column_dimensions[col_letter].width = best_len


def _write_dataframe_table(
    ws,
    df: pd.DataFrame,
    start_row: int,
    fonts: Dict[str, Font],
    highlight_first_ok_row: bool = False,
    wrap_columns: Optional[set] = None,
    status_col_name: str = "Status",
    error_status_values: Optional[set] = None,
) -> int:
    """Write a DataFrame to an openpyxl worksheet with styling; returns next empty row."""
    wrap_columns = wrap_columns or set()
    error_status_values = error_status_values or {"ERROR", "錯誤"}
    cols = list(df.columns)

    # Header row
    for c_idx, col_name in enumerate(cols, start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=col_name)
        cell.font = fonts["header"]
        cell.fill = NAVY_FILL
        cell.border = HEADER_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[start_row].height = 30

    # Data rows
    best_highlighted = False
    for r_offset, (_, row) in enumerate(df.iterrows(), start=1):
        excel_row = start_row + r_offset
        status_val = str(row.get(status_col_name, "OK")) if status_col_name in df.columns else "OK"
        is_error = status_val in error_status_values
        is_best = highlight_first_ok_row and (not best_highlighted) and (not is_error)
        if is_best:
            best_highlighted = True

        for c_idx, col_name in enumerate(cols, start=1):
            raw_val = row[col_name]
            val: Any = None if pd.isna(raw_val) else raw_val
            cell = ws.cell(row=excel_row, column=c_idx, value=val)
            cell.border = CELL_BORDER
            cell.font = fonts["bold_body"] if is_best else fonts["body"]

            if is_error:
                cell.fill = ERROR_ROW_FILL
            elif is_best:
                cell.fill = BEST_ROW_FILL
            elif r_offset % 2 == 0:
                cell.fill = ZEBRA_FILL

            if _is_2dp_col(str(col_name)) and isinstance(val, (int, float)):
                cell.number_format = "0.00"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_name in wrap_columns:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            elif col_name == status_col_name:
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")

        ws.row_dimensions[excel_row].height = 24 if not wrap_columns else 32

    return start_row + len(df) + 2


def build_excel_workbook(
    output: AnalysisOutput,
    source_filename: Optional[str] = None,
    lang: str = DEFAULT_LANGUAGE,
) -> Workbook:
    """Create a formatted multi-sheet openpyxl Workbook from AnalysisOutput."""
    code = normalize_lang(lang)
    fonts = _make_fonts(code)
    source_label = source_filename or t("xl_default_source", code)

    wb = Workbook()
    wb.properties.creator = "Shih-Yi Winnie Hsiung"
    wb.properties.title = t("xl_wb_title", code)
    meta = output.metadata
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    smote_text = localize_smote_note(meta.get("smote_note"), code)
    tuning_mode_text = localize_tuning_mode_value(meta.get("tuning_mode"), code)

    # Localized tables
    summary_disp = localize_dataframe(output.summary_df, code)
    hp_disp = localize_dataframe(output.hyperparams_df, code)
    fi_disp = localize_dataframe(output.feature_importance_df, code)

    status_col = translate_column_name("Status", code)
    model_col = translate_column_name("Model", code)
    hp_col = translate_column_name("Best Hyperparameters", code)
    notes_col = translate_column_name("Source / Notes", code)
    method_col = translate_column_name("Method / Tuning Details", code)

    # =========================================================================
    # Sheet 1: ML_Results_Summary
    # =========================================================================
    ws_sum = wb.active
    ws_sum.title = t("xl_sheet_summary", code)

    ws_sum["A1"] = t("xl_sum_title", code)
    ws_sum["A1"].font = fonts["title"]
    ws_sum.row_dimensions[1].height = 24

    ws_sum["A2"] = t(
        "xl_sum_subtitle",
        code,
        source=source_label,
        target=meta.get("target_column"),
        samples=meta.get("rows_after_class_filtering"),
        classes=meta.get("n_classes"),
        features=meta.get("n_features"),
        splits=meta.get("effective_cv_splits"),
        repeats=meta.get("cv_n_repeats"),
        smote=smote_text,
        ts=timestamp,
    )
    ws_sum["A2"].font = fonts["subtitle"]
    ws_sum.row_dimensions[2].height = 18

    ws_sum["A3"] = t("xl_sum_note", code)
    ws_sum["A3"].font = fonts["subtitle"]
    ws_sum.row_dimensions[3].height = 18

    _write_dataframe_table(
        ws_sum,
        summary_disp,
        start_row=5,
        fonts=fonts,
        highlight_first_ok_row=True,
        wrap_columns={hp_col, notes_col, method_col},
        status_col_name=status_col,
    )
    ws_sum.freeze_panes = "B6"
    _auto_fit_columns(
        ws_sum,
        min_width=14,
        max_width=32,
        wide_columns={
            model_col: 34,
            hp_col: 52,
            notes_col: 42,
            method_col: 42,
        },
        header_row=5,
    )

    # =========================================================================
    # Sheet 2: Best_Hyperparameters
    # =========================================================================
    ws_hp = wb.create_sheet(title=t("xl_sheet_hp", code))
    ws_hp["A1"] = t("xl_hp_title", code)
    ws_hp["A1"].font = fonts["title"]
    ws_hp.row_dimensions[1].height = 24
    ws_hp["A2"] = t("xl_hp_subtitle", code, mode=tuning_mode_text, cv=meta.get("effective_tuning_cv"))
    ws_hp["A2"].font = fonts["subtitle"]

    hp_param_col = translate_column_name("Hyperparameter", code)
    hp_best_col = translate_column_name("Best Value", code)
    hp_space_col = translate_column_name("Search Space", code)

    _write_dataframe_table(
        ws_hp,
        hp_disp,
        start_row=4,
        fonts=fonts,
        highlight_first_ok_row=False,
        wrap_columns={hp_space_col, hp_best_col},
        status_col_name=status_col,
    )
    ws_hp.freeze_panes = "A5"
    _auto_fit_columns(
        ws_hp,
        min_width=16,
        max_width=46,
        wide_columns={
            model_col: 34,
            hp_param_col: 28,
            hp_best_col: 20,
            hp_space_col: 44,
        },
        header_row=4,
    )

    # =========================================================================
    # Sheet 3: Feature_Importance
    # =========================================================================
    ws_fi = wb.create_sheet(title=t("xl_sheet_fi", code))
    ws_fi["A1"] = t("xl_fi_title", code)
    ws_fi["A1"].font = fonts["title"]
    ws_fi.row_dimensions[1].height = 24
    ws_fi["A2"] = t("xl_fi_subtitle", code)
    ws_fi["A2"].font = fonts["subtitle"]

    feat_col = translate_column_name("Feature", code)
    _write_dataframe_table(
        ws_fi,
        fi_disp,
        start_row=4,
        fonts=fonts,
        highlight_first_ok_row=False,
        status_col_name=status_col,
    )
    ws_fi.freeze_panes = "B5"
    _auto_fit_columns(ws_fi, min_width=14, max_width=30, wide_columns={feat_col: 28}, header_row=4)

    # =========================================================================
    # Sheet 4: Dataset_and_Config
    # =========================================================================
    ws_cfg = wb.create_sheet(title=t("xl_sheet_cfg", code))
    ws_cfg["A1"] = t("xl_cfg_title", code)
    ws_cfg["A1"].font = fonts["title"]
    ws_cfg.row_dimensions[1].height = 24

    config_rows = [
        (t("xl_cfg_creator", code), "Shih-Yi Winnie Hsiung"),
        (t("xl_cfg_copyright", code), "Copyright © 2026 Shih-Yi Winnie Hsiung (MIT License)"),
        (t("xl_cfg_citation", code), METHOD_CITATION),
        (t("xl_cfg_source", code), source_label),
        (t("xl_cfg_timestamp", code), timestamp),
        (t("xl_cfg_target", code), meta.get("target_column")),
        (t("xl_cfg_orig_rows", code), meta.get("original_rows")),
        (t("xl_cfg_after_missing", code), meta.get("rows_after_missing_handling")),
        (t("xl_cfg_after_class", code), meta.get("rows_after_class_filtering")),
        (t("xl_cfg_subsampled", code), t("xl_yes", code) if meta.get("was_subsampled") else t("xl_no", code)),
        (t("xl_cfg_min_samples", code), meta.get("min_samples_per_class")),
        (t("xl_cfg_n_classes", code), meta.get("n_classes")),
        (t("xl_cfg_removed_classes", code), meta.get("removed_classes_count")),
        (t("xl_cfg_n_features", code), meta.get("n_features")),
        (t("xl_cfg_feature_cols", code), ", ".join(meta.get("feature_columns", []))),
        (
            t("xl_cfg_split_ratio", code),
            f"{int(round((1 - meta.get('test_size', 0.2)) * 100))}% / {int(round(meta.get('test_size', 0.2) * 100))}%",
        ),
        (t("xl_cfg_train_before", code), meta.get("train_samples_before_smote")),
        (t("xl_cfg_train_after", code), meta.get("train_samples_after_smote")),
        (t("xl_cfg_holdout", code), meta.get("test_samples")),
        (t("xl_cfg_smote_status", code), smote_text),
        (t("xl_cfg_tuning_mode", code), tuning_mode_text),
        (t("xl_cfg_tuning_cv", code), meta.get("effective_tuning_cv")),
        (
            t("xl_cfg_eval_cv", code),
            f"RepeatedStratifiedKFold(n_splits={meta.get('effective_cv_splits')}, n_repeats={meta.get('cv_n_repeats')})",
        ),
        (t("xl_cfg_random_state", code), meta.get("random_state")),
    ]
    setting_col = translate_column_name("Setting", code)
    value_col = translate_column_name("Value", code)
    cfg_df = pd.DataFrame(config_rows, columns=[setting_col, value_col])
    next_row = _write_dataframe_table(
        ws_cfg, cfg_df, start_row=3, fonts=fonts, wrap_columns={value_col}, status_col_name=status_col
    )
    # Give the wrapped paper citation row extra vertical room
    ws_cfg.row_dimensions[6].height = 48

    # Class distribution table
    ws_cfg.cell(row=next_row, column=1, value=t("xl_cfg_class_dist", code)).font = fonts["section"]
    class_rows = []
    filtered_counts = meta.get("class_counts_filtered", {})
    before_smote = meta.get("train_counts_before_smote", {})
    after_smote = meta.get("train_counts_after_smote", {})
    col_cls = translate_column_name("Class", code)
    col_whole = translate_column_name("Whole Dataset Count", code)
    col_before = translate_column_name("Train Count (Before SMOTE)", code)
    col_after = translate_column_name("Train Count (After SMOTE)", code)
    for cls_name in meta.get("classes", []):
        class_rows.append(
            {
                col_cls: cls_name,
                col_whole: filtered_counts.get(cls_name, 0),
                col_before: before_smote.get(cls_name, 0),
                col_after: after_smote.get(cls_name, 0),
            }
        )
    class_df = pd.DataFrame(class_rows)
    _write_dataframe_table(ws_cfg, class_df, start_row=next_row + 1, fonts=fonts, status_col_name=status_col)

    _auto_fit_columns(
        ws_cfg,
        min_width=18,
        max_width=60,
        wide_columns={setting_col: 34, value_col: 65},
        header_row=3,
    )

    return wb


def export_excel_bytes(
    output: AnalysisOutput,
    source_filename: Optional[str] = None,
    lang: str = DEFAULT_LANGUAGE,
) -> bytes:
    """Return formatted Excel report as in-memory bytes for Streamlit download."""
    wb = build_excel_workbook(output, source_filename=source_filename, lang=lang)
    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


def save_excel_report(
    output: AnalysisOutput,
    filepath: Union[str, Path],
    source_filename: Optional[str] = None,
    lang: str = DEFAULT_LANGUAGE,
) -> Path:
    """Save formatted Excel report directly to disk."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = build_excel_workbook(output, source_filename=source_filename, lang=lang)
    wb.save(out_path)
    return out_path


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    """Export a DataFrame to .xlsx bytes (used for the downloadable sample template)."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    buf.seek(0)
    return buf.getvalue()
