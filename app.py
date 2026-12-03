"""
AutoAI 9-Model Machine Learning Analysis Results Generator (User-Only Web App).

Deployable directly to Streamlit Community Cloud from GitHub so users can open
a web link in any browser, upload their Excel (.xlsx / .xls) or CSV datasheet,
automatically run 9 tuned ML models with cross-validation, inspect the best
hyperparameters, and download a formatted .xlsx report (values to 2 decimals).
Supports English and Traditional Chinese (Taiwan / 繁體中文（台灣）).
"""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from excel_exporter import dataframe_to_excel_bytes, export_excel_bytes
from i18n import (
    SUPPORTED_LANGUAGES,
    configure_matplotlib_fonts,
    localize_dataframe,
    localize_progress_message,
    model_chart_label,
    model_description,
    model_display_name,
    status_label,
    t,
    translate_column_name,
)
from ml_engine import (
    ALL_9_MODELS,
    AnalysisConfig,
    AnalysisOutput,
    create_sample_dataset,
    detect_default_columns,
    run_ml_analysis,
)

st.set_page_config(
    page_title="AutoAI ML Analysis Generator",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
    .hero-box {
        background: linear-gradient(135deg, #F0F5FF 0%, #F8FAFC 100%);
        border: 1px solid #D6E4FF;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .privacy-pill {
        display: inline-block;
        background: #E6F4EA;
        color: #1E4620;
        border: 1px solid #B7DFC0;
        border-radius: 999px;
        padding: 0.2rem 0.75rem;
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 0.35rem;
    }
    .stDownloadButton > button {
        width: 100%;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _read_excel_sheets(file_bytes: bytes) -> list[str]:
    return list(pd.ExcelFile(BytesIO(file_bytes)).sheet_names)


@st.cache_data(show_spinner=False)
def _load_file_bytes(
    file_bytes: bytes, filename: str, sheet_name: Optional[str] = None
) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(BytesIO(file_bytes))
    return pd.read_excel(BytesIO(file_bytes), sheet_name=sheet_name or 0)


@st.cache_data(show_spinner=False)
def _get_demo_df() -> pd.DataFrame:
    return create_sample_dataset(n_samples=240, random_state=42)


@st.cache_data(show_spinner=False)
def _get_demo_excel_bytes() -> bytes:
    return dataframe_to_excel_bytes(_get_demo_df(), sheet_name="Sample_Data")


def _format_2dp(df: pd.DataFrame, lang: str) -> pd.DataFrame:
    out = localize_dataframe(df, lang)
    runtime_cols = {"Runtime (s)", translate_column_name("Runtime (s)", lang)}
    for col in out.columns:
        if str(col).endswith("(%)") or str(col) in runtime_cols:
            out[col] = out[col].apply(
                lambda v: f"{float(v):.2f}" if pd.notna(v) else "—"
            )
    return out


def _fig_to_png_bytes(fig) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def _plot_model_comparison(summary_df: pd.DataFrame, lang: str):
    configure_matplotlib_fonts(lang)
    ok_df = summary_df[summary_df["Status"] == "OK"].copy()
    if ok_df.empty:
        return None

    models = [model_chart_label(m, lang) for m in ok_df["Model"].tolist()]
    tune_val = ok_df["Tuning Test CV Accuracy (%)"].fillna(0).to_numpy(dtype=float)
    whole_acc = ok_df["Whole Dataset CV Accuracy (%)"].fillna(0).to_numpy(dtype=float)
    whole_auc = ok_df["Whole Dataset CV AUC (%)"].fillna(0).to_numpy(dtype=float)

    x = np.arange(len(models))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(x - width, tune_val, width, label=t("chart_legend_tune_val", lang), color="#63B3ED")
    b2 = ax.bar(x, whole_acc, width, label=t("chart_legend_whole_acc", lang), color="#1B365D")
    b3 = ax.bar(x + width, whole_auc, width, label=t("chart_legend_whole_auc", lang), color="#2F855A")

    ax.set_ylabel(t("chart_ylabel_score", lang), fontsize=11, fontweight="bold")
    ax.set_title(t("chart_comp_title_short", lang), fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=28, ha="right", fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper right")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(
                    f"{h:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                )

    plt.tight_layout()
    return fig


def _plot_feature_importance(fi_df: pd.DataFrame, lang: str, top_n: int = 15):
    configure_matplotlib_fonts(lang)
    if fi_df.empty or "Mean Importance (%)" not in fi_df.columns:
        return None
    top = fi_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4.0, len(top) * 0.34)))
    bars = ax.barh(top["Feature"], top["Mean Importance (%)"], color="#2B6CB0")
    ax.set_xlabel(t("chart_fi_xlabel", lang), fontsize=10, fontweight="bold")
    ax.set_title(t("chart_fi_title_short", lang, n=len(top)), fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    max_val = float(top["Mean Importance (%)"].max()) if len(top) else 10.0
    ax.set_xlim(0, max_val * 1.18 + 0.5)
    for bar in bars:
        w = bar.get_width()
        ax.annotate(
            f"{w:.2f}%",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
        )
    plt.tight_layout()
    return fig


# =============================================================================
# SIDEBAR: LANGUAGE & ANALYSIS CONTROLS
# =============================================================================
with st.sidebar:
    lang = st.selectbox(
        "🌐 Language / 語言",
        options=list(SUPPORTED_LANGUAGES.keys()),
        format_func=lambda code: SUPPORTED_LANGUAGES[code],
        key="ui_language",
    )
    st.divider()

    st.header(t("st_sidebar_settings", lang))

    auto_run = st.checkbox(
        t("st_autorun_web", lang),
        value=False,
        help=t("st_autorun_web_help", lang),
    )

    min_samples = st.number_input(
        t("st_min_samples", lang),
        min_value=2,
        max_value=500,
        value=10,
        step=1,
        help=t("st_min_samples_help_web", lang),
    )

    missing_strategy = st.selectbox(
        t("st_missing_numeric", lang),
        options=["drop", "median"],
        format_func=lambda x: t("missing_drop", lang) if x == "drop" else t("missing_median", lang),
    )

    test_size = st.slider(
        t("st_test_size", lang),
        min_value=0.10,
        max_value=0.40,
        value=0.20,
        step=0.05,
    )

    use_smote = st.checkbox(
        t("st_use_smote", lang),
        value=True,
        help=t("st_use_smote_help", lang),
    )

    st.divider()
    st.subheader(t("st_tuning_subheader_web", lang))

    tuning_mode = st.radio(
        t("st_tuning_search", lang),
        options=["fast", "thorough"],
        format_func=lambda m: t("tuning_fast", lang) if m == "fast" else t("tuning_thorough_full", lang),
        index=0,
        help=t("st_tuning_help_web", lang),
    )

    c_cv1, c_cv2 = st.columns(2)
    with c_cv1:
        tuning_cv = st.number_input(t("st_tuning_folds", lang), min_value=2, max_value=10, value=3, step=1)
        cv_n_splits = st.number_input(t("st_eval_cv_folds", lang), min_value=2, max_value=10, value=4, step=1)
    with c_cv2:
        tuning_n_iter = st.number_input(
            t("st_max_trials", lang),
            min_value=4,
            max_value=50,
            value=10,
            step=2,
            disabled=(tuning_mode != "fast"),
        )
        cv_n_repeats = st.number_input(t("st_eval_repeats", lang), min_value=1, max_value=10, value=4, step=1)

    xgb_early_stopping = st.checkbox(t("cb_xgb_es", lang), value=True)
    random_state = st.number_input(t("st_random_seed", lang), min_value=0, max_value=9999, value=16, step=1)

    st.divider()
    st.caption(t("st_need_template", lang))
    st.download_button(
        label=t("st_download_template", lang),
        data=_get_demo_excel_bytes(),
        file_name="sample_datasheet_template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.divider()
    st.caption(t("citation_markdown", lang))
    st.caption(t("sidebar_credit", lang))


# =============================================================================
# HEADER
# =============================================================================
st.markdown(
    f"""
    <div class="hero-box">
        <h2 style="margin:0; color:#1B365D;">🧬 {t("app_title", lang)}</h2>
        <p style="margin:0.4rem 0 0.2rem 0; color:#334155;">
            {t("web_hero_desc", lang)}
        </p>
        <span class="privacy-pill">{t("web_privacy_pill", lang)}</span>
        <p style="margin:0.55rem 0 0 0; padding:0.45rem 0.7rem; background:#FFFFFF; border-left:3px solid #1B365D; border-radius:6px; color:#1E293B; font-size:0.83rem;">
            📚 {t("citation_html", lang)}
        </p>
        <p style="margin:0.45rem 0 0 0; color:#475569; font-size:0.84rem;">
            {t("web_hero_credit", lang)}
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# STEP 1: UPLOAD DATASHEET (MAIN PANEL)
# =============================================================================
st.subheader(t("st_step1_upload", lang))
up_col, demo_col = st.columns([3, 1])

with up_col:
    uploaded_file = st.file_uploader(
        t("st_drag_drop_label", lang),
        type=["xlsx", "xls", "csv"],
        label_visibility="collapsed",
    )

with demo_col:
    st.write("")
    if st.button(t("st_try_sample", lang), use_container_width=True):
        st.session_state["use_demo_data"] = True
        st.session_state.pop("analysis_output", None)
        st.session_state.pop("excel_bytes", None)
    if st.session_state.get("use_demo_data") and uploaded_file is None:
        if st.button(t("st_clear_sample", lang), use_container_width=True):
            st.session_state["use_demo_data"] = False
            st.session_state.pop("analysis_output", None)
            st.session_state.pop("excel_bytes", None)
            st.rerun()

df: Optional[pd.DataFrame] = None
source_name = ""
selected_sheet: Optional[str] = None

if uploaded_file is not None:
    st.session_state["use_demo_data"] = False
    raw_bytes = uploaded_file.getvalue()
    source_name = uploaded_file.name
    if Path(source_name).suffix.lower() in {".xlsx", ".xls"}:
        sheets = _read_excel_sheets(raw_bytes)
        if len(sheets) > 1:
            selected_sheet = st.selectbox(t("st_select_excel_sheet", lang), options=sheets, index=0)
        else:
            selected_sheet = sheets[0]
    try:
        df = _load_file_bytes(raw_bytes, source_name, selected_sheet)
    except Exception as exc:
        st.error(t("st_err_read_upload", lang, err=exc))
        st.stop()
elif st.session_state.get("use_demo_data"):
    df = _get_demo_df()
    source_name = "sample_datasheet.xlsx"

if df is None:
    st.info(t("st_info_upload_web", lang))
    with st.expander(t("st_exp_models_web", lang), expanded=True):
        info_df = pd.DataFrame(
            [
                {
                    "#": i + 1,
                    translate_column_name("Model", lang): model_display_name(m, lang),
                    t("st_col_description", lang): model_description(m, lang),
                }
                for i, m in enumerate(ALL_9_MODELS)
            ]
        )
        st.dataframe(info_df, use_container_width=True, hide_index=True)
    st.stop()


# =============================================================================
# STEP 2: DATA PREVIEW & COLUMN SELECTION
# =============================================================================
sheet_suffix = t("st_sheet_suffix", lang, sheet=selected_sheet) if selected_sheet else ""
st.subheader(t("st_step2_config", lang, name=source_name) + sheet_suffix)

m1, m2, m3 = st.columns(3)
m1.metric(t("st_metric_rows", lang), f"{len(df):,}")
m2.metric(t("st_metric_cols", lang), f"{len(df.columns):,}")
m3.metric(t("st_metric_missing", lang), f"{int(df.isna().sum().sum()):,}")

with st.expander(t("st_preview_10", lang), expanded=False):
    st.dataframe(df.head(10), use_container_width=True)

default_target, default_features, all_numeric = detect_default_columns(df)
all_cols = list(df.columns)

col_t, col_f = st.columns([1, 2])
with col_t:
    target_idx = all_cols.index(default_target) if default_target in all_cols else 0
    target_col = st.selectbox(t("st_target_col_web", lang), options=all_cols, index=target_idx)

with col_f:
    available_features = [c for c in all_numeric if c != target_col]
    valid_defaults = [c for c in default_features if c in available_features]
    feature_cols = st.multiselect(
        t("st_features_web", lang, n=len(available_features)),
        options=available_features,
        default=valid_defaults,
    )

# Cloud-friendly row cap notice for large uploads
max_rows: Optional[int] = None
if len(df) > 5000:
    st.warning(t("st_large_warn_web", lang, rows=len(df)))
    cap_on = st.checkbox(t("st_cap_cb_web", lang), value=True)
    if cap_on:
        max_rows = int(
            st.number_input(
                t("st_max_rows", lang),
                min_value=500,
                max_value=len(df),
                value=min(3000, len(df)),
                step=500,
            )
        )

target_counts = df[target_col].dropna().astype(str).str.strip().value_counts()
valid_class_count = int((target_counts >= min_samples).sum())
kept_rows_est = int(target_counts[target_counts >= min_samples].sum())
st.caption(
    t(
        "st_class_caption",
        lang,
        target=target_col,
        total=len(target_counts),
        valid=valid_class_count,
        min_s=min_samples,
        kept=kept_rows_est,
    )
)

selected_models = st.multiselect(
    t("st_select_models_web", lang),
    options=ALL_9_MODELS,
    default=list(ALL_9_MODELS),
    format_func=lambda m: model_display_name(m, lang),
)


# =============================================================================
# STEP 3: RUN ANALYSIS
# =============================================================================
dataset_sig = f"{source_name}|{selected_sheet}|{len(df)}|{target_col}|{len(feature_cols)}"
run_clicked = st.button(t("st_btn_run", lang), type="primary", use_container_width=True)
should_autorun = (
    auto_run
    and st.session_state.get("last_autorun_sig") != dataset_sig
    and len(feature_cols) > 0
    and len(selected_models) > 0
    and valid_class_count >= 2
)

if run_clicked or should_autorun:
    if len(feature_cols) == 0:
        st.error(t("st_err_no_features", lang))
        st.stop()
    if len(selected_models) == 0:
        st.error(t("st_err_no_models", lang))
        st.stop()
    if valid_class_count < 2:
        st.error(t("st_err_few_classes_web", lang, target=target_col, min_s=min_samples))
        st.stop()

    st.session_state["last_autorun_sig"] = dataset_sig

    config = AnalysisConfig(
        target_column=target_col,
        feature_columns=feature_cols,
        selected_models=selected_models,
        min_samples_per_class=int(min_samples),
        test_size=float(test_size),
        use_smote=bool(use_smote),
        missing_strategy=str(missing_strategy),
        tuning_mode=tuning_mode,
        tuning_cv=int(tuning_cv),
        tuning_n_iter=int(tuning_n_iter),
        cv_n_splits=int(cv_n_splits),
        cv_n_repeats=int(cv_n_repeats),
        random_state=int(random_state),
        max_rows=max_rows,
        xgb_early_stopping=bool(xgb_early_stopping),
    )

    progress_bar = st.progress(0.0, text=t("st_progress_preparing", lang))
    status_box = st.empty()
    logs: list[str] = []

    def _on_progress(done: int, total: int, model_name: str, msg: str):
        loc_msg = localize_progress_message(model_name, msg, lang)
        progress_bar.progress(min(1.0, done / max(total, 1)), text=f"[{done}/{total}] {loc_msg}")
        logs.append(f"• {loc_msg}")
        status_box.markdown("\n".join(logs[-6:]))

    try:
        output = run_ml_analysis(df, config, progress_callback=_on_progress)
        excel_bytes = export_excel_bytes(output, source_filename=source_name, lang=lang)
        st.session_state["analysis_output"] = output
        st.session_state["excel_bytes"] = excel_bytes
        st.session_state["excel_lang"] = lang
        st.session_state["result_source_name"] = source_name
        progress_bar.progress(1.0, text=t("st_progress_done_web", lang))
    except Exception as exc:
        st.error(t("st_err_analysis_failed", lang, err=exc))
        st.stop()


# =============================================================================
# STEP 4: RESULTS DASHBOARD & EXCEL DOWNLOAD
# =============================================================================
output: Optional[AnalysisOutput] = st.session_state.get("analysis_output")
result_source: str = st.session_state.get("result_source_name", source_name)

if output is not None:
    if st.session_state.get("excel_lang") != lang or st.session_state.get("excel_bytes") is None:
        st.session_state["excel_bytes"] = export_excel_bytes(
            output, source_filename=result_source, lang=lang
        )
        st.session_state["excel_lang"] = lang
    excel_bytes: bytes = st.session_state["excel_bytes"]

    st.divider()
    st.subheader(t("st_header_results_web", lang))

    ok_rows = output.summary_df[output.summary_df["Status"] == "OK"]
    meta = output.metadata

    k1, k2, k3, k4 = st.columns(4)
    if not ok_rows.empty:
        top_row = ok_rows.iloc[0]
        k1.metric(t("kpi_top_model", lang), model_display_name(str(top_row["Model"]), lang))
        acc_val = top_row["Whole Dataset CV Accuracy (%)"]
        auc_val = top_row["Whole Dataset CV AUC (%)"]
        k2.metric(t("kpi_best_acc_short", lang), f"{acc_val:.2f}%" if pd.notna(acc_val) else "—")
        k3.metric(t("kpi_best_auc", lang), f"{auc_val:.2f}%" if pd.notna(auc_val) else "—")
    else:
        k1.metric(t("kpi_top_model", lang), t("value_none", lang))
        k2.metric(t("kpi_best_acc_short", lang), "—")
        k3.metric(t("kpi_best_auc", lang), "—")

    k4.metric(t("kpi_samples_classes", lang), f"{meta['rows_after_class_filtering']:,} / {meta['n_classes']}")

    safe_stem = Path(result_source).stem.replace(" ", "_")[:45]
    safe_target = str(meta["target_column"]).replace(" ", "_")
    dl_name = f"ML_Results_{safe_stem}_{safe_target}_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"

    st.download_button(
        label=t("st_btn_download_excel", lang),
        data=excel_bytes,
        file_name=dl_name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

    tab_sum, tab_chart, tab_hp, tab_fi = st.tabs(
        [
            t("st_tab_summary_web", lang),
            t("st_tab_chart_web", lang),
            t("st_tab_hp", lang),
            t("st_tab_fi_web", lang),
        ]
    )

    with tab_sum:
        st.caption(t("st_summary_caption", lang))
        st.dataframe(_format_2dp(output.summary_df, lang), use_container_width=True, hide_index=True)

    with tab_chart:
        fig = _plot_model_comparison(output.summary_df, lang)
        if fig is not None:
            png_bytes = _fig_to_png_bytes(fig)
            st.pyplot(fig)
            plt.close(fig)
            st.download_button(
                label=t("st_btn_download_comp_png", lang),
                data=png_bytes,
                file_name=f"ML_Comparison_{safe_target}.png",
                mime="image/png",
            )
        else:
            st.info(t("st_no_chart_data", lang))

    with tab_hp:
        st.markdown(f"#### {t('st_hp_header', lang)}")
        st.dataframe(_format_2dp(output.hyperparams_df, lang), use_container_width=True, hide_index=True)

        st.markdown(f"#### {t('st_hp_per_model_web', lang)}")
        for r in output.results:
            disp_m = model_display_name(r.model_name, lang)
            disp_st = status_label(r.status, lang)
            with st.expander(f"{disp_m} — {disp_st} ({r.elapsed_seconds:.2f}s)"):
                if r.status == "OK":
                    st.markdown(t("st_best_hp_bold", lang, params=r.best_params_str))
                    st.markdown(t("st_method_bold", lang, method=r.notes))
                    st.json(r.best_params)
                else:
                    st.error(r.error_message)

    with tab_fi:
        fig_fi = _plot_feature_importance(output.feature_importance_df, lang, top_n=15)
        if fig_fi is not None:
            fi_png = _fig_to_png_bytes(fig_fi)
            st.pyplot(fig_fi)
            plt.close(fig_fi)
            st.download_button(
                label=t("st_btn_download_fi_png", lang),
                data=fi_png,
                file_name=f"Feature_Importance_{safe_target}.png",
                mime="image/png",
            )

        st.markdown(f"#### {t('st_fi_table_web', lang)}")
        st.dataframe(_format_2dp(output.feature_importance_df, lang), use_container_width=True, hide_index=True)

        st.markdown(f"#### {t('st_class_dist_header', lang)}")
        col_cls = translate_column_name("Class", lang)
        col_whole = translate_column_name("Whole Dataset Count", lang)
        col_before = translate_column_name("Train Before SMOTE", lang)
        col_after = translate_column_name("Train After SMOTE", lang)
        cls_rows = [
            {
                col_cls: cls_name,
                col_whole: meta["class_counts_filtered"].get(cls_name, 0),
                col_before: meta["train_counts_before_smote"].get(cls_name, 0),
                col_after: meta["train_counts_after_smote"].get(cls_name, 0),
            }
            for cls_name in meta["classes"]
        ]
        st.dataframe(pd.DataFrame(cls_rows), use_container_width=True, hide_index=True)
