"""
Internationalization (i18n) support for AutoAI 9-Model Machine Learning Analysis Generator.

Supported languages:
- "en": English
- "zh_TW": Traditional Chinese (Taiwan) / 繁體中文（台灣）
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional

import pandas as pd

SUPPORTED_LANGUAGES: Dict[str, str] = {
    "en": "English",
    "zh_TW": "繁體中文（台灣）",
}

DEFAULT_LANGUAGE = "en"

METHOD_CITATION = (
    "Hsiung, S.Y., Deng, S.X., Li, J., Huang, S.Y., Liaw, C.K., Huang, S.Y., "
    "Wang, C.C. and Hsieh, Y.S., 2023. Machine learning-based monosaccharide "
    "profiling for tissue-specific classification of Wolfiporia extensa samples. "
    "Carbohydrate Polymers, 322, p.121338."
)

# =============================================================================
# MODEL DISPLAY NAMES, DESCRIPTIONS & ORIGINS
# =============================================================================
MODEL_DISPLAY_NAMES: Dict[str, Dict[str, str]] = {
    "en": {
        "XGBoost": "XGBoost",
        "Gradient Boosting": "Gradient Boosting",
        "Random Forest": "Random Forest",
        "Linear Discriminant Analysis (LDA)": "Linear Discriminant Analysis (LDA)",
        "Logistic Regression": "Logistic Regression",
        "Extra Trees": "Extra Trees",
        "Decision Tree": "Decision Tree",
        "K-Nearest Neighbors (KNN)": "K-Nearest Neighbors (KNN)",
        "Support Vector Machine (SVM)": "Support Vector Machine (SVM)",
    },
    "zh_TW": {
        "XGBoost": "XGBoost（極限梯度提升）",
        "Gradient Boosting": "梯度提升 (Gradient Boosting)",
        "Random Forest": "隨機森林 (Random Forest)",
        "Linear Discriminant Analysis (LDA)": "線性判別分析 (LDA)",
        "Logistic Regression": "羅吉斯迴歸 (Logistic Regression)",
        "Extra Trees": "極端隨機樹 (Extra Trees)",
        "Decision Tree": "決策樹 (Decision Tree)",
        "K-Nearest Neighbors (KNN)": "K-近鄰演算法 (KNN)",
        "Support Vector Machine (SVM)": "支援向量機 (SVM)",
    },
}

MODEL_CHART_SHORT_NAMES: Dict[str, Dict[str, str]] = {
    "en": {
        "XGBoost": "XGBoost",
        "Gradient Boosting": "Gradient Boosting",
        "Random Forest": "Random Forest",
        "Linear Discriminant Analysis (LDA)": "LDA",
        "Logistic Regression": "Logistic Regression",
        "Extra Trees": "Extra Trees",
        "Decision Tree": "Decision Tree",
        "K-Nearest Neighbors (KNN)": "KNN",
        "Support Vector Machine (SVM)": "SVM",
    },
    "zh_TW": {
        "XGBoost": "XGBoost",
        "Gradient Boosting": "梯度提升",
        "Random Forest": "隨機森林",
        "Linear Discriminant Analysis (LDA)": "線性判別 (LDA)",
        "Logistic Regression": "羅吉斯迴歸",
        "Extra Trees": "極端隨機樹",
        "Decision Tree": "決策樹",
        "K-Nearest Neighbors (KNN)": "K-近鄰 (KNN)",
        "Support Vector Machine (SVM)": "支援向量機 (SVM)",
    },
}

MODEL_DESCRIPTIONS_I18N: Dict[str, Dict[str, str]] = {
    "en": {
        "XGBoost": "Extreme Gradient Boosted Trees with L1/L2 regularization",
        "Gradient Boosting": "Stage-wise additive gradient boosted decision trees",
        "Random Forest": "Class-balanced ensemble of bootstrapped decision trees",
        "Linear Discriminant Analysis (LDA)": "Standardized linear discriminant projection with shrinkage tuning",
        "Logistic Regression": "Standardized class-balanced multinomial logistic classifier",
        "Extra Trees": "Class-balanced extremely randomized tree ensemble",
        "Decision Tree": "Single class-balanced CART decision tree",
        "K-Nearest Neighbors (KNN)": "Standardized distance/uniform nearest-neighbor classifier",
        "Support Vector Machine (SVM)": "Standardized RBF/Linear SVM (auto-scales for large datasets)",
    },
    "zh_TW": {
        "XGBoost": "具 L1/L2 正規化的極限梯度提升樹",
        "Gradient Boosting": "分階段累加梯度提升決策樹",
        "Random Forest": "類別平衡的自助抽樣決策樹集成模型",
        "Linear Discriminant Analysis (LDA)": "具收縮參數調校的標準化線性判別投影",
        "Logistic Regression": "標準化類別平衡多類別羅吉斯分類器",
        "Extra Trees": "類別平衡的極端隨機樹集成模型",
        "Decision Tree": "單一類別平衡 CART 決策樹",
        "K-Nearest Neighbors (KNN)": "標準化距離加權／均勻權重近鄰分類器",
        "Support Vector Machine (SVM)": "標準化 RBF／線性支援向量機（大型資料集自動調整）",
    },
}

MODEL_ORIGINS_I18N: Dict[str, Dict[str, str]] = {
    "en": {
        "XGBoost": "9-model benchmark suite",
        "Gradient Boosting": "9-model benchmark suite",
        "Random Forest": "9-model benchmark suite",
        "Linear Discriminant Analysis (LDA)": "9-model benchmark suite",
        "Logistic Regression": "9-model benchmark suite",
        "Extra Trees": "9-model benchmark suite",
        "Decision Tree": "9-model benchmark suite",
        "K-Nearest Neighbors (KNN)": "9-model benchmark suite",
        "Support Vector Machine (SVM)": "9-model benchmark suite",
    },
    "zh_TW": {
        "XGBoost": "9 模型基準測試套件",
        "Gradient Boosting": "9 模型基準測試套件",
        "Random Forest": "9 模型基準測試套件",
        "Linear Discriminant Analysis (LDA)": "9 模型基準測試套件",
        "Logistic Regression": "9 模型基準測試套件",
        "Extra Trees": "9 模型基準測試套件",
        "Decision Tree": "9 模型基準測試套件",
        "K-Nearest Neighbors (KNN)": "9 模型基準測試套件",
        "Support Vector Machine (SVM)": "9 模型基準測試套件",
    },
}

# =============================================================================
# DATAFRAME COLUMN HEADER TRANSLATIONS
# =============================================================================
COLUMN_LABELS: Dict[str, Dict[str, str]] = {
    "en": {
        "Model": "Model",
        "Status": "Status",
        "Tuning Train CV Accuracy (%)": "Tuning Train CV Accuracy (%)",
        "Tuning Train CV SD (%)": "Tuning Train CV SD (%)",
        "Tuning Test CV Accuracy (%)": "Tuning Test CV Accuracy (%)",
        "Tuning Test CV SD (%)": "Tuning Test CV SD (%)",
        "Holdout Test Accuracy (%)": "Holdout Test Accuracy (%)",
        "Holdout Test AUC (%)": "Holdout Test AUC (%)",
        "Whole Dataset CV Accuracy (%)": "Whole Dataset CV Accuracy (%)",
        "Whole Dataset CV Accuracy SD (%)": "Whole Dataset CV Accuracy SD (%)",
        "Whole Dataset CV AUC (%)": "Whole Dataset CV AUC (%)",
        "Whole Dataset CV AUC SD (%)": "Whole Dataset CV AUC SD (%)",
        "Overfitting Gap (%)": "Overfitting Gap (%)",
        "Best Hyperparameters": "Best Hyperparameters",
        "Runtime (s)": "Runtime (s)",
        "Source / Notes": "Source / Notes",
        "Method / Tuning Details": "Method / Tuning Details",
        "Hyperparameter": "Hyperparameter",
        "Best Value": "Best Value",
        "Search Space": "Search Space",
        "Tuning Best CV Accuracy (%)": "Tuning Best CV Accuracy (%)",
        "Feature": "Feature",
        "Mean Importance (%)": "Mean Importance (%)",
        "Setting": "Setting",
        "Value": "Value",
        "Class": "Class",
        "Whole Dataset Count": "Whole Dataset Count",
        "Train Before SMOTE": "Train Before SMOTE",
        "Train After SMOTE": "Train After SMOTE",
        "Train Count (Before SMOTE)": "Train Count (Before SMOTE)",
        "Train Count (After SMOTE)": "Train Count (After SMOTE)",
    },
    "zh_TW": {
        "Model": "模型",
        "Status": "狀態",
        "Tuning Train CV Accuracy (%)": "調校訓練集 CV 準確率 (%)",
        "Tuning Train CV SD (%)": "調校訓練集 CV 標準差 (%)",
        "Tuning Test CV Accuracy (%)": "調校驗證集 CV 準確率 (%)",
        "Tuning Test CV SD (%)": "調校驗證集 CV 標準差 (%)",
        "Holdout Test Accuracy (%)": "保留測試集準確率 (%)",
        "Holdout Test AUC (%)": "保留測試集 AUC (%)",
        "Whole Dataset CV Accuracy (%)": "全資料集 CV 準確率 (%)",
        "Whole Dataset CV Accuracy SD (%)": "全資料集 CV 準確率標準差 (%)",
        "Whole Dataset CV AUC (%)": "全資料集 CV AUC (%)",
        "Whole Dataset CV AUC SD (%)": "全資料集 CV AUC 標準差 (%)",
        "Overfitting Gap (%)": "過度擬合差距 (%)",
        "Best Hyperparameters": "最佳超參數",
        "Runtime (s)": "執行時間 (秒)",
        "Source / Notes": "來源 / 備註",
        "Method / Tuning Details": "方法 / 調校細節",
        "Hyperparameter": "超參數",
        "Best Value": "最佳值",
        "Search Space": "搜尋空間",
        "Tuning Best CV Accuracy (%)": "調校最佳 CV 準確率 (%)",
        "Feature": "特徵",
        "Mean Importance (%)": "平均重要性 (%)",
        "Setting": "設定項目",
        "Value": "數值",
        "Class": "類別",
        "Whole Dataset Count": "全資料集樣本數",
        "Train Before SMOTE": "訓練集（SMOTE 前）",
        "Train After SMOTE": "訓練集（SMOTE 後）",
        "Train Count (Before SMOTE)": "訓練集樣本數（SMOTE 前）",
        "Train Count (After SMOTE)": "訓練集樣本數（SMOTE 後）",
    },
}

STATUS_LABELS: Dict[str, Dict[str, str]] = {
    "en": {"OK": "OK", "ERROR": "ERROR"},
    "zh_TW": {"OK": "完成", "ERROR": "錯誤"},
}

# =============================================================================
# UI & REPORT TRANSLATION CATALOG
# =============================================================================
TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en": {
        # General / Branding
        "lang_label": "Language",
        "app_title": "AutoAI 9-Model Machine Learning Analysis Generator",
        "page_title_local": "AutoAI ML Analysis Results Generator",
        "page_title_web": "AutoAI ML Analysis Generator",
        "desktop_subtitle": (
            "Standalone Desktop App — Open or drag-and-drop an Excel (.xlsx/.xls) or CSV datasheet, "
            "run 9 tuned ML models with cross-validation, and export a formatted .xlsx report (values to 2 decimal places)."
        ),
        "desktop_credit": "Created by Shih-Yi Winnie Hsiung  |  © 2026 Shih-Yi Winnie Hsiung (MIT License)",
        "desktop_footer": "Created by Shih-Yi Winnie Hsiung  •  Copyright © 2026 Shih-Yi Winnie Hsiung  •  Licensed under the MIT License",
        "citation_notice": (
            "Method Reference (models originate from): Hsiung, S.Y., Deng, S.X., Li, J., Huang, S.Y., "
            "Liaw, C.K., Huang, S.Y., Wang, C.C. and Hsieh, Y.S., 2023. Machine learning-based "
            "monosaccharide profiling for tissue-specific classification of Wolfiporia extensa samples. "
            "Carbohydrate Polymers, 322, p.121338."
        ),
        "citation_html": (
            "<strong>Method Reference:</strong> The models originate from the method in "
            "Hsiung, S.Y., Deng, S.X., Li, J., Huang, S.Y., Liaw, C.K., Huang, S.Y., "
            "Wang, C.C. and Hsieh, Y.S., 2023. Machine learning-based monosaccharide profiling "
            "for tissue-specific classification of <em>Wolfiporia extensa</em> samples. "
            "<em>Carbohydrate Polymers</em>, 322, p.121338."
        ),
        "citation_markdown": (
            "**📚 Method Reference / Citation:** The models originate from the method in "
            "Hsiung, S.Y., Deng, S.X., Li, J., Huang, S.Y., Liaw, C.K., Huang, S.Y., "
            "Wang, C.C. and Hsieh, Y.S., 2023. Machine learning-based monosaccharide profiling "
            "for tissue-specific classification of *Wolfiporia extensa* samples. "
            "*Carbohydrate Polymers*, 322, p.121338."
        ),
        "web_caption_local": (
            "Upload an Excel (.xlsx / .xls) or CSV datasheet to automatically run hyperparameter tuning, "
            "training-set cross-validation, and whole-dataset Accuracy & ROC-AUC cross-validation across "
            "9 machine learning models — formatted to 2 decimal places (e.g., 20.45) with instant Excel export.  \n"
            "**Created by Shih-Yi Winnie Hsiung** · Copyright © 2026 Shih-Yi Winnie Hsiung · MIT License"
        ),
        "web_hero_desc": (
            "Upload an Excel (<code>.xlsx</code> / <code>.xls</code>) or <code>.csv</code> datasheet to automatically run "
            "hyperparameter tuning and cross-validation across 9 ML models, inspect best hyperparameters, "
            "and download a formatted Excel report (all metrics to 2 decimal places, e.g. <code>20.45</code>)."
        ),
        "web_privacy_pill": "🔒 Session-only processing — uploaded files are never saved to disk",
        "web_hero_credit": "Created by <strong>Shih-Yi Winnie Hsiung</strong> &nbsp;·&nbsp; Copyright © 2026 Shih-Yi Winnie Hsiung &nbsp;·&nbsp; MIT License",
        "sidebar_credit": "Created by **Shih-Yi Winnie Hsiung**  \n© 2026 Shih-Yi Winnie Hsiung · MIT License",
        "xgboost_missing_warning": (
            "`xgboost` is not installed in this Python environment; XGBoost will fall back to "
            "`HistGradientBoostingClassifier`. Run `pip install xgboost` to use `XGBClassifier`."
        ),
        # Desktop Sidebar Groups
        "grp_load": "1. Load Datasheet (Excel / CSV)",
        "grp_columns": "2. Target & Feature Columns",
        "grp_models": "3. Machine Learning Models (9)",
        "grp_settings": "4. Preprocessing, Tuning & CV",
        # Desktop Buttons & File Controls
        "btn_open_file": "Open Excel / CSV...",
        "btn_load_sample": "Load Sample",
        "btn_save_template": "Save Sample Excel Template (.xlsx)",
        "no_file_loaded": "No file loaded (you can also drag & drop a file here)",
        "lbl_excel_sheet": "Excel Sheet:",
        "lbl_target": "Target:",
        "class_summary_empty": "Select a target column to see class counts.",
        "class_summary_fmt": "Classes: {total} total → {valid} with ≥ {min_s} samples (~{kept:,} rows kept)",
        "lbl_numeric_features": "Numeric Features:",
        "btn_all": "All",
        "btn_default": "Default",
        "btn_none": "None",
        "btn_select_all_9": "Select All 9",
        "btn_clear": "Clear",
        # Settings Form Labels
        "lbl_min_samples": "Min samples/class:",
        "lbl_missing_values": "Missing values:",
        "missing_drop": "Drop rows with NaN",
        "missing_drop_default": "Drop rows with NaN (script default)",
        "missing_median": "Impute column median",
        "lbl_test_ratio": "Holdout test ratio:",
        "cb_smote": "Apply SMOTE (training set only)",
        "lbl_tuning_mode": "Tuning mode:",
        "tuning_fast": "Fast (RandomizedSearchCV)",
        "tuning_thorough": "Thorough (GridSearchCV)",
        "tuning_thorough_full": "Thorough (Full GridSearchCV)",
        "lbl_tuning_cv": "Tuning CV folds:",
        "lbl_tuning_iter": "Max tuning trials:",
        "lbl_eval_splits": "Eval CV folds:",
        "lbl_eval_repeats": "Eval CV repeats:",
        "cb_xgb_es": "XGBoost early stopping refinement",
        "cb_cap_rows": "Cap rows (stratified sample):",
        "lbl_random_seed": "Random seed:",
        # Desktop Main Workspace
        "btn_run_analysis": "Run 9-Model ML Analysis",
        "btn_export_excel": "Export Excel Results (.xlsx)...",
        "status_ready": "Ready — open an Excel or CSV datasheet to begin.",
        "status_loaded": "Loaded '{name}' — click 'Run 9-Model ML Analysis' to start.",
        "status_preparing": "Preparing dataset & starting hyperparameter tuning...",
        "status_complete": "Analysis complete! Ready to export formatted Excel report.",
        "status_failed": "Analysis failed.",
        "file_info_loaded": "Loaded: {name}\nRows: {rows:,} | Columns: {cols:,} | Missing cells: {missing:,}",
        # KPI Cards
        "kpi_top_model": "Top Model",
        "kpi_best_acc": "Best Whole-Dataset CV Accuracy",
        "kpi_best_acc_short": "Best Whole-Dataset CV Acc",
        "kpi_best_auc": "Best Whole-Dataset CV AUC",
        "kpi_samples_classes": "Samples / Classes",
        "kpi_dataset_samples_classes": "Dataset (Samples / Classes)",
        "value_none": "None",
        # Desktop Tabs
        "tab_summary_desktop": "Summary Results (2dp)",
        "tab_chart_desktop": "Performance Chart",
        "tab_hp_desktop": "Best Hyperparameters",
        "tab_fi_desktop": "Feature Importance",
        "tab_preview_desktop": "Data Preview & Log",
        "btn_save_comp_chart": "Save Comparison Chart (.png)...",
        "btn_save_fi_chart": "Save Feature Importance Chart (.png)...",
        # Desktop Dialogs & Alerts
        "dlg_open_title": "Open Excel or CSV Datasheet",
        "dlg_open_filter": "Datasheets (*.xlsx *.xls *.csv);;Excel Files (*.xlsx *.xls);;CSV Files (*.csv)",
        "dlg_err_read_file_title": "Error Reading File",
        "dlg_err_read_file_body": "Could not load file:\n{err}",
        "dlg_err_read_sheet_title": "Error Reading Sheet",
        "dlg_save_template_title": "Save Sample Excel Template",
        "dlg_excel_filter": "Excel Workbook (*.xlsx)",
        "dlg_template_saved_title": "Template Saved",
        "dlg_template_saved_body": "Saved sample Excel template to:\n{path}",
        "dlg_save_failed_title": "Save Failed",
        "dlg_no_features_title": "No Features Selected",
        "dlg_no_features_body": "Please check at least one numeric feature column.",
        "dlg_no_models_title": "No Models Selected",
        "dlg_no_models_body": "Please check at least one machine learning model.",
        "dlg_analysis_failed_title": "Analysis Failed",
        "dlg_export_title": "Save Formatted Excel Report",
        "dlg_export_ok_title": "Excel Report Exported",
        "dlg_export_ok_body": "Formatted 4-sheet Excel report saved to:\n{path}",
        "dlg_export_fail_title": "Export Failed",
        "dlg_save_chart_title": "Save Chart as PNG",
        "dlg_png_filter": "PNG Image (*.png)",
        "dlg_save_chart_fail_title": "Save Chart Failed",
        # Desktop Log Messages
        "log_loaded_file": "Loaded '{name}' ({rows:,} rows, {cols} columns).",
        "log_switched_sheet": "Switched to Excel sheet '{sheet}' ({rows:,} rows).",
        "log_loaded_demo": "Loaded built-in 240-row sample datasheet.",
        "log_saved_template": "Saved sample Excel template to {path}",
        "log_start_analysis": (
            "Starting analysis: target='{target}', features={n_feat}, models={n_mod}, "
            "mode='{mode}', CV={splits}x{repeats}, SMOTE={smote}"
        ),
        "log_all_finished": "All models finished successfully.",
        "log_error": "ERROR: {err}",
        "log_exported_excel": "Exported Excel report to: {path}",
        "log_saved_chart": "Saved chart to: {path}",
        # Charts
        "chart_comp_title": "9-Model Machine Learning Performance Comparison",
        "chart_comp_title_short": "9-Model Performance Comparison",
        "chart_ylabel_score": "Score (%)",
        "chart_legend_tune_val": "Tuning Test CV Acc (%)",
        "chart_legend_whole_acc": "Whole Dataset CV Acc (%)",
        "chart_legend_whole_auc": "Whole Dataset CV AUC (%)",
        "chart_fi_title": "Top {n} Most Important Features (Averaged Across Models)",
        "chart_fi_title_short": "Top {n} Features (Averaged Across Models)",
        "chart_fi_xlabel": "Mean Normalized Importance (%)",
        # Streamlit Web App (Local & Cloud)
        "st_sidebar_upload": "1. Upload Datasheet",
        "st_uploader_label": "Upload Excel or CSV file",
        "st_uploader_help": "Supports .xlsx, .xls, and .csv files.",
        "st_example_none": "(None — use uploaded file)",
        "st_example_label": "Or load an example file",
        "st_example_help": "Select a sample dataset.",
        "st_excel_sheet": "Excel sheet",
        "st_select_excel_sheet": "Select Excel sheet to analyze",
        "st_sidebar_settings_num": "2. Analysis Settings",
        "st_sidebar_settings": "Analysis Settings",
        "st_autorun_local": "Auto-run immediately when file loads",
        "st_autorun_local_help": "Automatically execute the 9-model pipeline as soon as an Excel/CSV datasheet is uploaded.",
        "st_autorun_web": "Auto-run immediately on file upload",
        "st_autorun_web_help": "Automatically run all selected models as soon as you upload a datasheet.",
        "st_min_samples": "Min samples per class",
        "st_min_samples_help": "Classes with fewer samples than this threshold are removed before splitting.",
        "st_min_samples_help_web": "Classes with fewer samples than this threshold are filtered out before modeling.",
        "st_missing_feature": "Missing feature values",
        "st_missing_numeric": "Missing numeric values",
        "st_test_size": "Holdout test set ratio",
        "st_use_smote": "Apply SMOTE to training set",
        "st_use_smote_help": "Balances classes on the training split only (prevents data leakage).",
        "st_tuning_subheader": "Hyperparameter Tuning & CV",
        "st_tuning_subheader_web": "Tuning & Cross-Validation",
        "st_tuning_mode": "Tuning mode",
        "st_tuning_search": "Hyperparameter search",
        "st_tuning_help_local": "Fast searches up to N random combinations per large grid (full GridSearch on smaller grids). Thorough tests every combination.",
        "st_tuning_help_web": "Fast is recommended for web browser sessions; Thorough tests every grid combination.",
        "st_tuning_cv": "Tuning CV folds",
        "st_tuning_folds": "Tuning folds",
        "st_eval_cv_folds": "Eval CV folds",
        "st_max_tuning_trials": "Max tuning trials",
        "st_max_trials": "Max trials",
        "st_eval_cv_repeats": "Eval CV repeats",
        "st_eval_repeats": "Eval repeats",
        "st_random_seed": "Random seed",
        "st_need_template": "Need a quick template?",
        "st_download_template": "📄 Download Sample Excel Template",
        "st_step1_upload": "1. Upload Your Datasheet",
        "st_drag_drop_label": "Drag and drop an Excel (.xlsx, .xls) or CSV (.csv) file here",
        "st_try_sample": "✨ Try Sample Datasheet",
        "st_clear_sample": "Clear Sample",
        "st_err_read_upload": "Could not read uploaded file: {err}",
        "st_info_upload_local": (
            "👈 Upload an **Excel (.xlsx / .xls)** or **CSV** datasheet in the sidebar to begin."
        ),
        "st_info_upload_web": (
            "Upload an **Excel** or **CSV** file above — or click **✨ Try Sample Datasheet** to explore a live demo."
        ),
        "st_exp_models_local": "Included 9 Machine Learning Models",
        "st_exp_models_web": "View the 9 Machine Learning Models Included",
        "st_col_source": "Source",
        "st_col_description": "Description",
        "st_dataset_preview": "Dataset Preview — `{name}`",
        "st_step2_config": "2. Configure Columns & Models — `{name}`",
        "st_sheet_suffix": " (Sheet: `{sheet}`)",
        "st_metric_rows": "Rows",
        "st_metric_cols": "Columns",
        "st_metric_missing": "Missing Cells",
        "st_preview_10": "Preview first 10 rows",
        "st_target_col_local": "Target column (classification label)",
        "st_target_col_web": "Target column (class label)",
        "st_features_local": "Numeric feature columns ({n} numeric columns detected)",
        "st_features_web": "Numeric feature columns ({n} detected)",
        "st_large_warn_local": (
            "Large dataset detected (**{rows:,} rows**). Running 9 tuned models with "
            "{splits}×{repeats} CV on all rows can take significant time. "
            "You can optionally enable stratified subsampling below for faster turnaround."
        ),
        "st_large_warn_web": (
            "Large datasheet detected (**{rows:,} rows**). On web hosting, stratified subsampling "
            "is recommended so all 9 tuned models complete smoothly without timing out."
        ),
        "st_cap_cb_local": "Use stratified subsample cap (recommended for quick runs on >10k rows)",
        "st_cap_cb_web": "Use stratified subsample cap (recommended for >5,000 rows)",
        "st_max_rows": "Max rows (stratified sample)",
        "st_class_caption": (
            "Target `{target}`: **{total}** total classes → "
            "**{valid}** classes with ≥ {min_s} samples (~{kept:,} rows retained)."
        ),
        "st_select_models_local": "Select Machine Learning Models (all 9 selected by default)",
        "st_select_models_web": "Machine Learning Models (all 9 selected by default)",
        "st_btn_run": "🚀 Run 9-Model ML Analysis",
        "st_err_no_features": "Please select at least one numeric feature column.",
        "st_err_no_models": "Please select at least one model.",
        "st_err_few_classes_local": (
            "Target '{target}' has fewer than 2 classes with ≥ {min_s} samples. "
            "Lower 'Min samples per class' or choose a different target column."
        ),
        "st_err_few_classes_web": (
            "Target '{target}' has fewer than 2 classes with ≥ {min_s} samples. "
            "Lower 'Min samples per class' in the sidebar or pick another target column."
        ),
        "st_progress_preparing": "Preparing dataset...",
        "st_progress_done_local": "✅ All models completed!",
        "st_progress_done_web": "✅ Analysis complete!",
        "st_err_analysis_failed": "Analysis failed: {err}",
        "st_header_results_local": "📊 Analysis Results",
        "st_header_results_web": "3. Analysis Results & Excel Download",
        "st_btn_download_excel": "⬇️ Download Full Excel Results Sheet (.xlsx)",
        "st_tab_summary_local": "📋 Summary Results Table",
        "st_tab_summary_web": "📋 Summary Results",
        "st_tab_chart_local": "📈 Performance Comparison",
        "st_tab_chart_web": "📈 Performance Chart",
        "st_tab_hp": "⚙️ Best Hyperparameters",
        "st_tab_fi_local": "🔍 Feature Importance & Dataset Info",
        "st_tab_fi_web": "🔍 Feature Importance & Classes",
        "st_summary_caption": (
            "All values are percentages rounded to 2 decimal places (e.g., `20.45`). "
            "Includes Tuning Training & Test CV results on the training dataset, Holdout Test metrics, "
            "and Final Whole-Dataset Repeated Stratified K-Fold CV Accuracy & ROC-AUC."
        ),
        "st_no_chart_data": "No successful model results to plot.",
        "st_btn_download_comp_png": "🖼️ Download Comparison Chart (.png)",
        "st_btn_download_fi_png": "🖼️ Download Feature Importance Chart (.png)",
        "st_hp_header": "Best Hyperparameters Found During Training",
        "st_hp_per_model_local": "Per-Model Parameter Summary",
        "st_hp_per_model_web": "Per-Model Details",
        "st_best_hp_bold": "**Best Hyperparameters:** `{params}`",
        "st_method_bold": "**Method:** {method}",
        "st_fi_table_local": "Feature Importance Table (%)",
        "st_fi_table_web": "Normalized Feature Importance Table (%)",
        "st_class_dist_header": "Class Distribution (Before & After SMOTE)",
        # Progress message localization
        "prog_tuning": "Tuning & cross-validating {model}...",
        "prog_done_metrics": "Completed {model} — Whole CV Acc: {acc}%, AUC: {auc}%",
        "prog_done_status": "Completed {model} ({status})",
        # Excel Report Strings
        "xl_wb_title": "AutoAI 9-Model Machine Learning Analysis Results",
        "xl_sheet_summary": "ML_Results_Summary",
        "xl_sheet_hp": "Best_Hyperparameters",
        "xl_sheet_fi": "Feature_Importance",
        "xl_sheet_cfg": "Dataset_and_Config",
        "xl_sum_title": "AutoAI 9-Model Machine Learning Analysis Results",
        "xl_sum_subtitle": (
            "Source: {source} | Target: {target} | Samples: {samples} | Classes: {classes} "
            "| Features: {features} | CV: {splits}-fold x {repeats} repeats | SMOTE: {smote} | Generated: {ts}"
        ),
        "xl_sum_note": (
            "Note: All Accuracy, AUC, SD, and Overfitting Gap values are percentages rounded to 2 decimal places (e.g., 20.45). "
            "Green row highlights the highest Whole Dataset CV Accuracy."
        ),
        "xl_hp_title": "Best Hyperparameters Identified During Training",
        "xl_hp_subtitle": "Tuning Mode: {mode} | Tuning CV Folds: {cv}",
        "xl_fi_title": "Normalized Feature Importance Across Models (%)",
        "xl_fi_subtitle": "Each model's importances are normalized to sum to 100.00% (sorted by Mean Importance).",
        "xl_cfg_title": "Dataset Summary & Analysis Configuration",
        "xl_cfg_class_dist": "Class Distribution",
        "xl_cfg_creator": "Tool Creator",
        "xl_cfg_copyright": "Copyright & License",
        "xl_cfg_citation": "Method Reference / Citation",
        "xl_cfg_source": "Source File",
        "xl_cfg_timestamp": "Generated Timestamp",
        "xl_cfg_target": "Target Column",
        "xl_cfg_orig_rows": "Original Rows",
        "xl_cfg_after_missing": "Rows After Missing-Value Handling",
        "xl_cfg_after_class": "Rows After Rare-Class Filtering",
        "xl_cfg_subsampled": "Stratified Subsampling Applied",
        "xl_cfg_min_samples": "Min Samples Per Class Filter",
        "xl_cfg_n_classes": "Number of Valid Classes",
        "xl_cfg_removed_classes": "Removed Rare Classes Count",
        "xl_cfg_n_features": "Number of Features",
        "xl_cfg_feature_cols": "Feature Columns",
        "xl_cfg_split_ratio": "Train/Test Split Ratio",
        "xl_cfg_train_before": "Train Samples (Before SMOTE)",
        "xl_cfg_train_after": "Train Samples (After SMOTE)",
        "xl_cfg_holdout": "Holdout Test Samples",
        "xl_cfg_smote_status": "SMOTE Status",
        "xl_cfg_tuning_mode": "Hyperparameter Tuning Mode",
        "xl_cfg_tuning_cv": "Tuning CV Folds",
        "xl_cfg_eval_cv": "Evaluation CV Strategy",
        "xl_cfg_random_state": "Random State",
        "xl_yes": "Yes",
        "xl_no": "No",
        "xl_default_source": "Uploaded Datasheet",
        # CLI strings
        "cli_loaded": "Loaded: {name} ({rows:,} rows, {cols} cols)",
        "cli_config": "Target: {target} | Features: {n_feat} | Models: {n_mod}",
        "cli_summary_banner": "SUMMARY RESULTS (2 DECIMAL PLACES)",
        "cli_saved_excel": "Excel report saved to: {path}",
    },
    "zh_TW": {
        # General / Branding
        "lang_label": "語言",
        "app_title": "AutoAI 九大機器學習模型資料分析產生器",
        "page_title_local": "AutoAI 機器學習分析結果產生器",
        "page_title_web": "AutoAI 機器學習分析產生器",
        "desktop_subtitle": (
            "獨立桌面應用程式 — 開啟或拖曳 Excel (.xlsx/.xls) 或 CSV 資料表，"
            "自動執行 9 種機器學習模型的超參數調校與交叉驗證，並匯出格式化 .xlsx 報告（數值精確至小數點後兩位）。"
        ),
        "desktop_credit": "開發者：Shih-Yi Winnie Hsiung  |  © 2026 Shih-Yi Winnie Hsiung (MIT 授權條款)",
        "desktop_footer": "開發者：Shih-Yi Winnie Hsiung  •  Copyright © 2026 Shih-Yi Winnie Hsiung  •  採用 MIT 授權條款",
        "citation_notice": (
            "方法來源與引用文獻（本工具模型源自此篇論文之方法）：Hsiung, S.Y., Deng, S.X., Li, J., Huang, S.Y., "
            "Liaw, C.K., Huang, S.Y., Wang, C.C. and Hsieh, Y.S., 2023. Machine learning-based "
            "monosaccharide profiling for tissue-specific classification of Wolfiporia extensa samples. "
            "Carbohydrate Polymers, 322, p.121338."
        ),
        "citation_html": (
            "<strong>方法來源與引用文獻：</strong>本工具之機器學習模型源自此篇論文之方法 — "
            "Hsiung, S.Y., Deng, S.X., Li, J., Huang, S.Y., Liaw, C.K., Huang, S.Y., "
            "Wang, C.C. and Hsieh, Y.S., 2023. Machine learning-based monosaccharide profiling "
            "for tissue-specific classification of <em>Wolfiporia extensa</em> samples. "
            "<em>Carbohydrate Polymers</em>, 322, p.121338."
        ),
        "citation_markdown": (
            "**📚 方法來源與引用文獻：**本工具之機器學習模型源自此篇論文之方法 — "
            "Hsiung, S.Y., Deng, S.X., Li, J., Huang, S.Y., Liaw, C.K., Huang, S.Y., "
            "Wang, C.C. and Hsieh, Y.S., 2023. Machine learning-based monosaccharide profiling "
            "for tissue-specific classification of *Wolfiporia extensa* samples. "
            "*Carbohydrate Polymers*, 322, p.121338."
        ),
        "web_caption_local": (
            "上傳 Excel (.xlsx / .xls) 或 CSV 資料表，自動對 9 種機器學習模型執行超參數調校、"
            "訓練集交叉驗證，以及全資料集準確率與 ROC-AUC 交叉驗證 — 所有數值四捨五入至小數點後兩位（例如 20.45），並支援即時匯出 Excel 報告。  \n"
            "**開發者：Shih-Yi Winnie Hsiung** · Copyright © 2026 Shih-Yi Winnie Hsiung · MIT 授權條款"
        ),
        "web_hero_desc": (
            "上傳 Excel (<code>.xlsx</code> / <code>.xls</code>) 或 <code>.csv</code> 資料表，自動對 9 種機器學習模型執行"
            "超參數調校與交叉驗證、檢視最佳超參數與圖表，並下載格式化 Excel 報告（所有指標精確至小數點後兩位，例如 <code>20.45</code>）。"
        ),
        "web_privacy_pill": "🔒 僅於工作階段記憶體中處理 — 上傳的檔案絕不會儲存於硬碟",
        "web_hero_credit": "開發者：<strong>Shih-Yi Winnie Hsiung</strong> &nbsp;·&nbsp; Copyright © 2026 Shih-Yi Winnie Hsiung &nbsp;·&nbsp; MIT 授權條款",
        "sidebar_credit": "開發者：**Shih-Yi Winnie Hsiung**  \n© 2026 Shih-Yi Winnie Hsiung · MIT 授權條款",
        "xgboost_missing_warning": (
            "此 Python 環境尚未安裝 `xgboost`，XGBoost 將自動改用 `HistGradientBoostingClassifier`。"
            "請執行 `pip install xgboost` 以啟用 `XGBClassifier`。"
        ),
        # Desktop Sidebar Groups
        "grp_load": "1. 載入資料表 (Excel / CSV)",
        "grp_columns": "2. 目標與特徵欄位",
        "grp_models": "3. 機器學習模型（共 9 種）",
        "grp_settings": "4. 資料前處理、調校與交叉驗證",
        # Desktop Buttons & File Controls
        "btn_open_file": "開啟 Excel / CSV...",
        "btn_load_sample": "載入範例",
        "btn_save_template": "儲存範例 Excel 範本 (.xlsx)",
        "no_file_loaded": "尚未載入檔案（也可直接將檔案拖曳至此視窗）",
        "lbl_excel_sheet": "Excel 工作表：",
        "lbl_target": "目標欄位：",
        "class_summary_empty": "請選擇目標欄位以檢視類別樣本數。",
        "class_summary_fmt": "類別數：共 {total} 類 → {valid} 類達 ≥ {min_s} 筆樣本（約保留 {kept:,} 筆資料）",
        "lbl_numeric_features": "數值特徵欄位：",
        "btn_all": "全選",
        "btn_default": "預設",
        "btn_none": "全不選",
        "btn_select_all_9": "全選 9 種模型",
        "btn_clear": "清除",
        # Settings Form Labels
        "lbl_min_samples": "每類最少樣本數：",
        "lbl_missing_values": "遺漏值處理：",
        "missing_drop": "刪除含遺漏值 (NaN) 的資料列",
        "missing_drop_default": "刪除含遺漏值 (NaN) 的資料列（腳本預設）",
        "missing_median": "以欄位中位數填補",
        "lbl_test_ratio": "保留測試集比例：",
        "cb_smote": "對訓練集套用 SMOTE（僅限訓練集）",
        "lbl_tuning_mode": "超參數調校模式：",
        "tuning_fast": "快速模式 (RandomizedSearchCV)",
        "tuning_thorough": "完整模式 (GridSearchCV)",
        "tuning_thorough_full": "完整模式 (Full GridSearchCV)",
        "lbl_tuning_cv": "調校 CV 折數：",
        "lbl_tuning_iter": "最大調校次數：",
        "lbl_eval_splits": "評估 CV 折數：",
        "lbl_eval_repeats": "評估 CV 重複次數：",
        "cb_xgb_es": "啟用 XGBoost 早停微調 (Early Stopping)",
        "cb_cap_rows": "限制最大資料列數（分層抽樣）：",
        "lbl_random_seed": "隨機種子：",
        # Desktop Main Workspace
        "btn_run_analysis": "開始執行 9 模型機器學習分析",
        "btn_export_excel": "匯出 Excel 分析報告 (.xlsx)...",
        "status_ready": "就緒 — 請開啟或拖曳 Excel / CSV 資料表以開始分析。",
        "status_loaded": "已載入「{name}」— 請點擊「開始執行 9 模型機器學習分析」。",
        "status_preparing": "正在準備資料集並啟動超參數調校...",
        "status_complete": "分析完成！現在可匯出格式化 Excel 報告。",
        "status_failed": "分析失敗。",
        "file_info_loaded": "已載入：{name}\n資料列數：{rows:,} | 欄位數：{cols:,} | 遺漏儲存格：{missing:,}",
        # KPI Cards
        "kpi_top_model": "最佳表現模型",
        "kpi_best_acc": "最高全資料集 CV 準確率",
        "kpi_best_acc_short": "最高全資料集 CV 準確率",
        "kpi_best_auc": "最高全資料集 CV AUC",
        "kpi_samples_classes": "樣本數 / 類別數",
        "kpi_dataset_samples_classes": "資料集（樣本數 / 類別數）",
        "value_none": "無",
        # Desktop Tabs
        "tab_summary_desktop": "分析結果總表 (小數兩位)",
        "tab_chart_desktop": "模型效能比較圖",
        "tab_hp_desktop": "最佳超參數",
        "tab_fi_desktop": "特徵重要性",
        "tab_preview_desktop": "資料預覽與紀錄",
        "btn_save_comp_chart": "儲存效能比較圖 (.png)...",
        "btn_save_fi_chart": "儲存特徵重要性圖 (.png)...",
        # Desktop Dialogs & Alerts
        "dlg_open_title": "開啟 Excel 或 CSV 資料表",
        "dlg_open_filter": "資料表 (*.xlsx *.xls *.csv);;Excel 檔案 (*.xlsx *.xls);;CSV 檔案 (*.csv)",
        "dlg_err_read_file_title": "讀取檔案錯誤",
        "dlg_err_read_file_body": "無法載入檔案：\n{err}",
        "dlg_err_read_sheet_title": "讀取工作表錯誤",
        "dlg_save_template_title": "儲存範例 Excel 範本",
        "dlg_excel_filter": "Excel 活頁簿 (*.xlsx)",
        "dlg_template_saved_title": "範本已儲存",
        "dlg_template_saved_body": "範例 Excel 範本已儲存至：\n{path}",
        "dlg_save_failed_title": "儲存失敗",
        "dlg_no_features_title": "未選擇特徵欄位",
        "dlg_no_features_body": "請至少勾選一個數值特徵欄位。",
        "dlg_no_models_title": "未選擇模型",
        "dlg_no_models_body": "請至少勾選一種機器學習模型。",
        "dlg_analysis_failed_title": "分析失敗",
        "dlg_export_title": "儲存格式化 Excel 分析報告",
        "dlg_export_ok_title": "Excel 報告匯出成功",
        "dlg_export_ok_body": "包含 4 個工作表的格式化 Excel 報告已儲存至：\n{path}",
        "dlg_export_fail_title": "匯出失敗",
        "dlg_save_chart_title": "將圖表儲存為 PNG",
        "dlg_png_filter": "PNG 圖片 (*.png)",
        "dlg_save_chart_fail_title": "儲存圖表失敗",
        # Desktop Log Messages
        "log_loaded_file": "已載入「{name}」（{rows:,} 筆資料列，{cols} 個欄位）。",
        "log_switched_sheet": "已切換至 Excel 工作表「{sheet}」（{rows:,} 筆資料列）。",
        "log_loaded_demo": "已載入內建 240 筆範例資料表。",
        "log_saved_template": "已將範例 Excel 範本儲存至：{path}",
        "log_start_analysis": (
            "開始分析：目標欄位='{target}'，特徵數={n_feat}，模型數={n_mod}，"
            "模式='{mode}'，交叉驗證={splits}×{repeats}，SMOTE={smote}"
        ),
        "log_all_finished": "所有模型分析皆已順利完成。",
        "log_error": "錯誤：{err}",
        "log_exported_excel": "已匯出 Excel 報告至：{path}",
        "log_saved_chart": "已儲存圖表至：{path}",
        # Charts
        "chart_comp_title": "9 種機器學習模型效能比較",
        "chart_comp_title_short": "9 模型效能比較",
        "chart_ylabel_score": "分數 (%)",
        "chart_legend_tune_val": "調校驗證集 CV 準確率 (%)",
        "chart_legend_whole_acc": "全資料集 CV 準確率 (%)",
        "chart_legend_whole_auc": "全資料集 CV AUC (%)",
        "chart_fi_title": "前 {n} 項最重要特徵（跨模型平均）",
        "chart_fi_title_short": "前 {n} 項最重要特徵（跨模型平均）",
        "chart_fi_xlabel": "平均正規化重要性 (%)",
        # Streamlit Web App (Local & Cloud)
        "st_sidebar_upload": "1. 上傳資料表",
        "st_uploader_label": "上傳 Excel 或 CSV 檔案",
        "st_uploader_help": "支援 .xlsx、.xls 與 .csv 格式。",
        "st_example_none": "（無 — 使用上傳檔案）",
        "st_example_label": "或載入範例檔案",
        "st_example_help": "選擇範例資料集。",
        "st_excel_sheet": "Excel 工作表",
        "st_select_excel_sheet": "選擇要分析的 Excel 工作表",
        "st_sidebar_settings_num": "2. 分析設定",
        "st_sidebar_settings": "分析設定",
        "st_autorun_local": "載入檔案後立即自動執行",
        "st_autorun_local_help": "上傳 Excel/CSV 資料表後立即自動執行 9 模型分析流程。",
        "st_autorun_web": "上傳檔案後立即自動執行",
        "st_autorun_web_help": "上傳資料表後自動執行所有已選擇的模型。",
        "st_min_samples": "每類最少樣本數",
        "st_min_samples_help": "樣本數低於此門檻的類別將於資料切分前自動移除。",
        "st_min_samples_help_web": "樣本數低於此門檻的類別將於建模前自動篩除。",
        "st_missing_feature": "特徵遺漏值處理方式",
        "st_missing_numeric": "數值遺漏值處理方式",
        "st_test_size": "保留測試集比例",
        "st_use_smote": "對訓練集套用 SMOTE 過採樣",
        "st_use_smote_help": "僅於訓練集切分內平衡各類別樣本數，避免資料洩漏。",
        "st_tuning_subheader": "超參數調校與交叉驗證",
        "st_tuning_subheader_web": "超參數調校與交叉驗證",
        "st_tuning_mode": "調校模式",
        "st_tuning_search": "超參數搜尋策略",
        "st_tuning_help_local": "快速模式會針對大型網格隨機搜尋 N 組參數（小型網格仍執行完整搜尋）；完整模式則測試所有參數組合。",
        "st_tuning_help_web": "網頁工作階段建議使用快速模式；完整模式會測試每一組參數組合。",
        "st_tuning_cv": "調校 CV 折數",
        "st_tuning_folds": "調校折數",
        "st_eval_cv_folds": "評估 CV 折數",
        "st_max_tuning_trials": "最大調校次數",
        "st_max_trials": "最大嘗試次數",
        "st_eval_cv_repeats": "評估 CV 重複次數",
        "st_eval_repeats": "評估重複次數",
        "st_random_seed": "隨機種子",
        "st_need_template": "需要快速範例範本嗎？",
        "st_download_template": "📄 下載範例 Excel 範本",
        "st_step1_upload": "1. 上傳您的資料表",
        "st_drag_drop_label": "將 Excel (.xlsx, .xls) 或 CSV (.csv) 檔案拖曳至此處",
        "st_try_sample": "✨ 試用範例資料表",
        "st_clear_sample": "清除範例資料",
        "st_err_read_upload": "無法讀取上傳的檔案：{err}",
        "st_info_upload_local": (
            "👈 請於左側欄上傳 **Excel (.xlsx / .xls)** 或 **CSV** 資料表以開始分析。"
        ),
        "st_info_upload_web": (
            "請於上方上傳 **Excel** 或 **CSV** 檔案 — 或點擊 **✨ 試用範例資料表** 立即體驗。"
        ),
        "st_exp_models_local": "內含 9 種機器學習模型",
        "st_exp_models_web": "檢視內含的 9 種機器學習模型",
        "st_col_source": "來源",
        "st_col_description": "模型說明",
        "st_dataset_preview": "資料集預覽 — `{name}`",
        "st_step2_config": "2. 設定欄位與模型 — `{name}`",
        "st_sheet_suffix": "（工作表：`{sheet}`）",
        "st_metric_rows": "資料列數",
        "st_metric_cols": "欄位數",
        "st_metric_missing": "遺漏儲存格",
        "st_preview_10": "預覽前 10 筆資料",
        "st_target_col_local": "目標欄位（分類標籤）",
        "st_target_col_web": "目標欄位（類別標籤）",
        "st_features_local": "數值特徵欄位（偵測到 {n} 個數值欄位）",
        "st_features_web": "數值特徵欄位（偵測到 {n} 個欄位）",
        "st_large_warn_local": (
            "偵測到大型資料集（**{rows:,} 筆資料列**）。對全部資料執行 9 種調校模型與 "
            "{splits}×{repeats} 交叉驗證可能需要較長時間。建議可於下方啟用分層抽樣上限以加速執行。"
        ),
        "st_large_warn_web": (
            "偵測到大型資料表（**{rows:,} 筆資料列**）。於網頁伺服器執行時，建議啟用分層抽樣上限，"
            "以確保 9 種調校模型順利完成且不逾時。"
        ),
        "st_cap_cb_local": "啟用分層抽樣上限（>10,000 筆資料時建議勾選以加速執行）",
        "st_cap_cb_web": "啟用分層抽樣上限（>5,000 筆資料時建議勾選）",
        "st_max_rows": "最大資料列數（分層抽樣）",
        "st_class_caption": (
            "目標欄位 `{target}`：共 **{total}** 個類別 → "
            "有 **{valid}** 個類別達 ≥ {min_s} 筆樣本（約保留 {kept:,} 筆資料列）。"
        ),
        "st_select_models_local": "選擇機器學習模型（預設全選 9 種）",
        "st_select_models_web": "機器學習模型（預設全選 9 種）",
        "st_btn_run": "🚀 開始執行 9 模型機器學習分析",
        "st_err_no_features": "請至少選擇一個數值特徵欄位。",
        "st_err_no_models": "請至少選擇一種模型。",
        "st_err_few_classes_local": (
            "目標欄位「{target}」中達 ≥ {min_s} 筆樣本的類別少於 2 類。"
            "請調低「每類最少樣本數」或改選其他目標欄位。"
        ),
        "st_err_few_classes_web": (
            "目標欄位「{target}」中達 ≥ {min_s} 筆樣本的類別少於 2 類。"
            "請於側邊欄調低「每類最少樣本數」或改選其他目標欄位。"
        ),
        "st_progress_preparing": "正在準備資料集...",
        "st_progress_done_local": "✅ 所有模型皆已完成！",
        "st_progress_done_web": "✅ 分析完成！",
        "st_err_analysis_failed": "分析失敗：{err}",
        "st_header_results_local": "📊 分析結果",
        "st_header_results_web": "3. 分析結果與 Excel 下載",
        "st_btn_download_excel": "⬇️ 下載完整 Excel 分析結果報表 (.xlsx)",
        "st_tab_summary_local": "📋 分析結果總表",
        "st_tab_summary_web": "📋 分析結果總覽",
        "st_tab_chart_local": "📈 模型效能比較",
        "st_tab_chart_web": "📈 效能比較圖",
        "st_tab_hp": "⚙️ 最佳超參數",
        "st_tab_fi_local": "🔍 特徵重要性與資料集資訊",
        "st_tab_fi_web": "🔍 特徵重要性與類別分布",
        "st_summary_caption": (
            "所有數值均為四捨五入至小數點後兩位的百分比（例如 `20.45`），包含訓練集超參數調校的訓練／驗證 CV 結果、"
            "保留測試集指標，以及最終全資料集重複分層 K 折交叉驗證的準確率與 ROC-AUC。"
        ),
        "st_no_chart_data": "目前沒有可繪製的成功模型結果。",
        "st_btn_download_comp_png": "🖼️ 下載效能比較圖 (.png)",
        "st_btn_download_fi_png": "🖼️ 下載特徵重要性圖 (.png)",
        "st_hp_header": "訓練過程中找到的最佳超參數",
        "st_hp_per_model_local": "各模型參數摘要",
        "st_hp_per_model_web": "各模型詳細資訊",
        "st_best_hp_bold": "**最佳超參數：** `{params}`",
        "st_method_bold": "**方法說明：** {method}",
        "st_fi_table_local": "特徵重要性表 (%)",
        "st_fi_table_web": "正規化特徵重要性表 (%)",
        "st_class_dist_header": "類別樣本分布（SMOTE 前後）",
        # Progress message localization
        "prog_tuning": "正在進行 {model} 的超參數調校與交叉驗證...",
        "prog_done_metrics": "已完成 {model} — 全資料集 CV 準確率：{acc}%，AUC：{auc}%",
        "prog_done_status": "已完成 {model}（{status}）",
        # Excel Report Strings
        "xl_wb_title": "AutoAI 九大機器學習模型分析結果",
        "xl_sheet_summary": "模型分析總覽",
        "xl_sheet_hp": "最佳超參數",
        "xl_sheet_fi": "特徵重要性",
        "xl_sheet_cfg": "資料集與設定",
        "xl_sum_title": "AutoAI 九大機器學習模型分析結果",
        "xl_sum_subtitle": (
            "資料來源：{source} | 目標欄位：{target} | 樣本數：{samples} | 類別數：{classes} "
            "| 特徵數：{features} | 交叉驗證：{splits} 折 × {repeats} 次重複 | SMOTE：{smote} | 產生時間：{ts}"
        ),
        "xl_sum_note": (
            "備註：所有準確率、AUC、標準差 (SD) 與過度擬合差距均為四捨五入至小數點後兩位的百分比（例如 20.45）。"
            "綠色標記列代表全資料集 CV 準確率最高的模型。"
        ),
        "xl_hp_title": "訓練過程中找到的最佳超參數",
        "xl_hp_subtitle": "調校模式：{mode} | 調校 CV 折數：{cv}",
        "xl_fi_title": "各模型正規化特徵重要性 (%)",
        "xl_fi_subtitle": "各模型的特徵重要性皆已正規化使總和為 100.00%（依平均重要性由高至低排序）。",
        "xl_cfg_title": "資料集摘要與分析設定",
        "xl_cfg_class_dist": "類別樣本分布",
        "xl_cfg_creator": "工具開發者",
        "xl_cfg_copyright": "版權與授權",
        "xl_cfg_citation": "方法來源與引用文獻",
        "xl_cfg_source": "來源檔案",
        "xl_cfg_timestamp": "報告產生時間",
        "xl_cfg_target": "目標欄位",
        "xl_cfg_orig_rows": "原始資料列數",
        "xl_cfg_after_missing": "遺漏值處理後列數",
        "xl_cfg_after_class": "稀有類別篩選後列數",
        "xl_cfg_subsampled": "是否套用分層抽樣",
        "xl_cfg_min_samples": "每類最少樣本數門檻",
        "xl_cfg_n_classes": "有效類別數",
        "xl_cfg_removed_classes": "移除之稀有類別數",
        "xl_cfg_n_features": "特徵欄位數",
        "xl_cfg_feature_cols": "特徵欄位清單",
        "xl_cfg_split_ratio": "訓練集／測試集切分比例",
        "xl_cfg_train_before": "訓練集樣本數（SMOTE 前）",
        "xl_cfg_train_after": "訓練集樣本數（SMOTE 後）",
        "xl_cfg_holdout": "保留測試集樣本數",
        "xl_cfg_smote_status": "SMOTE 狀態",
        "xl_cfg_tuning_mode": "超參數調校模式",
        "xl_cfg_tuning_cv": "調校 CV 折數",
        "xl_cfg_eval_cv": "評估交叉驗證策略",
        "xl_cfg_random_state": "隨機種子",
        "xl_yes": "是",
        "xl_no": "否",
        "xl_default_source": "上傳的資料表",
        # CLI strings
        "cli_loaded": "已載入：{name}（{rows:,} 筆資料列，{cols} 個欄位）",
        "cli_config": "目標欄位：{target} | 特徵數：{n_feat} | 模型數：{n_mod}",
        "cli_summary_banner": "分析結果摘要（小數點後兩位）",
        "cli_saved_excel": "Excel 報告已儲存至：{path}",
    },
}


def normalize_lang(lang: Optional[str]) -> str:
    if lang in SUPPORTED_LANGUAGES:
        return lang
    return DEFAULT_LANGUAGE


def t(key: str, lang: str = DEFAULT_LANGUAGE, **kwargs) -> str:
    """Translate a key into the requested language with optional format arguments."""
    code = normalize_lang(lang)
    table = TRANSLATIONS.get(code, TRANSLATIONS[DEFAULT_LANGUAGE])
    template = table.get(key, TRANSLATIONS[DEFAULT_LANGUAGE].get(key, key))
    if kwargs:
        try:
            return template.format(**kwargs)
        except Exception:
            return template
    return template


def model_display_name(model_name: str, lang: str = DEFAULT_LANGUAGE) -> str:
    code = normalize_lang(lang)
    return MODEL_DISPLAY_NAMES.get(code, {}).get(model_name, model_name)


def model_chart_label(model_name: str, lang: str = DEFAULT_LANGUAGE) -> str:
    code = normalize_lang(lang)
    return MODEL_CHART_SHORT_NAMES.get(code, {}).get(model_name, model_name)


def model_description(model_name: str, lang: str = DEFAULT_LANGUAGE) -> str:
    code = normalize_lang(lang)
    return MODEL_DESCRIPTIONS_I18N.get(code, {}).get(
        model_name, MODEL_DESCRIPTIONS_I18N["en"].get(model_name, "")
    )


def model_origin(model_name: str, lang: str = DEFAULT_LANGUAGE) -> str:
    code = normalize_lang(lang)
    return MODEL_ORIGINS_I18N.get(code, {}).get(
        model_name, MODEL_ORIGINS_I18N["en"].get(model_name, "")
    )


def status_label(status: str, lang: str = DEFAULT_LANGUAGE) -> str:
    code = normalize_lang(lang)
    return STATUS_LABELS.get(code, {}).get(status, status)


def translate_column_name(col_name: str, lang: str = DEFAULT_LANGUAGE) -> str:
    code = normalize_lang(lang)
    if code == "en":
        return col_name
    col_map = COLUMN_LABELS.get(code, {})
    if col_name in col_map:
        return col_map[col_name]
    # Handle dynamic feature-importance columns like "Random Forest (%)"
    if col_name.endswith(" (%)"):
        base = col_name[:-4]
        if base in MODEL_CHART_SHORT_NAMES.get(code, {}):
            return f"{MODEL_CHART_SHORT_NAMES[code][base]} (%)"
    return col_name


def localize_smote_note(note: Optional[str], lang: str = DEFAULT_LANGUAGE) -> str:
    if not note:
        return ""
    code = normalize_lang(lang)
    if code == "en":
        return str(note)
    text = str(note)
    if text in {"Disabled", "Disabled by user"}:
        return "已停用（使用者設定）"
    m = re.match(r"^Applied \(k_neighbors=(\d+)\)$", text)
    if m:
        return f"已套用 (k_neighbors={m.group(1)})"
    if "minimum training class size < 2" in text or "min train class size < 2" in text:
        return "已略過（訓練集最小類別樣本數 < 2）"
    if text.startswith("Skipped"):
        return text.replace("Skipped due to error:", "因錯誤略過：").replace("Skipped", "已略過")
    return text


def localize_tuning_mode_value(mode: Optional[str], lang: str = DEFAULT_LANGUAGE) -> str:
    code = normalize_lang(lang)
    if code == "en":
        return str(mode or "")
    if mode == "fast":
        return "快速模式 (RandomizedSearchCV)"
    if mode == "thorough":
        return "完整模式 (GridSearchCV)"
    return str(mode or "")


def localize_progress_message(model_name: str, raw_msg: str, lang: str = DEFAULT_LANGUAGE) -> str:
    """Localize progress messages emitted by ml_engine.run_ml_analysis."""
    code = normalize_lang(lang)
    if code == "en":
        return raw_msg
    disp_model = model_display_name(model_name, code)
    if raw_msg.startswith("Tuning & cross-validating"):
        return t("prog_tuning", code, model=disp_model)
    m = re.search(r"Whole CV Acc:\s*([0-9.]+)%,\s*AUC:\s*([0-9.]+)%", raw_msg)
    if m:
        return t("prog_done_metrics", code, model=disp_model, acc=m.group(1), auc=m.group(2))
    m_status = re.search(r"\((OK|ERROR)\)$", raw_msg)
    if m_status:
        return t(
            "prog_done_status",
            code,
            model=disp_model,
            status=status_label(m_status.group(1), code),
        )
    return raw_msg


def localize_dataframe(df: pd.DataFrame, lang: str = DEFAULT_LANGUAGE) -> pd.DataFrame:
    """Return a display copy of a result DataFrame with localized headers, model names, and statuses."""
    code = normalize_lang(lang)
    out = df.copy()
    if code == "en":
        return out

    if "Model" in out.columns:
        out["Model"] = out["Model"].apply(lambda v: model_display_name(str(v), code) if pd.notna(v) else v)
    if "Status" in out.columns:
        out["Status"] = out["Status"].apply(lambda v: status_label(str(v), code) if pd.notna(v) else v)
    if "Hyperparameter" in out.columns:
        out["Hyperparameter"] = out["Hyperparameter"].apply(
            lambda v: "錯誤" if str(v) == "ERROR" else v
        )
    if "Search Space" in out.columns:
        out["Search Space"] = out["Search Space"].apply(
            lambda v: "早停法 (Early Stopping)" if str(v) == "Early Stopping" else v
        )

    rename_map = {c: translate_column_name(str(c), code) for c in out.columns}
    return out.rename(columns=rename_map)


def display_width(text: str) -> int:
    """Estimate character width accounting for wide East Asian (CJK) glyphs."""
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1
    return width


def configure_matplotlib_fonts(lang: str = DEFAULT_LANGUAGE) -> None:
    """Configure Matplotlib font fallback list so Traditional Chinese renders cleanly without tofu boxes."""
    import matplotlib

    if normalize_lang(lang) == "zh_TW":
        cjk_fonts: List[str] = [
            "PingFang TC",
            "Heiti TC",
            "Microsoft JhengHei",
            "Noto Sans CJK TC",
            "Noto Sans TC",
            "STHeiti",
            "Songti TC",
            "PMingLiU",
            "Arial Unicode MS",
            "DejaVu Sans",
        ]
        existing = list(matplotlib.rcParams.get("font.sans-serif", []))
        merged = cjk_fonts + [f for f in existing if f not in cjk_fonts]
        matplotlib.rcParams["font.sans-serif"] = merged
        matplotlib.rcParams["font.family"] = "sans-serif"
    else:
        matplotlib.rcParams["font.sans-serif"] = [
            "DejaVu Sans",
            "Arial",
            "Helvetica",
            "PingFang TC",
            "Microsoft JhengHei",
        ]
    matplotlib.rcParams["axes.unicode_minus"] = False
