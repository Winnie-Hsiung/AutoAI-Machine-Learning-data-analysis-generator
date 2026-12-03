"""
AutoAI 9-Model Machine Learning Analysis Generator — Standalone Native Desktop App.

Runs in its own independent native desktop window (PySide6 / Qt 6) with zero
browser dependency. Supports drag-and-drop or native file open for Excel
(.xlsx / .xls) and CSV datasheets, multi-sheet Excel selection, background
9-model hyperparameter tuning & Repeated Stratified K-Fold cross-validation,
embedded Matplotlib charts, hyperparameter tables, native Save-As Excel
report export (all values formatted to 2 decimal places, e.g., 20.45), and
bilingual English / Traditional Chinese (Taiwan) UI switching.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# Force Matplotlib to use PySide6 (prevents PyQt6/PySide6 conflict when both are installed)
os.environ["QT_API"] = "pyside6"

from PySide6.QtCore import QSettings, Qt, QThread, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont, QIcon, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import matplotlib

matplotlib.use("QtAgg")

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from excel_exporter import save_excel_report
from i18n import (
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGES,
    configure_matplotlib_fonts,
    localize_dataframe,
    localize_progress_message,
    model_chart_label,
    model_display_name,
    normalize_lang,
    t,
    translate_column_name,
)
from ml_engine import (
    ALL_9_MODELS,
    AnalysisConfig,
    AnalysisOutput,
    detect_default_columns,
    run_ml_analysis,
)

# Built-in demo dataset generator fallback
try:
    from ml_engine import create_sample_dataset
except ImportError:
    from sklearn.datasets import make_classification

    def create_sample_dataset(n_samples: int = 240, random_state: int = 42) -> pd.DataFrame:
        feature_names = [
            "Length",
            "Hydrophobic_Ratio",
            "Polar_Ratio",
            "Molecular_Weight",
            "Isoelectric_Point",
            "Net_Charge_pH7",
            "Instability_Index",
            "Aliphatic_Index",
            "GRAVY",
            "Shannon_Entropy",
        ]
        X, y = make_classification(
            n_samples=n_samples,
            n_features=len(feature_names),
            n_informative=7,
            n_redundant=2,
            n_classes=3,
            weights=[0.45, 0.35, 0.20],
            class_sep=1.25,
            random_state=random_state,
        )
        df = pd.DataFrame(np.round(X, 4), columns=feature_names)
        df["Length"] = np.round(np.abs(df["Length"] * 60 + 280), 1)
        df["Molecular_Weight"] = np.round(np.abs(df["Molecular_Weight"] * 6500 + 32000), 2)
        df["Isoelectric_Point"] = np.round(np.clip(df["Isoelectric_Point"] * 1.4 + 6.8, 3.0, 12.0), 2)
        df["Aliphatic_Index"] = np.round(np.clip(df["Aliphatic_Index"] * 12 + 80, 30, 140), 2)
        df["Shannon_Entropy"] = np.round(np.clip(df["Shannon_Entropy"] * 0.3 + 3.8, 1.5, 4.3), 3)
        label_map = {0: "Group_A", 1: "Group_B", 2: "Group_C"}
        df.insert(0, "Sample_ID", [f"SMP_{i + 1:04d}" for i in range(n_samples)])
        df.insert(1, "Group", [label_map[int(v)] for v in y])
        return df


APP_STYLESHEET = """
QMainWindow, QWidget#centralWidget, QWidget#sidebarContainer, QWidget#workspacePanel {
    background-color: #F4F7FB;
}
QScrollArea {
    background-color: #F4F7FB;
    border: none;
}
QSplitter::handle {
    background-color: #DCE4F0;
}
QWidget {
    font-family: "PingFang TC", "Microsoft JhengHei", "Noto Sans TC", "Helvetica Neue", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    color: #1A202C;
}
QFrame#sectionCard {
    background-color: #FFFFFF;
    border: 1px solid #DCE4F0;
    border-radius: 8px;
}
QLabel#sectionTitle {
    color: #1B365D;
    font-size: 13.5px;
    font-weight: 700;
    background-color: transparent;
    border: none;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 6px;
    margin-bottom: 2px;
}
QFrame#sectionCard QLabel {
    background-color: transparent;
}
QFrame#sectionCard QCheckBox {
    background-color: transparent;
    color: #1A202C;
    spacing: 6px;
}
QPushButton {
    background-color: #EDF2F7;
    border: 1px solid #CBD5E0;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
    color: #1A202C;
}
QPushButton#smallBtn {
    padding: 2px 8px;
    font-size: 12px;
    border-radius: 5px;
}
QPushButton:hover {
    background-color: #E2E8F0;
}
QPushButton:disabled {
    color: #A0AEC0;
    background-color: #F7FAFC;
}
QPushButton#primaryBtn {
    background-color: #1B365D;
    color: #FFFFFF;
    border: none;
    padding: 9px 18px;
    font-size: 13.5px;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: #264A7F;
}
QPushButton#primaryBtn:disabled {
    background-color: #94A3B8;
    color: #E2E8F0;
}
QPushButton#exportBtn {
    background-color: #2F855A;
    color: #FFFFFF;
    border: none;
    padding: 9px 18px;
    font-size: 13.5px;
    font-weight: 600;
}
QPushButton#exportBtn:hover {
    background-color: #276749;
}
QPushButton#exportBtn:disabled {
    background-color: #A7C7B7;
    color: #F0FFF4;
}
QFrame#kpiCard {
    background-color: #FFFFFF;
    border: 1px solid #DCE4F0;
    border-radius: 8px;
    padding: 8px 12px;
}
QProgressBar {
    border: 1px solid #CBD5E0;
    border-radius: 6px;
    background-color: #FFFFFF;
    text-align: center;
    height: 22px;
    font-weight: 600;
}
QProgressBar::chunk {
    background-color: #2B6CB0;
    border-radius: 5px;
}
QTableWidget {
    background-color: #FFFFFF;
    border: 1px solid #DCE4F0;
    border-radius: 6px;
    gridline-color: #E2E8F0;
    alternate-background-color: #F8FAFC;
}
QHeaderView::section {
    background-color: #1B365D;
    color: #FFFFFF;
    font-weight: 600;
    padding: 6px 8px;
    border: 1px solid #2D4A77;
}
QTabWidget::pane {
    border: 1px solid #DCE4F0;
    border-radius: 6px;
    background: #FFFFFF;
}
QTabBar::tab {
    background: #E2E8F0;
    color: #334155;
    padding: 8px 16px;
    margin-right: 3px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #FFFFFF;
    color: #1B365D;
    border: 1px solid #DCE4F0;
    border-bottom: none;
}
QListWidget {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E0;
    border-radius: 5px;
}
QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    color: #1A202C;
    border: 1px solid #CBD5E0;
    border-radius: 5px;
    padding: 4px 8px;
}
QComboBox QAbstractItemView {
    background-color: #FFFFFF;
    color: #1A202C;
    selection-background-color: #1B365D;
    selection-color: #FFFFFF;
    border: 1px solid #CBD5E0;
    outline: 0;
}
QFrame#headerBanner {
    background-color: #1B365D;
    border-radius: 8px;
}
QComboBox#langCombo {
    background-color: #FFFFFF;
    color: #1A202C;
    border: 1px solid #93C5FD;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 13px;
    font-weight: 600;
    min-width: 170px;
    min-height: 24px;
}
QComboBox#langCombo QAbstractItemView {
    background-color: #FFFFFF;
    color: #1A202C;
    selection-background-color: #1B365D;
    selection-color: #FFFFFF;
    border: 1px solid #93C5FD;
}
"""


class AnalysisWorker(QThread):
    """Runs the 9-model ML pipeline off the UI thread so the desktop window stays responsive."""

    progress = Signal(int, int, str, str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, df: pd.DataFrame, config: AnalysisConfig):
        super().__init__()
        self.df = df
        self.config = config

    def run(self) -> None:
        try:
            def _cb(done: int, total: int, model_name: str, msg: str) -> None:
                self.progress.emit(done, total, model_name, msg)

            output = run_ml_analysis(self.df, self.config, progress_callback=_cb)
            self.finished_ok.emit(output)
        except Exception as exc:
            self.failed.emit(str(exc))


class SectionCard(QFrame):
    """Clean white card with an integrated header title aligned inside the card border."""

    def __init__(self, use_form: bool = False):
        super().__init__()
        self.setObjectName("sectionCard")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 12)
        outer.setSpacing(8)

        self.title_lbl = QLabel()
        self.title_lbl.setObjectName("sectionTitle")
        self.title_lbl.setWordWrap(True)
        outer.addWidget(self.title_lbl)

        if use_form:
            self.body_layout = QFormLayout()
            self.body_layout.setContentsMargins(0, 2, 0, 0)
            self.body_layout.setHorizontalSpacing(10)
            self.body_layout.setVerticalSpacing(7)
            self.body_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        else:
            self.body_layout = QVBoxLayout()
            self.body_layout.setContentsMargins(0, 2, 0, 0)
            self.body_layout.setSpacing(6)
        outer.addLayout(self.body_layout)

    def setTitle(self, text: str) -> None:
        self.title_lbl.setText(text)


class KpiCard(QFrame):
    def __init__(self, title: str, initial_value: str = "—"):
        super().__init__()
        self.setObjectName("kpiCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(2)

        self.title_lbl = QLabel(title)
        self.title_lbl.setStyleSheet("color: #64748B; font-size: 11.5px; font-weight: 600;")
        self.value_lbl = QLabel(initial_value)
        self.value_lbl.setStyleSheet("color: #1B365D; font-size: 18px; font-weight: 700;")
        self.value_lbl.setWordWrap(True)

        layout.addWidget(self.title_lbl)
        layout.addWidget(self.value_lbl)

    def set_title(self, text: str) -> None:
        self.title_lbl.setText(text)

    def set_value(self, text: str) -> None:
        self.value_lbl.setText(text)


class AutoAIMLDesktopWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.lang: str = DEFAULT_LANGUAGE
        configure_matplotlib_fonts(self.lang)

        self.resize(1380, 880)
        self.setAcceptDrops(True)

        self.current_df: Optional[pd.DataFrame] = None
        self.current_path: Optional[Path] = None
        self.current_source_name: str = ""
        self.current_output: Optional[AnalysisOutput] = None
        self.worker: Optional[AnalysisWorker] = None
        self.model_checkboxes: Dict[str, QCheckBox] = {}
        self.all_numeric_cols: List[str] = []
        self.default_feature_cols: List[str] = []
        self._status_state: str = "ready"

        self._build_ui()
        self._apply_language()

    def _t(self, key: str, **kwargs) -> str:
        return t(key, self.lang, **kwargs)

    # =========================================================================
    # UI CONSTRUCTION
    # =========================================================================
    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(8)

        # Header banner
        header = QFrame()
        header.setObjectName("headerBanner")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(16, 12, 16, 12)
        title_box = QVBoxLayout()
        self.title_lbl = QLabel()
        self.title_lbl.setStyleSheet("color: #FFFFFF; font-size: 17px; font-weight: 700; background: transparent;")
        self.sub_lbl = QLabel()
        self.sub_lbl.setWordWrap(True)
        self.sub_lbl.setStyleSheet("color: #CBD5E0; font-size: 12px; background: transparent;")
        self.credit_lbl = QLabel()
        self.credit_lbl.setStyleSheet("color: #93C5FD; font-size: 11px; font-weight: 500; background: transparent;")
        title_box.addWidget(self.title_lbl)
        title_box.addWidget(self.sub_lbl)
        title_box.addWidget(self.credit_lbl)
        h_layout.addLayout(title_box, 1)

        # Language switcher (top-right of header banner)
        lang_box = QVBoxLayout()
        lang_box.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lang_row = QHBoxLayout()
        lang_row.setSpacing(8)
        self.lang_icon_lbl = QLabel("🌐 Language / 語言:")
        self.lang_icon_lbl.setStyleSheet("color: #FFFFFF; font-size: 12.5px; font-weight: 600; background: transparent;")
        self.lang_combo = QComboBox()
        self.lang_combo.setObjectName("langCombo")
        self.lang_combo.setMinimumSize(180, 30)
        pal = self.lang_combo.palette()
        pal.setColor(QPalette.ColorRole.Button, QColor("#FFFFFF"))
        pal.setColor(QPalette.ColorRole.ButtonText, QColor("#1A202C"))
        pal.setColor(QPalette.ColorRole.Base, QColor("#FFFFFF"))
        pal.setColor(QPalette.ColorRole.Text, QColor("#1A202C"))
        pal.setColor(QPalette.ColorRole.Highlight, QColor("#1B365D"))
        pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
        self.lang_combo.setPalette(pal)
        self.lang_combo.view().setPalette(pal)
        for code, display in SUPPORTED_LANGUAGES.items():
            self.lang_combo.addItem(display, code)
        idx = self.lang_combo.findData(self.lang)
        if idx >= 0:
            self.lang_combo.setCurrentIndex(idx)
        self.lang_combo.currentIndexChanged.connect(self._on_language_changed)
        lang_row.addWidget(self.lang_icon_lbl)
        lang_row.addWidget(self.lang_combo)
        lang_box.addLayout(lang_row)
        h_layout.addLayout(lang_box)

        root_layout.addWidget(header)

        # Main splitter: Left sidebar | Right results dashboard
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_sidebar())
        splitter.addWidget(self._build_main_workspace())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([400, 980])
        root_layout.addWidget(splitter, stretch=1)

        # Method citation & footer copyright bar
        self.citation_lbl = QLabel()
        self.citation_lbl.setWordWrap(True)
        self.citation_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.citation_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.citation_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.citation_lbl.setStyleSheet(
            "color: #334155; font-size: 11px; background-color: #EDF2F7; "
            "border: 1px solid #DCE4F0; border-radius: 6px; padding: 5px 10px;"
        )
        root_layout.addWidget(self.citation_lbl)

        self.footer_lbl = QLabel()
        self.footer_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.footer_lbl.setStyleSheet("color: #64748B; font-size: 11px; padding-top: 2px; background: transparent;")
        root_layout.addWidget(self.footer_lbl)

    def _build_sidebar(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumWidth(365)
        scroll.setMaximumWidth(490)

        container = QWidget()
        container.setObjectName("sidebarContainer")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(2, 2, 8, 10)
        layout.setSpacing(10)

        # 1. File Loader Card
        self.file_grp = SectionCard()
        fg_layout = self.file_grp.body_layout

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.open_btn = QPushButton()
        self.open_btn.clicked.connect(self._on_open_file)
        self.demo_btn = QPushButton()
        self.demo_btn.clicked.connect(self._on_load_demo)
        btn_row.addWidget(self.open_btn, 2)
        btn_row.addWidget(self.demo_btn, 1)
        fg_layout.addLayout(btn_row)

        self.template_btn = QPushButton()
        self.template_btn.clicked.connect(self._on_save_template)
        fg_layout.addWidget(self.template_btn)

        self.file_info_lbl = QLabel()
        self.file_info_lbl.setWordWrap(True)
        self.file_info_lbl.setStyleSheet("color: #475569; font-size: 11.5px; font-weight: 400;")
        fg_layout.addWidget(self.file_info_lbl)

        sheet_row = QHBoxLayout()
        sheet_row.setSpacing(6)
        self.sheet_lbl = QLabel()
        self.sheet_combo = QComboBox()
        self.sheet_combo.setEnabled(False)
        self.sheet_combo.currentTextChanged.connect(self._on_sheet_changed)
        sheet_row.addWidget(self.sheet_lbl)
        sheet_row.addWidget(self.sheet_combo, 1)
        fg_layout.addLayout(sheet_row)

        layout.addWidget(self.file_grp)

        # 2. Target & Features Card
        self.col_grp = SectionCard()
        cg_layout = self.col_grp.body_layout

        t_row = QHBoxLayout()
        t_row.setSpacing(6)
        self.target_lbl = QLabel()
        t_row.addWidget(self.target_lbl)
        self.target_combo = QComboBox()
        self.target_combo.currentTextChanged.connect(self._on_target_changed)
        t_row.addWidget(self.target_combo, 1)
        cg_layout.addLayout(t_row)

        self.class_summary_lbl = QLabel()
        self.class_summary_lbl.setWordWrap(True)
        self.class_summary_lbl.setStyleSheet("color: #475569; font-size: 11.5px; font-weight: 400;")
        cg_layout.addWidget(self.class_summary_lbl)

        feat_header = QHBoxLayout()
        feat_header.setSpacing(4)
        self.feat_lbl = QLabel()
        feat_header.addWidget(self.feat_lbl)
        self.btn_f_all = QPushButton()
        self.btn_f_all.setObjectName("smallBtn")
        self.btn_f_all.setFixedHeight(24)
        self.btn_f_all.clicked.connect(lambda: self._set_all_features(True))
        self.btn_f_def = QPushButton()
        self.btn_f_def.setObjectName("smallBtn")
        self.btn_f_def.setFixedHeight(24)
        self.btn_f_def.clicked.connect(self._select_default_features)
        self.btn_f_none = QPushButton()
        self.btn_f_none.setObjectName("smallBtn")
        self.btn_f_none.setFixedHeight(24)
        self.btn_f_none.clicked.connect(lambda: self._set_all_features(False))
        feat_header.addStretch()
        feat_header.addWidget(self.btn_f_all)
        feat_header.addWidget(self.btn_f_def)
        feat_header.addWidget(self.btn_f_none)
        cg_layout.addLayout(feat_header)

        self.feature_list = QListWidget()
        self.feature_list.setMinimumHeight(135)
        self.feature_list.setMaximumHeight(185)
        cg_layout.addWidget(self.feature_list)

        layout.addWidget(self.col_grp)

        # 3. 9 Machine Learning Models Card
        self.mod_grp = SectionCard()
        mg_layout = self.mod_grp.body_layout
        mg_layout.setSpacing(5)

        m_btns = QHBoxLayout()
        m_btns.setSpacing(6)
        self.btn_m_all = QPushButton()
        self.btn_m_all.setObjectName("smallBtn")
        self.btn_m_all.setFixedHeight(24)
        self.btn_m_all.clicked.connect(lambda: self._set_all_models(True))
        self.btn_m_none = QPushButton()
        self.btn_m_none.setObjectName("smallBtn")
        self.btn_m_none.setFixedHeight(24)
        self.btn_m_none.clicked.connect(lambda: self._set_all_models(False))
        m_btns.addWidget(self.btn_m_all)
        m_btns.addWidget(self.btn_m_none)
        m_btns.addStretch()
        mg_layout.addLayout(m_btns)

        for model_name in ALL_9_MODELS:
            cb = QCheckBox(model_name)
            cb.setChecked(True)
            self.model_checkboxes[model_name] = cb
            mg_layout.addWidget(cb)

        layout.addWidget(self.mod_grp)

        # 4. Preprocessing, Tuning & CV Card
        self.cfg_grp = SectionCard(use_form=True)
        form = self.cfg_grp.body_layout

        self.lbl_min_samples = QLabel()
        self.min_samples_spin = QSpinBox()
        self.min_samples_spin.setRange(2, 500)
        self.min_samples_spin.setValue(10)
        self.min_samples_spin.valueChanged.connect(self._update_class_summary)
        form.addRow(self.lbl_min_samples, self.min_samples_spin)

        self.lbl_missing = QLabel()
        self.missing_combo = QComboBox()
        self.missing_combo.addItems(["drop", "median"])
        form.addRow(self.lbl_missing, self.missing_combo)

        self.lbl_test_ratio = QLabel()
        self.test_size_spin = QDoubleSpinBox()
        self.test_size_spin.setRange(0.10, 0.40)
        self.test_size_spin.setSingleStep(0.05)
        self.test_size_spin.setDecimals(2)
        self.test_size_spin.setValue(0.20)
        form.addRow(self.lbl_test_ratio, self.test_size_spin)

        self.smote_cb = QCheckBox()
        self.smote_cb.setChecked(True)
        form.addRow(self.smote_cb)

        self.lbl_tuning_mode = QLabel()
        self.tuning_combo = QComboBox()
        self.tuning_combo.addItems(["fast", "thorough"])
        self.tuning_combo.currentIndexChanged.connect(self._on_tuning_mode_changed)
        form.addRow(self.lbl_tuning_mode, self.tuning_combo)

        self.lbl_tuning_cv = QLabel()
        self.tuning_cv_spin = QSpinBox()
        self.tuning_cv_spin.setRange(2, 10)
        self.tuning_cv_spin.setValue(3)
        form.addRow(self.lbl_tuning_cv, self.tuning_cv_spin)

        self.lbl_tuning_iter = QLabel()
        self.tuning_iter_spin = QSpinBox()
        self.tuning_iter_spin.setRange(4, 60)
        self.tuning_iter_spin.setValue(12)
        form.addRow(self.lbl_tuning_iter, self.tuning_iter_spin)

        self.lbl_eval_splits = QLabel()
        self.cv_splits_spin = QSpinBox()
        self.cv_splits_spin.setRange(2, 10)
        self.cv_splits_spin.setValue(4)
        form.addRow(self.lbl_eval_splits, self.cv_splits_spin)

        self.lbl_eval_repeats = QLabel()
        self.cv_repeats_spin = QSpinBox()
        self.cv_repeats_spin.setRange(1, 10)
        self.cv_repeats_spin.setValue(4)
        form.addRow(self.lbl_eval_repeats, self.cv_repeats_spin)

        self.xgb_es_cb = QCheckBox()
        self.xgb_es_cb.setChecked(True)
        form.addRow(self.xgb_es_cb)

        self.cap_cb = QCheckBox()
        self.cap_cb.setChecked(False)
        self.cap_spin = QSpinBox()
        self.cap_spin.setRange(200, 200000)
        self.cap_spin.setSingleStep(500)
        self.cap_spin.setValue(3000)
        self.cap_spin.setEnabled(False)
        self.cap_cb.toggled.connect(self.cap_spin.setEnabled)
        cap_row = QHBoxLayout()
        cap_row.addWidget(self.cap_cb)
        cap_row.addWidget(self.cap_spin)
        form.addRow(cap_row)

        self.lbl_seed = QLabel()
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 9999)
        self.seed_spin.setValue(16)
        form.addRow(self.lbl_seed, self.seed_spin)

        layout.addWidget(self.cfg_grp)
        layout.addStretch()

        scroll.setWidget(container)
        return scroll

    def _build_main_workspace(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("workspacePanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 2, 2, 2)
        layout.setSpacing(8)

        # Action bar
        action_row = QHBoxLayout()
        self.run_btn = QPushButton()
        self.run_btn.setObjectName("primaryBtn")
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._on_run_analysis)

        self.export_btn = QPushButton()
        self.export_btn.setObjectName("exportBtn")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._on_export_excel)

        action_row.addWidget(self.run_btn, 2)
        action_row.addWidget(self.export_btn, 2)
        layout.addLayout(action_row)

        # Progress bar + status
        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_lbl = QLabel()
        self.status_lbl.setStyleSheet("color: #334155; font-size: 12px;")
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.status_lbl, 2)
        layout.addLayout(prog_row)

        # KPI Cards
        kpi_row = QHBoxLayout()
        self.kpi_model = KpiCard("")
        self.kpi_acc = KpiCard("")
        self.kpi_auc = KpiCard("")
        self.kpi_data = KpiCard("")
        for card in (self.kpi_model, self.kpi_acc, self.kpi_auc, self.kpi_data):
            kpi_row.addWidget(card)
        layout.addLayout(kpi_row)

        # Result Tabs
        self.tabs = QTabWidget()

        # Tab 1: Summary Table
        self.summary_table = self._make_readonly_table()
        self.tabs.addTab(self.summary_table, "")

        # Tab 2: Performance Comparison Chart
        chart_tab = QWidget()
        chart_layout = QVBoxLayout(chart_tab)
        self.comp_fig = Figure(figsize=(9, 4.8), dpi=100)
        self.comp_canvas = FigureCanvasQTAgg(self.comp_fig)
        self.save_comp_btn = QPushButton()
        self.save_comp_btn.setEnabled(False)
        self.save_comp_btn.clicked.connect(lambda: self._save_figure(self.comp_fig, "ML_Comparison.png"))
        chart_layout.addWidget(self.comp_canvas, 1)
        chart_layout.addWidget(self.save_comp_btn, alignment=Qt.AlignmentFlag.AlignRight)
        self.tabs.addTab(chart_tab, "")

        # Tab 3: Best Hyperparameters
        self.hp_table = self._make_readonly_table()
        self.tabs.addTab(self.hp_table, "")

        # Tab 4: Feature Importance
        fi_tab = QWidget()
        fi_layout = QVBoxLayout(fi_tab)
        fi_split = QSplitter(Qt.Orientation.Vertical)

        fi_top = QWidget()
        fi_top_l = QVBoxLayout(fi_top)
        fi_top_l.setContentsMargins(0, 0, 0, 0)
        self.fi_fig = Figure(figsize=(8, 3.8), dpi=100)
        self.fi_canvas = FigureCanvasQTAgg(self.fi_fig)
        self.save_fi_btn = QPushButton()
        self.save_fi_btn.setEnabled(False)
        self.save_fi_btn.clicked.connect(lambda: self._save_figure(self.fi_fig, "Feature_Importance.png"))
        fi_top_l.addWidget(self.fi_canvas, 1)
        fi_top_l.addWidget(self.save_fi_btn, alignment=Qt.AlignmentFlag.AlignRight)

        self.fi_table = self._make_readonly_table()
        fi_split.addWidget(fi_top)
        fi_split.addWidget(self.fi_table)
        fi_split.setSizes([340, 260])
        fi_layout.addWidget(fi_split)
        self.tabs.addTab(fi_tab, "")

        # Tab 5: Data Preview & Log
        preview_tab = QWidget()
        prev_layout = QVBoxLayout(preview_tab)
        prev_split = QSplitter(Qt.Orientation.Vertical)
        self.preview_table = self._make_readonly_table()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet("font-family: Menlo, Consolas, monospace; font-size: 11.5px;")
        prev_split.addWidget(self.preview_table)
        prev_split.addWidget(self.log_text)
        prev_split.setSizes([380, 180])
        prev_layout.addWidget(prev_split)
        self.tabs.addTab(preview_tab, "")

        layout.addWidget(self.tabs, stretch=1)
        return panel

    # =========================================================================
    # LANGUAGE SWITCHING
    # =========================================================================
    def _on_language_changed(self, idx: int) -> None:
        code = self.lang_combo.itemData(idx)
        new_lang = normalize_lang(code)
        if new_lang == self.lang:
            return
        self.lang = new_lang
        configure_matplotlib_fonts(self.lang)
        self._apply_language()

    def _apply_language(self) -> None:
        self.setWindowTitle(self._t("app_title"))
        self.title_lbl.setText(self._t("app_title"))
        self.sub_lbl.setText(self._t("desktop_subtitle"))
        self.credit_lbl.setText(self._t("desktop_credit"))
        self.citation_lbl.setText(self._t("citation_html"))
        self.footer_lbl.setText(self._t("desktop_footer"))

        # Sidebar groups
        self.file_grp.setTitle(self._t("grp_load"))
        self.col_grp.setTitle(self._t("grp_columns"))
        self.mod_grp.setTitle(self._t("grp_models"))
        self.cfg_grp.setTitle(self._t("grp_settings"))

        # Group 1
        self.open_btn.setText(self._t("btn_open_file"))
        self.demo_btn.setText(self._t("btn_load_sample"))
        self.template_btn.setText(self._t("btn_save_template"))
        self.sheet_lbl.setText(self._t("lbl_excel_sheet"))
        if self.current_df is None:
            self.file_info_lbl.setText(self._t("no_file_loaded"))
        else:
            missing_cells = int(self.current_df.isna().sum().sum())
            self.file_info_lbl.setText(
                self._t(
                    "file_info_loaded",
                    name=self.current_source_name,
                    rows=len(self.current_df),
                    cols=len(self.current_df.columns),
                    missing=missing_cells,
                )
            )

        # Group 2
        self.target_lbl.setText(self._t("lbl_target"))
        self.feat_lbl.setText(self._t("lbl_numeric_features"))
        self.btn_f_all.setText(self._t("btn_all"))
        self.btn_f_def.setText(self._t("btn_default"))
        self.btn_f_none.setText(self._t("btn_none"))
        if self.current_df is None:
            self.class_summary_lbl.setText(self._t("class_summary_empty"))
        else:
            self._update_class_summary()

        # Group 3
        self.btn_m_all.setText(self._t("btn_select_all_9"))
        self.btn_m_none.setText(self._t("btn_clear"))
        for model_name, cb in self.model_checkboxes.items():
            cb.setText(model_display_name(model_name, self.lang))

        # Group 4
        self.lbl_min_samples.setText(self._t("lbl_min_samples"))
        self.lbl_missing.setText(self._t("lbl_missing_values"))
        self.missing_combo.setItemText(0, self._t("missing_drop"))
        self.missing_combo.setItemText(1, self._t("missing_median"))
        self.lbl_test_ratio.setText(self._t("lbl_test_ratio"))
        self.smote_cb.setText(self._t("cb_smote"))
        self.lbl_tuning_mode.setText(self._t("lbl_tuning_mode"))
        self.tuning_combo.setItemText(0, self._t("tuning_fast"))
        self.tuning_combo.setItemText(1, self._t("tuning_thorough"))
        self.lbl_tuning_cv.setText(self._t("lbl_tuning_cv"))
        self.lbl_tuning_iter.setText(self._t("lbl_tuning_iter"))
        self.lbl_eval_splits.setText(self._t("lbl_eval_splits"))
        self.lbl_eval_repeats.setText(self._t("lbl_eval_repeats"))
        self.xgb_es_cb.setText(self._t("cb_xgb_es"))
        self.cap_cb.setText(self._t("cb_cap_rows"))
        self.lbl_seed.setText(self._t("lbl_random_seed"))

        # Main workspace
        self.run_btn.setText(self._t("btn_run_analysis"))
        self.export_btn.setText(self._t("btn_export_excel"))
        self._refresh_status_label()

        # KPI cards
        self.kpi_model.set_title(self._t("kpi_top_model"))
        self.kpi_acc.set_title(self._t("kpi_best_acc"))
        self.kpi_auc.set_title(self._t("kpi_best_auc"))
        self.kpi_data.set_title(self._t("kpi_samples_classes"))

        # Tabs & chart save buttons (escape '&' so Qt does not treat it as a mnemonic)
        self.tabs.setTabText(0, self._t("tab_summary_desktop").replace("&", "&&"))
        self.tabs.setTabText(1, self._t("tab_chart_desktop").replace("&", "&&"))
        self.tabs.setTabText(2, self._t("tab_hp_desktop").replace("&", "&&"))
        self.tabs.setTabText(3, self._t("tab_fi_desktop").replace("&", "&&"))
        self.tabs.setTabText(4, self._t("tab_preview_desktop").replace("&", "&&"))
        self.save_comp_btn.setText(self._t("btn_save_comp_chart"))
        self.save_fi_btn.setText(self._t("btn_save_fi_chart"))

        # Re-render results tables & charts in the new language if already computed
        if self.current_output is not None:
            self._render_results(self.current_output)

    def _refresh_status_label(self) -> None:
        if self._status_state == "ready":
            self.status_lbl.setText(self._t("status_ready"))
        elif self._status_state == "loaded":
            self.status_lbl.setText(self._t("status_loaded", name=self.current_source_name))
        elif self._status_state == "preparing":
            self.status_lbl.setText(self._t("status_preparing"))
        elif self._status_state == "complete":
            self.status_lbl.setText(self._t("status_complete"))
        elif self._status_state == "failed":
            self.status_lbl.setText(self._t("status_failed"))

    @staticmethod
    def _make_readonly_table() -> QTableWidget:
        tbl = QTableWidget()
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setAlternatingRowColors(True)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.verticalHeader().setVisible(False)
        return tbl

    # =========================================================================
    # DRAG & DROP SUPPORT
    # =========================================================================
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in {".xlsx", ".xls", ".csv"}:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.suffix.lower() in {".xlsx", ".xls", ".csv"}:
                self._load_file_from_path(path)
                break

    # =========================================================================
    # FILE LOADING & CONFIGURATION HELPERS
    # =========================================================================
    def _log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {msg}")

    def _on_open_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            self._t("dlg_open_title"),
            str(Path.home()),
            self._t("dlg_open_filter"),
        )
        if file_path:
            self._load_file_from_path(Path(file_path))

    def _load_file_from_path(self, path: Path) -> None:
        try:
            self.current_path = path
            self.current_source_name = path.name
            self.sheet_combo.blockSignals(True)
            self.sheet_combo.clear()

            if path.suffix.lower() in {".xlsx", ".xls"}:
                xl = pd.ExcelFile(path)
                sheets = list(xl.sheet_names)
                self.sheet_combo.addItems(sheets)
                self.sheet_combo.setEnabled(len(sheets) > 1)
                df = pd.read_excel(path, sheet_name=sheets[0])
            else:
                self.sheet_combo.setEnabled(False)
                df = pd.read_csv(path)

            self.sheet_combo.blockSignals(False)
            self._set_dataframe(df, path.name)
            self._log(self._t("log_loaded_file", name=path.name, rows=len(df), cols=len(df.columns)))
        except Exception as exc:
            self.sheet_combo.blockSignals(False)
            QMessageBox.critical(
                self,
                self._t("dlg_err_read_file_title"),
                self._t("dlg_err_read_file_body", err=exc),
            )

    def _on_sheet_changed(self, sheet_name: str) -> None:
        if not sheet_name or self.current_path is None:
            return
        try:
            df = pd.read_excel(self.current_path, sheet_name=sheet_name)
            self._set_dataframe(df, f"{self.current_path.name} [{sheet_name}]")
            self._log(self._t("log_switched_sheet", sheet=sheet_name, rows=len(df)))
        except Exception as exc:
            QMessageBox.critical(self, self._t("dlg_err_read_sheet_title"), str(exc))

    def _on_load_demo(self) -> None:
        self.current_path = None
        self.sheet_combo.blockSignals(True)
        self.sheet_combo.clear()
        self.sheet_combo.setEnabled(False)
        self.sheet_combo.blockSignals(False)
        df = create_sample_dataset(n_samples=240, random_state=42)
        self._set_dataframe(df, "sample_datasheet.xlsx")
        self._log(self._t("log_loaded_demo"))

    def _on_save_template(self) -> None:
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            self._t("dlg_save_template_title"),
            str(Path.home() / "sample_datasheet_template.xlsx"),
            self._t("dlg_excel_filter"),
        )
        if not save_path:
            return
        try:
            df = create_sample_dataset(n_samples=240, random_state=42)
            df.to_excel(save_path, index=False, sheet_name="Sample_Data")
            self._log(self._t("log_saved_template", path=save_path))
            QMessageBox.information(
                self,
                self._t("dlg_template_saved_title"),
                self._t("dlg_template_saved_body", path=save_path),
            )
        except Exception as exc:
            QMessageBox.critical(self, self._t("dlg_save_failed_title"), str(exc))

    def _set_dataframe(self, df: pd.DataFrame, display_name: str) -> None:
        self.current_df = df
        self.current_source_name = display_name
        self.current_output = None
        self.export_btn.setEnabled(False)
        self.save_comp_btn.setEnabled(False)
        self.save_fi_btn.setEnabled(False)

        missing_cells = int(df.isna().sum().sum())
        self.file_info_lbl.setText(
            self._t(
                "file_info_loaded",
                name=display_name,
                rows=len(df),
                cols=len(df.columns),
                missing=missing_cells,
            )
        )

        # Auto-suggest stratified cap for huge datasets (> 10,000 rows)
        if len(df) > 10000:
            self.cap_cb.setChecked(True)
            self.cap_spin.setValue(min(3000, len(df)))
        else:
            self.cap_cb.setChecked(False)

        default_target, default_features, all_numeric = detect_default_columns(df)
        self.all_numeric_cols = all_numeric
        self.default_feature_cols = default_features

        self.target_combo.blockSignals(True)
        self.target_combo.clear()
        self.target_combo.addItems([str(c) for c in df.columns])
        if default_target in df.columns:
            self.target_combo.setCurrentText(str(default_target))
        self.target_combo.blockSignals(False)

        self._populate_feature_list()
        self._update_class_summary()
        self._populate_table(self.preview_table, df.head(50), format_2dp=False)
        self.run_btn.setEnabled(True)
        self._status_state = "loaded"
        self._refresh_status_label()
        self.tabs.setCurrentIndex(4)  # Show Data Preview immediately

    def _populate_feature_list(self) -> None:
        self.feature_list.clear()
        target = self.target_combo.currentText()
        default_set = set(self.default_feature_cols)
        for col in self.all_numeric_cols:
            if col == target:
                continue
            item = QListWidgetItem(str(col))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if col in default_set else Qt.CheckState.Unchecked
            )
            self.feature_list.addItem(item)

    def _on_target_changed(self) -> None:
        self._populate_feature_list()
        self._update_class_summary()

    def _update_class_summary(self) -> None:
        if self.current_df is None or not self.target_combo.currentText():
            return
        target = self.target_combo.currentText()
        if target not in self.current_df.columns:
            return
        min_s = self.min_samples_spin.value()
        counts = self.current_df[target].dropna().astype(str).str.strip().value_counts()
        valid = counts[counts >= min_s]
        self.class_summary_lbl.setText(
            self._t(
                "class_summary_fmt",
                total=len(counts),
                valid=len(valid),
                min_s=min_s,
                kept=int(valid.sum()),
            )
        )

    def _set_all_features(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.feature_list.count()):
            self.feature_list.item(i).setCheckState(state)

    def _select_default_features(self) -> None:
        default_set = set(self.default_feature_cols)
        for i in range(self.feature_list.count()):
            item = self.feature_list.item(i)
            item.setCheckState(
                Qt.CheckState.Checked if item.text() in default_set else Qt.CheckState.Unchecked
            )

    def _set_all_models(self, checked: bool) -> None:
        for cb in self.model_checkboxes.values():
            cb.setChecked(checked)

    def _on_tuning_mode_changed(self, idx: int) -> None:
        self.tuning_iter_spin.setEnabled(idx == 0)

    def _get_selected_features(self) -> List[str]:
        feats: List[str] = []
        for i in range(self.feature_list.count()):
            item = self.feature_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                feats.append(item.text())
        return feats

    def _get_selected_models(self) -> List[str]:
        return [m for m, cb in self.model_checkboxes.items() if cb.isChecked()]

    # =========================================================================
    # RUNNING THE 9-MODEL PIPELINE
    # =========================================================================
    def _on_run_analysis(self) -> None:
        if self.current_df is None:
            return

        target_col = self.target_combo.currentText()
        feature_cols = self._get_selected_features()
        selected_models = self._get_selected_models()

        if not feature_cols:
            QMessageBox.warning(
                self, self._t("dlg_no_features_title"), self._t("dlg_no_features_body")
            )
            return
        if not selected_models:
            QMessageBox.warning(
                self, self._t("dlg_no_models_title"), self._t("dlg_no_models_body")
            )
            return

        tuning_mode = "fast" if self.tuning_combo.currentIndex() == 0 else "thorough"
        missing_strategy = "drop" if self.missing_combo.currentIndex() == 0 else "median"
        max_rows = self.cap_spin.value() if self.cap_cb.isChecked() else None

        config = AnalysisConfig(
            target_column=target_col,
            feature_columns=feature_cols,
            selected_models=selected_models,
            min_samples_per_class=self.min_samples_spin.value(),
            test_size=float(self.test_size_spin.value()),
            use_smote=self.smote_cb.isChecked(),
            missing_strategy=missing_strategy,
            tuning_mode=tuning_mode,
            tuning_cv=self.tuning_cv_spin.value(),
            tuning_n_iter=self.tuning_iter_spin.value(),
            cv_n_splits=self.cv_splits_spin.value(),
            cv_n_repeats=self.cv_repeats_spin.value(),
            random_state=self.seed_spin.value(),
            max_rows=max_rows,
            xgb_early_stopping=self.xgb_es_cb.isChecked(),
        )

        self._set_running_state(True)
        self.progress_bar.setValue(0)
        self._status_state = "preparing"
        self._refresh_status_label()
        self._log(
            self._t(
                "log_start_analysis",
                target=target_col,
                n_feat=len(feature_cols),
                n_mod=len(selected_models),
                mode=tuning_mode,
                splits=config.cv_n_splits,
                repeats=config.cv_n_repeats,
                smote=config.use_smote,
            )
        )

        self.worker = AnalysisWorker(self.current_df, config)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.finished_ok.connect(self._on_worker_finished)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.start()

    def _set_running_state(self, running: bool) -> None:
        self.run_btn.setEnabled(not running)
        self.open_btn.setEnabled(not running)
        self.demo_btn.setEnabled(not running)
        self.export_btn.setEnabled((not running) and (self.current_output is not None))

    def _on_worker_progress(self, done: int, total: int, model_name: str, msg: str) -> None:
        pct = int(round((done / max(total, 1)) * 100))
        self.progress_bar.setValue(pct)
        self._status_state = "running"
        loc_msg = localize_progress_message(model_name, msg, self.lang)
        self.status_lbl.setText(f"[{done}/{total}] {loc_msg}")
        self._log(f"[{done}/{total}] {loc_msg}")

    def _on_worker_finished(self, output: AnalysisOutput) -> None:
        self.current_output = output
        self._set_running_state(False)
        self.progress_bar.setValue(100)
        self._status_state = "complete"
        self._refresh_status_label()
        self._log(self._t("log_all_finished"))
        self._render_results(output)
        self.tabs.setCurrentIndex(0)

    def _on_worker_failed(self, err_msg: str) -> None:
        self._set_running_state(False)
        self._status_state = "failed"
        self._refresh_status_label()
        self._log(self._t("log_error", err=err_msg))
        QMessageBox.critical(self, self._t("dlg_analysis_failed_title"), err_msg)

    # =========================================================================
    # RENDERING RESULTS & CHARTS
    # =========================================================================
    def _render_results(self, output: AnalysisOutput) -> None:
        ok_rows = output.summary_df[output.summary_df["Status"] == "OK"]
        meta = output.metadata

        if not ok_rows.empty:
            top = ok_rows.iloc[0]
            self.kpi_model.set_value(model_display_name(str(top["Model"]), self.lang))
            acc = top["Whole Dataset CV Accuracy (%)"]
            auc = top["Whole Dataset CV AUC (%)"]
            self.kpi_acc.set_value(f"{acc:.2f}%" if pd.notna(acc) else "—")
            self.kpi_auc.set_value(f"{auc:.2f}%" if pd.notna(auc) else "—")
        else:
            self.kpi_model.set_value(self._t("value_none"))
            self.kpi_acc.set_value("—")
            self.kpi_auc.set_value("—")

        self.kpi_data.set_value(f"{meta['rows_after_class_filtering']:,} / {meta['n_classes']}")

        self._populate_table(
            self.summary_table,
            localize_dataframe(output.summary_df, self.lang),
            format_2dp=True,
            highlight_best=True,
        )
        self._populate_table(
            self.hp_table,
            localize_dataframe(output.hyperparams_df, self.lang),
            format_2dp=True,
        )
        self._populate_table(
            self.fi_table,
            localize_dataframe(output.feature_importance_df, self.lang),
            format_2dp=True,
        )

        self._draw_comparison_chart(output.summary_df)
        self._draw_feature_importance_chart(output.feature_importance_df)

        self.export_btn.setEnabled(True)
        self.save_comp_btn.setEnabled(not ok_rows.empty)
        self.save_fi_btn.setEnabled("Mean Importance (%)" in output.feature_importance_df.columns)

    def _populate_table(
        self,
        table: QTableWidget,
        df: pd.DataFrame,
        format_2dp: bool = True,
        highlight_best: bool = False,
    ) -> None:
        table.clear()
        cols = list(df.columns)
        table.setRowCount(len(df))
        table.setColumnCount(len(cols))
        table.setHorizontalHeaderLabels([str(c) for c in cols])

        best_row_marked = False
        best_bg = QColor("#E6F4EA")
        err_bg = QColor("#FCE8E6")
        bold_font = QFont()
        bold_font.setBold(True)

        status_col = translate_column_name("Status", self.lang)
        wide_col_names = {
            "Best Hyperparameters",
            "Search Space",
            "Method / Tuning Details",
            "Source / Notes",
            translate_column_name("Best Hyperparameters", self.lang),
            translate_column_name("Search Space", self.lang),
            translate_column_name("Method / Tuning Details", self.lang),
            translate_column_name("Source / Notes", self.lang),
        }
        runtime_col_names = {"Runtime (s)", translate_column_name("Runtime (s)", self.lang)}

        for r_idx, (_, row) in enumerate(df.iterrows()):
            if status_col in df.columns:
                status = str(row.get(status_col, "OK"))
            elif "Status" in df.columns:
                status = str(row.get("Status", "OK"))
            else:
                status = "OK"
            is_err = status in {"ERROR", "錯誤"}
            is_best = highlight_best and (not best_row_marked) and (not is_err)
            if is_best:
                best_row_marked = True

            for c_idx, col_name in enumerate(cols):
                val = row[col_name]
                is_num_2dp = format_2dp and (
                    str(col_name).endswith("(%)") or str(col_name) in runtime_col_names
                )
                if pd.isna(val):
                    text = "—"
                elif is_num_2dp and isinstance(val, (int, float, np.floating, np.integer)):
                    text = f"{float(val):.2f}"
                else:
                    text = str(val)

                item = QTableWidgetItem(text)
                if is_num_2dp:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if is_best:
                    item.setBackground(best_bg)
                    item.setFont(bold_font)
                elif is_err:
                    item.setBackground(err_bg)
                table.setItem(r_idx, c_idx, item)

        table.resizeColumnsToContents()
        header = table.horizontalHeader()
        for c_idx, col_name in enumerate(cols):
            if str(col_name) in wide_col_names:
                table.setColumnWidth(c_idx, min(360, max(220, table.columnWidth(c_idx))))
            else:
                table.setColumnWidth(c_idx, min(220, table.columnWidth(c_idx) + 14))
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)

    def _draw_comparison_chart(self, summary_df: pd.DataFrame) -> None:
        configure_matplotlib_fonts(self.lang)
        self.comp_fig.clear()
        ok_df = summary_df[summary_df["Status"] == "OK"].copy()
        if ok_df.empty:
            self.comp_canvas.draw()
            return

        ax = self.comp_fig.add_subplot(111)
        models = [model_chart_label(m, self.lang) for m in ok_df["Model"].tolist()]
        tune_val = ok_df["Tuning Test CV Accuracy (%)"].fillna(0).to_numpy(dtype=float)
        whole_acc = ok_df["Whole Dataset CV Accuracy (%)"].fillna(0).to_numpy(dtype=float)
        whole_auc = ok_df["Whole Dataset CV AUC (%)"].fillna(0).to_numpy(dtype=float)

        x = np.arange(len(models))
        width = 0.26

        b1 = ax.bar(x - width, tune_val, width, label=self._t("chart_legend_tune_val"), color="#63B3ED")
        b2 = ax.bar(x, whole_acc, width, label=self._t("chart_legend_whole_acc"), color="#1B365D")
        b3 = ax.bar(x + width, whole_auc, width, label=self._t("chart_legend_whole_auc"), color="#2F855A")

        ax.set_ylabel(self._t("chart_ylabel_score"), fontsize=10, fontweight="bold")
        ax.set_title(self._t("chart_comp_title_short"), fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=24, ha="right", fontsize=8.5)
        ax.set_ylim(0, 114)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, loc="upper right", fontsize=8.5)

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
                        fontsize=7,
                        rotation=90,
                    )

        self.comp_fig.tight_layout()
        self.comp_canvas.draw()

    def _draw_feature_importance_chart(self, fi_df: pd.DataFrame) -> None:
        configure_matplotlib_fonts(self.lang)
        self.fi_fig.clear()
        if fi_df.empty or "Mean Importance (%)" not in fi_df.columns:
            self.fi_canvas.draw()
            return

        top = fi_df.head(15).iloc[::-1]
        ax = self.fi_fig.add_subplot(111)
        bars = ax.barh(top["Feature"], top["Mean Importance (%)"], color="#2B6CB0")
        ax.set_xlabel(self._t("chart_fi_xlabel"), fontsize=9.5, fontweight="bold")
        ax.set_title(self._t("chart_fi_title", n=len(top)), fontsize=11, fontweight="bold")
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
                fontsize=8,
            )

        self.fi_fig.tight_layout()
        self.fi_canvas.draw()

    # =========================================================================
    # EXPORT ACTIONS
    # =========================================================================
    def _on_export_excel(self) -> None:
        if self.current_output is None:
            return
        meta = self.current_output.metadata
        safe_stem = Path(self.current_source_name).stem.replace(" ", "_")[:40]
        safe_target = str(meta.get("target_column", "target")).replace(" ", "_")
        default_name = f"ML_Results_{safe_stem}_{safe_target}_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"

        start_dir = self.current_path.parent if self.current_path else Path.home()
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            self._t("dlg_export_title"),
            str(start_dir / default_name),
            self._t("dlg_excel_filter"),
        )
        if not save_path:
            return

        try:
            saved = save_excel_report(
                self.current_output,
                save_path,
                source_filename=self.current_source_name,
                lang=self.lang,
            )
            self._log(self._t("log_exported_excel", path=saved))
            QMessageBox.information(
                self,
                self._t("dlg_export_ok_title"),
                self._t("dlg_export_ok_body", path=saved),
            )
        except Exception as exc:
            QMessageBox.critical(self, self._t("dlg_export_fail_title"), str(exc))

    def _save_figure(self, fig: Figure, default_filename: str) -> None:
        start_dir = self.current_path.parent if self.current_path else Path.home()
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            self._t("dlg_save_chart_title"),
            str(start_dir / default_filename),
            self._t("dlg_png_filter"),
        )
        if not save_path:
            return
        try:
            fig.savefig(save_path, format="png", dpi=220, bbox_inches="tight")
            self._log(self._t("log_saved_chart", path=save_path))
        except Exception as exc:
            QMessageBox.critical(self, self._t("dlg_save_chart_fail_title"), str(exc))


def _resource_path(relative_path: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / relative_path


def _build_light_palette() -> QPalette:
    """Explicit light palette so macOS/Windows Dark Mode never breaks light cards or dropdowns."""
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#F4F7FB"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#1A202C"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#F8FAFC"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#1A202C"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#1A202C"))
    pal.setColor(QPalette.ColorRole.Button, QColor("#EDF2F7"))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor("#1A202C"))
    pal.setColor(QPalette.ColorRole.BrightText, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#1B365D"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.Mid, QColor("#CBD5E0"))
    return pal


def main() -> None:
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(_build_light_palette())
    app.setApplicationName("AutoAI ML Analyzer")
    app.setOrganizationName("Shih-Yi Winnie Hsiung")
    app.setStyleSheet(APP_STYLESHEET)

    icon_path = _resource_path("assets/app_icon.png")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = AutoAIMLDesktopWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
