# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller build specification for AutoAI ML Analyzer (Standalone Desktop App).
Created by Shih-Yi Winnie Hsiung | Copyright (c) 2026 Shih-Yi Winnie Hsiung (MIT License)
"""

import sys
from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

APP_NAME = "AutoAI ML Analyzer"
IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"

datas = [
    ("assets/app_icon.png", "assets"),
    ("LICENSE", "."),
]
binaries = []
hiddenimports = [
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
    "sklearn.neighbors._partition_nodes",
    "sklearn.tree._utils",
    "openpyxl.cell._writer",
    "xlrd",
]

# Collect native libraries and data needed by XGBoost, scikit-learn, SciPy, imbalanced-learn
for pkg in ("xgboost", "sklearn", "scipy", "imblearn"):
    binaries += collect_dynamic_libs(pkg)

datas += collect_data_files("xgboost")
hiddenimports += collect_submodules("imblearn.over_sampling")

block_cipher = None

a = Analysis(
    ["desktop_app.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Prevent duplicate Qt bindings and exclude web/dev packages
        "PyQt5",
        "PyQt6",
        "tkinter",
        "streamlit",
        "IPython",
        "jupyter",
        "notebook",
        "pytest",
        "sphinx",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

icon_file = (
    "assets/app_icon.icns"
    if IS_MAC and Path("assets/app_icon.icns").exists()
    else ("assets/app_icon.ico" if IS_WIN and Path("assets/app_icon.ico").exists() else None)
)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_file,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)

if IS_MAC:
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=icon_file,
        bundle_identifier="com.shihyiwinniehsiung.autoai-ml-analyzer",
        info_plist={
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleShortVersionString": "1.0.0",
            "CFBundleVersion": "1.0.0",
            "NSHumanReadableCopyright": "Copyright © 2026 Shih-Yi Winnie Hsiung. MIT License.",
            "NSHighResolutionCapable": True,
        },
    )
