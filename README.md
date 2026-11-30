# AutoAI 9-Model Machine Learning Analysis Generator

**Created by Shih-Yi Winnie Hsiung** · Copyright © 2026 Shih-Yi Winnie Hsiung (MIT License)

A user-only standalone desktop application (macOS & Windows) and optional web app that lets users upload an Excel (`.xlsx` / `.xls`) or `.csv` datasheet, automatically run hyperparameter tuning and cross-validation across **9 ML classification models**, view best hyperparameters and charts, and export a formatted multi-sheet `.xlsx` report (all values rounded to 2 decimal places, e.g., `20.45`).

---

## Download & Run (For End Users — No Python or Browser Needed!)

1. Go to this repository's **Releases** page on GitHub (right sidebar → **Releases**).
2. Download the archive for your computer:
   - **macOS**: `AutoAI-ML-Analyzer-macOS.zip` → unzip → open **`AutoAI ML Analyzer.app`**  
     *(First launch on macOS: right-click the app → **Open** → click **Open**, since the app is distributed directly via GitHub rather than the Apple App Store.)*
   - **Windows**: `AutoAI-ML-Analyzer-Windows.zip` → extract all → double-click **`AutoAI ML Analyzer.exe`**.
3. Open or drag-and-drop your Excel/CSV datasheet, click **Run 9-Model ML Analysis**, and click **Export Excel Results (.xlsx)...**.

---

## Included 9 Machine Learning Models
1. **XGBoost** (`XGBClassifier`)
2. **Gradient Boosting** (`GradientBoostingClassifier`)
3. **Random Forest** (`RandomForestClassifier`)
4. **Linear Discriminant Analysis (LDA)**
5. **Logistic Regression**
6. **Extra Trees** (`ExtraTreesClassifier`)
7. **Decision Tree** (`DecisionTreeClassifier`)
8. **K-Nearest Neighbors (KNN)**
9. **Support Vector Machine (SVM)**

## Outputs Included in the Downloadable Excel Report
- **`ML_Results_Summary`**: Tuning Training CV Accuracy & SD, Tuning Test/Validation CV Accuracy & SD, Holdout Test Accuracy & AUC, Final Whole-Dataset Repeated Stratified K-Fold CV Accuracy & AUC (all formatted to `0.00`), Overfitting Gap, Best Hyperparameters, and Runtime.
- **`Best_Hyperparameters`**: Complete hyperparameter table with winning values and search spaces tested.
- **`Feature_Importance`**: Normalized feature importances (%) across models and overall average rank.
- **`Dataset_and_Config`**: Reproducible summary of preprocessing settings, tool credit, and class counts before/after SMOTE.



### 3. Optional: Also Build Locally on macOS
```bash
./build_standalone.sh
```
Creates `dist/AutoAI ML Analyzer.app` and `release_output/AutoAI-ML-Analyzer-macOS.zip` ready to drag-and-drop into any GitHub Release.

### 4. Optional: Deploy Browser Web Version (Streamlit Community Cloud)
Connect this same GitHub repo on [share.streamlit.io](https://share.streamlit.io) with main file `app.py` to also offer a browser web link.

---

## Author, Copyright & License

- **Creator:** Shih-Yi Winnie Hsiung
- **Copyright:** Copyright © 2026 Shih-Yi Winnie Hsiung
- **License:** Licensed under the [MIT License](LICENSE).
