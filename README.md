# AutoAI 9-Model Machine Learning Analysis Generator

**Created by Shih-Yi Winnie Hsiung** · Copyright © 2026 Shih-Yi Winnie Hsiung (MIT License)

A user-only standalone desktop application (macOS & Windows) and optional web app that lets users upload an Excel (`.xlsx` / `.xls`) or `.csv` datasheet, automatically run hyperparameter tuning and cross-validation across **9 ML classification models**, view best hyperparameters and charts, and export a formatted multi-sheet `.xlsx` report (all values rounded to 2 decimal places, e.g., `20.45`).

---

<img width="1374" height="891" alt="Screenshot 2026-12-01 at 9 53 45 AM" src="https://github.com/user-attachments/assets/65fed985-7519-4203-8061-302c51e66a80" />
User Interface of AutoAI 9-Model Machine Learning Analysis Generator

---

<img width="1375" height="896" alt="Screenshot 2026-12-01 at 9 54 10 AM" src="https://github.com/user-attachments/assets/18d1d6d1-eca0-43fd-9600-25399ea4e9b4" />
Model Comparison

---

<img width="1380" height="891" alt="Screenshot 2026-12-01 at 9 54 22 AM" src="https://github.com/user-attachments/assets/6296b1da-83ca-42f6-acb9-1d93d06e1479" />
Feature Importance

---

## Download & Run (For End Users — No Python or Browser Needed!)

1. Go to this repository's **Releases** page on GitHub (right sidebar → **Releases**).
2. Download the archive for your computer:
   - **macOS**: `AutoAI-ML-Analyzer-macOS.zip` → unzip → open **`AutoAI ML Analyzer.app`**  
     *(First launch on macOS: right-click the app → **Open** → click **Open**, since the app is distributed directly via GitHub rather than the Apple App Store.)*
   - **Windows**: `AutoAI-ML-Analyzer-Windows.zip` → extract all → double-click **`AutoAI ML Analyzer.exe`**.
3. Open or drag-and-drop your Excel/CSV datasheet, click **Run 9-Model ML Analysis**, and click **Export Excel Results (.xlsx)...**.

---

## Web Version

1. Use Web version through link: https://autoai-ml-analysis-data-generator.streamlit.app/

---

## Language Support (多語言支援)

- Supports **English** (default on startup) and **Traditional Chinese (Taiwan) / 繁體中文（台灣）** across the desktop app, web app, charts, and 4-sheet `.xlsx` report exports.
- Switch languages anytime using the **🌐 Language / 語言** selector in the desktop header or web sidebar.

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


---

## Citation

The machine learning models and methodology in this application originate from the following publication:

> Hsiung, S.Y., Deng, S.X., Li, J., Huang, S.Y., Liaw, C.K., Huang, S.Y., Wang, C.C. and Hsieh, Y.S., 2023. Machine learning-based monosaccharide profiling for tissue-specific classification of *Wolfiporia extensa* samples. *Carbohydrate Polymers*, 322, p.121338.

---

## Author, Copyright & License

- **Creator:** Shih-Yi Winnie Hsiung
- **Copyright:** Copyright © 2026 Shih-Yi Winnie Hsiung
- **License:** Licensed under the [MIT License](LICENSE).
