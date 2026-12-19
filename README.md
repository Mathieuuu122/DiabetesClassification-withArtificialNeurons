# Diabetes Classification with Artificial Neurons
**From a Single Neuron to a PyTorch Neural Network**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mathieuuu122/DiabetesClassification-withArtificialNeurons/blob/main/Diabetes_Project.ipynb)

**Team:** Group 5 — Kuiate Messado Mathieu, Azemo Lekane Carel
**Course:** Bachelor 2 — Machine Learning (PyTorch & Google Colab)

## 📌 Project Overview
An educational machine learning project that builds, trains and compares transparent, reproducible binary classifiers on historical tabular data. The central question: **does a small multilayer perceptron (M2) beat a single artificial neuron (M1) when both use the same features, data splits and evaluation criteria?**

## 📊 Dataset
- **Name:** Pima Indians Diabetes Database ([Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database))
- **Size:** 768 rows — 500 negative, 268 positive (≈ 65% / 35%)
- **Features (8):** Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- **Target:** `Outcome` (0 = negative, 1 = positive)
- **Data quality:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are impossible values and are treated as missing (Insulin: 48.7% missing, SkinThickness: 29.6%).

The CSV is not stored in this repository; download it from Kaggle.

## 🧠 Models
| Name | Model | Role |
|---|---|---|
| **M0** | Always predicts the training-set majority class | Floor every model must beat |
| **LR** | scikit-learn `LogisticRegression` (balanced class weights) | Reference to check that M1 trains correctly |
| **M1** | Single neuron, `nn.Linear(8, 1)` | Linear neural model |
| **M2** | MLP `8 → 8 → 1`, ReLU, weight decay 1e-4 | Non-linear neural model (configuration chosen by tuning) |

Both PyTorch models output logits and are trained with `BCEWithLogitsLoss(pos_weight = n_neg / n_pos ≈ 1.86)`, Adam and early stopping on the validation loss.

## ⚙️ Method
1. **Cleaning:** implausible zeros → `NaN`.
2. **Split:** stratified 60 / 20 / 20 train / validation / test (460 / 154 / 154 rows), done **before** any preprocessing.
3. **Preprocessing:** median imputation and `StandardScaler`, both fitted on the training set only (no data leakage).
4. **M1:** weighted vs. unweighted loss.
5. **M2 tuning:** learning rate, batch size and hidden size, then dropout and weight decay. Every configuration is trained with 5 seeds and compared on mean ± std validation loss.
6. **Threshold:** chosen on validation (best accuracy with recall ≥ 70%).
7. **Robustness check:** 5-fold × 2 repeated stratified cross-validation on train + validation.
8. **Final evaluation:** the untouched test set, used once.

## 📈 Results

**Test set (154 rows, 53 positive), thresholds chosen on validation**

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| M0 majority | 0.50 | 0.656 | 0.000 | 0.000 | 0.000 | 0.500 | 0.344 |
| LR (sklearn) | 0.40 | 0.656 | 0.500 | 0.774 | 0.607 | 0.789 | 0.678 |
| M1 single neuron | 0.40 | 0.643 | 0.488 | 0.774 | 0.599 | 0.789 | 0.677 |
| M2 MLP | 0.45 | 0.721 | 0.566 | 0.811 | 0.667 | 0.811 | 0.720 |

**Repeated cross-validation (10 folds on train + validation, threshold 0.5)**

| Model | ROC-AUC | F1 |
|---|---|---|
| LR | 0.844 ± 0.024 | 0.676 ± 0.038 |
| M1 | 0.841 ± 0.026 | 0.666 ± 0.047 |
| M2 | 0.838 ± 0.028 | 0.674 ± 0.023 |

### Key findings
- **M1 and M2 both clearly beat the baseline** (M0 detects no positive case).
- **M1 matches logistic regression** (same test ROC-AUC), which confirms the PyTorch training is correct.
- **M2 does not reliably beat M1.** Across 10 cross-validation folds the two are indistinguishable (M2 ahead in only 3 of 10 folds). M2's small test-set lead (+0.022 ROC-AUC, 95% bootstrap interval +0.001 to +0.045) is within the uncertainty of a 154-row test set, and at the default 0.5 threshold all three learned models have the same test F1 (≈ 0.63).
- **Class weighting matters more than architecture:** it raises M1's recall from 0.61 to 0.76 on validation.
- **Dropout and weight decay had no measurable effect** on these very small networks; early stopping already prevents overfitting.
- **Validation scores were optimistic:** every model lost 0.05–0.07 ROC-AUC on the test set, because validation was used for many tuning decisions.

## 🚀 How to Run
**Google Colab (recommended)**
1. Click the **Open in Colab** badge above.
2. Download `diabetes.csv` from Kaggle.
3. Run **Runtime → Run all**. When the loading cell asks for a file, upload `diabetes.csv`.

A full run takes about 3 minutes on a CPU runtime (most of it is the multi-seed tuning and cross-validation). No GPU is needed.

**Locally**
```bash
pip install -r requirements.txt
# put diabetes.csv next to the notebook
jupyter notebook Diabetes_Project.ipynb
```

**Reproducibility:** `SEED = 42` is set for Python, NumPy and PyTorch, and each training run reseeds itself, so cells give the same result in any order. The numbers above come from a full *Run all*; the last digit may differ slightly on other hardware or library versions.

## 📁 Repository
| File | Contents |
|---|---|
| `Diabetes_Project.ipynb` | Full notebook with outputs |
| `README.md` | This file |
| `TASK_DIVISION.md` | Work split between the two team members |
| `requirements.txt` | Python dependencies for running locally |

## ⚙️ Tech Stack
Google Colab · Python · PyTorch · scikit-learn · pandas · NumPy · Matplotlib · Seaborn

## ⚠️ Safety Scope
This is an educational exercise on historical, anonymized data. It is **not** a diagnostic, screening or treatment tool, and its predictions must not be used for medical decisions or generalized to other populations.
