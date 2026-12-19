# Pima Indians Diabetes ML Project - Task Distribution

This document outlines the collaborative work division for our machine learning project across all four development phases. Both team members have balanced technical responsibilities in every phase.

---

## Phase 1: Data Audit, Cleaning & Preprocessing

### AZEMO LEKANE CAREL
* **Data Loading & EDA:** Load the dataset, check dimensions (768 rows, 9 columns), and run summary statistics (`df.describe()`).
* **Feature Scaling:** Implement feature normalization using Scikit-Learn's `StandardScaler` to standardize numerical inputs.
* **Visualizations:** Create distribution plots or feature correlation heatmaps using Matplotlib.

### KUIATE MESSADO MATHIEU
* **Handling Zero-Values:** Identify biologically impossible zero-values (Glucose, Blood Pressure, BMI, etc.) and write the code for median imputation.
* **Data Splitting:** Write the stratification code to split the dataset into Train (60%), Validation (20%), and Test (20%) sets.
* **Class Distribution Check:** Analyze target balance (`Outcome` column) and check for class imbalance issues on the training dataset.

---

## Phase 2: Baseline Model ($M0$) & Single Neuron ($M1$)

### AZEMO LEKANE CAREL
* **Baseline Model ($M0$):** Majority-class baseline (always predicts the training-set majority class).
* **Reference Model (LR):** Train a Scikit-learn Logistic Regression with balanced class weights on the training set, as a check for $M1$.
* **Baseline Evaluation:** Evaluate $M0$ and LR on the validation set (accuracy, precision, recall, F1, ROC-AUC, confusion matrix).

### KUIATE MESSADO MATHIEU
* **PyTorch Setup:** Convert DataFrames into PyTorch Tensors and instantiate `TensorDataset` and `DataLoader`.
* **Single Neuron Architecture ($M1$):** Build the single-layer linear model using PyTorch (`nn.Linear(8, 1)`, outputting a logit).
* **Training & Loss Loop ($M1$):** Code the shared training function with class-weighted `BCEWithLogitsLoss`, Adam and early stopping; compare weighted vs. unweighted training.

---

## Phase 3: Multi-Layer Perceptron ($M2$) & Optimization

### AZEMO LEKANE CAREL
* **MLP Architecture ($M2$):** Build the multi-layer neural network with hidden layers and non-linear activation functions (e.g., ReLU).
* **Forward/Backward Passes:** Set up the forward propagation and backpropagation pipeline for $M2$.

### KUIATE MESSADO MATHIEU
* **Hyperparameter Tuning:** Test different learning rates, batch sizes, and hidden unit dimensions (5 seeds per configuration).
* **Regularization:** Test dropout and weight decay on the best stage-1 configuration.
* **Model Comparison Check:** Choose decision thresholds on validation and compare $M0$, LR, $M1$, and $M2$ side-by-side; run repeated cross-validation as a robustness check.

---

## Phase 4: Final Evaluation, Comparison & Documentation

### AZEMO LEKANE CAREL
* **Test Set Evaluation:** Run the final unseen test set through the trained models ($M0$, LR, $M1$, and $M2$).
* **Core Metrics Calculation:** Compute final Accuracy, Precision, Recall, F1, ROC-AUC and PR-AUC, plus confusion matrices and the validation-vs-test comparison.

### KUIATE MESSADO MATHIEU
* **Comparative Visualizations:** Generate loss curves, ROC and precision–recall curves, and performance comparison bar charts.
* **Repository & Code Polish:** Write the final model summary, results and usage instructions in the GitHub repository `README.md`.
