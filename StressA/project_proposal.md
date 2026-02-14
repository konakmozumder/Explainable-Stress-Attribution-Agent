## Student Stress Diagnostic Agent (Hybrid ML + Rule-Based System)

### 1. Problem Statement

Most student stress detection systems stop at **classification** and provide no clarity on *why* a student is stressed or *what to do next*. This makes them useless in practice. This project proposes a **Student Stress Diagnostic Agent** that not only predicts stress level and type but also **explains contributing factors** and **recommends evidence-based actions** using a hybrid machine learning and rule-based approach.

---

### 2. Objectives

* Predict **stress level** (low / medium / high) using Dataset 01
* Predict **stress type** (eustress / distress / no stress) using Dataset 02
* Identify **key stress contributors**
* Provide **interpretable explanations and recommendations**
* Deploy a **CPU-only, open-source, interactive Gradio application**

---

### 3. Datasets Used

**Primary datasets (mandatory):**

* `stressLevelDataset.csv` → stress severity classification
* `Stress Dataset.csv` → stress type classification

**Why both datasets are required:**

* Severity ≠ Type
* Combining them creates a more realistic diagnostic system

---

### 4. Methodology

#### 4.1 Data Preprocessing

* Remove duplicates from Dataset 02
* Encode categorical features using:

  * Label Encoding (binary)
  * One-Hot Encoding (multi-class)
* Normalize continuous features using StandardScaler
* Feature alignment across datasets (common psychological indicators)

---

#### 4.2 Model Architecture (CPU-Friendly)

| Task         | Model                      | Reason                |
| ------------ | -------------------------- | --------------------- |
| Stress Level | RandomForestClassifier     | Robust, interpretable |
| Stress Type  | GradientBoostingClassifier | Handles non-linearity |
| Baseline     | Logistic Regression        | Sanity check          |

---

#### 4.3 Agent Logic (Core Intelligence)

**Agent Pipeline**

1. Input validation
2. Stress severity prediction
3. Stress type prediction
4. Feature importance extraction (SHAP)
5. Rule-based intervention mapping
6. Final diagnostic report generation

This is **actual agent behavior**, not fake chain-of-thought.

---

### 5. System Architecture

```
User Input → ML Models → Explanation Engine → Rule Engine → Gradio UI
```

---

### 6. Deployment (Gradio)

**Interface Components**

* Sliders (numerical features)
* Radio buttons (binary features)
* Output sections:

  * Stress level + probability
  * Stress type
  * Top contributing factors
  * Personalized recommendations

---

### 7. Evaluation Metrics

* Accuracy
* F1-score
* Confusion Matrix
* Explanation consistency (manual validation)

---

### 8. Expected Outcomes

* Accurate stress diagnosis
* Transparent decision-making
* Actionable recommendations
* Fully deployable demo system

---

### 9. Development Plan (Timeline)

| Week | Task                               |
| ---- | ---------------------------------- |
| 1    | Dataset cleaning, EDA              |
| 2    | Feature engineering & encoding     |
| 3    | Model training & tuning            |
| 4    | Agent logic + SHAP integration     |
| 5    | Gradio UI development              |
| 6    | Testing, documentation, deployment |

---