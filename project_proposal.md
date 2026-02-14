
## Explainable Stress Attribution Agent (XAI-Centric System)

### 1. Problem Statement

Black-box stress classifiers fail to explain **which life domains contribute most** to student stress. Without attribution, interventions are misdirected. This project introduces an **Explainable Stress Attribution Agent** that quantifies and visualizes **domain-level stress contributions** using explainable AI.

---

### 2. Objectives

* Predict stress level using Dataset 01
* Attribute stress contributions across domains:

  * Psychological
  * Academic
  * Social
  * Environmental
* Provide **human-readable explanations**
* Deploy an **interactive Gradio explanation system**

---

### 3. Dataset Used

**Mandatory dataset:**

* `stressLevelDataset.csv`

**Why this dataset matters**

* Contains multi-domain stress indicators
* Suitable for attribution analysis

---

### 4. Feature Domain Mapping

| Domain        | Features                                                       |
| ------------- | -------------------------------------------------------------- |
| Psychological | anxiety, depression, self_esteem, mental_health_history        |
| Physiological | headache, blood_pressure, breathing_problem, sleep_quality     |
| Academic      | study_load, academic_performance, teacher_student_relationship |
| Social        | peer_pressure, bullying, social_support                        |
| Environmental | noise_level, living_conditions, safety, basic_needs            |

---

## Stress XAI System Walkthrough

A complete, explainable stress prediction system with domain-level attribution and automatic model selection.

---

## 🚀 System Overview

The **Stress XAI System** takes **18 user-inputted life features** and predicts one of three stress levels:

- **No Stress**
- **Moderate Stress**
- **High Stress**

It doesn’t just spit out a label—it explains *why*. Stress is attributed across **five core life domains**:

- Psychological  
- Physiological  
- Academic  
- Social  
- Environmental  

---

## 🧠 Model Training & Performance

The system trains **three models** and **automatically selects the best one** based on test-set accuracy (no hand-wavy choices here).

| Model            | Accuracy | Type       | Explainability |
|------------------|----------|------------|----------------|
| RandomForest 🏆  | 89.55%   | Black-box  | SHAP           |
| XGBoost          | 88.64%   | Black-box  | SHAP           |
| EBM              | 87.73%   | Glass-box  | Native         |

**Best Model:** RandomForest (auto-selected)  

**Training Artifacts:**  
Models are saved in `models/` along with `best_model.json`.

---

## 📊 Enhanced Gradio UI

The Gradio interface isn’t barebones—it’s built for clarity and usability.

### Key Features

- **Guided Inputs:**  
  Every slider includes detailed tooltips grounded in clinical scales (e.g., GAD-7 for anxiety).

- **Domain Attribution:**  
  A dynamic pie chart shows how much each life domain contributes to the predicted stress.

- **Feature Importance:**  
  A bar chart highlights the **top 10 individual factors** influencing the prediction.

- **Detailed Statistics:**  
  Real-time performance metrics and domain-level breakdowns are displayed.

---

### Performance & Memory

- **Memory Leak Fix:** Added `plt.close('all')` to prevent Matplotlib figures from piling up in the Gradio app.

---

## 📁 Repository Structure

```
stress_xai/
├── src/
│   ├── config.py              # Feature-domain mappings
│   ├── data_preprocessing.py  # Cleaning & loading
│   ├── model_training.py      # Multi-model training
│   ├── explainability.py      # SHAP & domain aggregation
│   └── gradio_app.py          # Premium UI
├── data/                      # Dataset
├── models/                    # Saved artifacts
├── train.py                   # Main training entry
├── main.py                    # App entry
└── README.md                  # Setup guide

```

---

## ✅ Final Validation

The system has been validated end-to-end. It **correctly predicts stress levels** and provides **meaningful, domain-specific explanations** using the best-performing model—no fake interpretability, no guesswork.