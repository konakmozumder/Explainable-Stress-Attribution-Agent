# Stress XAI System - Explainable Stress Attribution Agent

A complete explainability-first stress prediction system that provides transparent, domain-level attribution of stress factors using CPU-only models.

## 🎯 Project Overview

This system predicts student stress levels and explains **which life domains contribute most** to stress using faithful explainability methods. Unlike black-box models, this system provides clear, actionable insights into stress sources across five key domains:

- 🧠 **Psychological**: Anxiety, depression, self-esteem, mental health history
- 💪 **Physiological**: Headache, blood pressure, breathing problems, sleep quality
- 📚 **Academic**: Study load, academic performance, teacher relationships
- 👥 **Social**: Peer pressure, bullying, social support
- 🏠 **Environmental**: Noise level, living conditions, safety, basic needs

## ✨ Key Features

- **Explainable Boosting Machine (EBM)**: Glass-box model with native interpretability (87.73% accuracy)
- **RandomForest Baseline**: SHAP-compatible comparison model (89.09% accuracy)
- **Domain-Level Attribution**: Aggregates feature contributions into meaningful life domains
- **Interactive Gradio Interface**: User-friendly web application with visual explanations
- **CPU-Only**: No GPU required, runs on any machine
- **Reproducible**: Complete uv environment management

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| EBM   | 87.73%   | 87.70%    | 87.73% | 87.68%   |
| RF    | 89.09%   | 89.17%    | 89.09% | 89.08%   |

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create uv virtual environment
uv venv .venv

# Activate environment
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate  # On Windows

# Install dependencies
uv pip install pandas numpy scikit-learn matplotlib seaborn gradio interpret shap==0.50.0 xgboost
```

### 2. Train Models

```bash
python train.py
```

This will:
- Load and preprocess the `StressLevelDataset.csv`
- Train both EBM and RandomForest models
- Evaluate performance on test set
- Save models to `models/` directory

### 3. Launch Gradio App

```bash
python main.py
```

Then open your browser to `http://localhost:7860`

## 📁 Project Structure

```
stress_xai/
├── data/
│   └── StressLevelDataset.csv      # Training dataset
├── src/
│   ├── __init__.py
│   ├── config.py                    # Feature-domain mappings & constants
│   ├── data_preprocessing.py        # Data loading & cleaning
│   ├── model_training.py            # EBM & RF training
│   ├── explainability.py            # Attribution & explanation logic
│   └── gradio_app.py                # Interactive web interface
├── models/
│   ├── ebm_model.pkl                # Trained EBM model
│   └── rf_model.pkl                 # Trained RF model
├── train.py                         # Main training script
└── README.md
```

## 🔬 Methodology

### Explainability Pipeline

1. **Prediction**: Model predicts stress level (0=No Stress, 1=Moderate, 2=High)
2. **Feature Attribution**: 
   - EBM: Native feature importance scores
   - RF: SHAP values for faithful explanations
3. **Domain Aggregation**: Sum absolute contributions by domain
4. **Normalization**: Convert to percentages
5. **Explanation Generation**: Create human-readable text

### Example Output

```
Predicted Stress Level: High Stress

Domain-Level Stress Contributions:
- Academic: 46.2%
- Psychological: 28.5%
- Social: 12.8%
- Physiological: 8.3%
- Environmental: 4.2%

Primary Stress Source:
Academic pressure contributes 46.2% of your stress, 
mainly due to Study Load and Academic Performance.
```

## 🎨 Gradio Interface Features

- **Domain-Grouped Inputs**: Organized sliders for all 18 features
- **Real-Time Prediction**: Instant stress level classification
- **Pie Chart Visualization**: Clear domain contribution breakdown
- **Natural Language Explanations**: Actionable insights in plain English

## 🧪 Technical Details

### Models

- **EBM**: Generalized Additive Model with pairwise interactions, providing glass-box interpretability
- **RandomForest**: 100 trees ensemble with SHAP post-hoc explanations

### CPU Compatibility

All models and explainability methods are CPU-optimized:
- No GPU dependencies
- Efficient computation using `n_jobs=-1` for parallel processing
- Fast inference suitable for real-time web applications

### Data

- **Dataset**: `StressLevelDataset.csv` (1,100 samples)
- **Features**: 18 stress indicators across 5 domains
- **Target**: 3-class stress level (0, 1, 2)
- **Split**: 80% train (880), 20% test (220)

## 📝 Usage Example

```python
from src.model_training import load_model
from src.explainability import explain_prediction
import pandas as pd

# Load model
model = load_model("ebm_model.pkl")

# Create input (example values)
X = pd.DataFrame([{
    'anxiety_level': 15, 'depression': 12, 'self_esteem': 18,
    'mental_health_history': 1, 'headache': 3, 'blood_pressure': 2,
    'sleep_quality': 2, 'breathing_problem': 3, 'noise_level': 3,
    'living_conditions': 2, 'safety': 3, 'basic_needs': 3,
    'academic_performance': 2, 'study_load': 4, 
    'teacher_student_relationship': 2, 'peer_pressure': 4,
    'bullying': 3, 'social_support': 2
}])

# Get explanation
result = explain_prediction(model, X, model_type='ebm')

print(f"Prediction: {result['prediction']}")
print(f"Domain Percentages: {result['domain_percentages']}")
print(result['explanation_text'])
```

## 🔍 Validation

The system ensures:
- **Faithful Explanations**: EBM provides inherently interpretable predictions
- **Explanation Stability**: Consistent attributions across similar inputs
- **Domain Validation**: All features correctly mapped to domains
- **No Black-Box Components**: Complete transparency in decision-making

## 📚 Dependencies

- `pandas`: Data manipulation
- `numpy`: Numerical operations
- `scikit-learn`: RandomForest & evaluation metrics
- `interpret`: Explainable Boosting Machine
- `shap`: SHAP values for RandomForest
- `gradio`: Web interface
- `matplotlib`: Visualizations

## 🎓 Citation

Based on the project proposal: "Explainable Stress Attribution Agent (XAI-Centric System)"

## 📄 License

This project is for educational and research purposes.

---

**Built with transparency and interpretability at its core** 🔬✨
