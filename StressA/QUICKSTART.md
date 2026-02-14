# Quick Start Guide

## 🚀 Getting Started

### 1. Train the Models (First Time Only)

```bash
uv run python main.py train
```

This will:
- Preprocess both datasets
- Train 4 models (2 baselines + 2 final models)
- Save models to `models/` directory
- Generate confusion matrices
- Takes ~2-3 minutes

### 2. Launch the Gradio App

```bash
uv run python main.py deploy
```

This will:
- Start the web application
- Open at http://127.0.0.1:7860
- Ready to diagnose stress!

### 3. Use the Application

1. **Adjust the sliders** to reflect your current state
2. **Click "Diagnose"** to get your assessment
3. **Review results:**
   - Stress Level (Low/Medium/High)
   - Stress Type (Eustress/Distress/No Stress)
   - Top Contributing Factors
   - Personalized Recommendations

---

## 📊 Available Commands

| Command | Description |
|---------|-------------|
| `uv run python main.py train` | Train all models |
| `uv run python main.py evaluate` | Evaluate model performance |
| `uv run python main.py deploy` | Launch Gradio app |
| `uv run python main.py deploy --share` | Launch with public URL |
| `uv run python main.py test` | Test agent with sample data |

---

## 📁 Project Structure

```
StressA/
├── data/                    # Datasets
├── src/                     # Source code
│   ├── data_preprocessing.py
│   ├── models.py
│   ├── agent.py
│   ├── rules.py
│   └── gradio_app.py
├── models/                  # Trained models (created after training)
├── main.py                  # CLI entry point
└── pyproject.toml          # Dependencies
```

---

## ⚙️ System Requirements

- **Python:** 3.10+
- **CPU:** Any modern CPU (no GPU required)
- **RAM:** 4GB minimum
- **Disk:** ~50MB for models

---

## 🎯 Features

✅ Dual prediction (stress level + type)
✅ Feature importance explanations
✅ Evidence-based recommendations
✅ Interactive web interface
✅ CPU-only execution
✅ Reproducible environment

---

## 🔧 Troubleshooting

**Models not found?**
- Run `uv run python main.py train` first

**Port already in use?**
- Gradio will automatically find an available port

**Dependencies missing?**
- Run `uv sync` to reinstall

---

## 📖 Documentation

- Full walkthrough: See `walkthrough.md` in artifacts
- Implementation plan: See `implementation_plan.md` in artifacts
- Code documentation: Inline docstrings in all modules

---

## 🎓 About

This system uses:
- **RandomForest** for stress level prediction
- **GradientBoosting** for stress type classification
- **Feature Importance** for explanations
- **Rule-Based Engine** for recommendations

**Disclaimer:** This tool is for educational purposes only and should not replace professional medical advice.
