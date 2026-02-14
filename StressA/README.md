# Student Stress Diagnostic Agent

A hybrid ML + rule-based system that predicts student stress levels and types, explains contributing factors using SHAP, and provides evidence-based recommendations.

## Features

- **Dual Prediction**: Predicts both stress severity (Low/Medium/High) and stress type (Eustress/Distress/No Stress)
- **Explainable AI**: Uses SHAP to identify and explain key stress contributors
- **Actionable Recommendations**: Provides personalized, evidence-based interventions
- **Interactive UI**: Gradio-based web interface for easy interaction
- **CPU-Only**: Runs entirely on CPU without GPU dependencies

## Installation

```bash
# Install dependencies using uv
uv sync

# Or install with dev dependencies
uv sync --extra dev
```

## Usage

### Train Models

```bash
uv run python main.py train
```

### Evaluate Models

```bash
uv run python main.py evaluate
```

### Launch Gradio App

```bash
uv run python main.py deploy
```

### Run Tests

```bash
uv run pytest tests/ -v
```

## Project Structure

```
stress-diagnostic-agent/
├── data/
│   ├── StressLevelDataset.csv      # Stress severity dataset
│   └── Stress_Dataset.csv          # Stress type dataset
├── src/
│   ├── data_preprocessing.py       # Data loading and preprocessing
│   ├── models.py                   # ML model implementations
│   ├── agent.py                    # Hybrid agent logic
│   ├── rules.py                    # Rule-based recommendation engine
│   ├── evaluation.py               # Model evaluation utilities
│   └── gradio_app.py              # Gradio UI implementation
├── models/                         # Saved trained models
├── tests/                          # Test suite
├── main.py                         # CLI entry point
└── pyproject.toml                 # Project configuration
```

## Models

- **Baseline**: Logistic Regression (sanity check)
- **Stress Level**: RandomForestClassifier (robust, interpretable)
- **Stress Type**: GradientBoostingClassifier (handles non-linearity)

## Datasets

- **StressLevelDataset.csv**: 1,101 samples, 21 features → Stress level (0/1/2)
- **Stress_Dataset.csv**: 843 samples, 25 features → Stress type (Eustress/Distress/No Stress)

## License

MIT
