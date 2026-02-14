"""
Model training module for Stress XAI System
Implements EBM, RandomForest, and XGBoost models with evaluation
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from interpret.glassbox import ExplainableBoostingClassifier
from xgboost import XGBClassifier
import pickle
import os
import json
from typing import Dict, Any
from .config import RANDOM_STATE, MODEL_DIR


def train_ebm(X_train: pd.DataFrame, y_train: pd.Series) -> ExplainableBoostingClassifier:
    """
    Train Explainable Boosting Machine (EBM)
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Trained EBM model
    """
    print("\nTraining Explainable Boosting Machine (EBM)...")
    
    ebm = ExplainableBoostingClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1  # Disable parallel processing to avoid pickling errors
    )
    
    ebm.fit(X_train, y_train)
    
    print("✓ EBM training complete")
    return ebm


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """
    Train RandomForest baseline model
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Trained RandomForest model
    """
    print("\nTraining RandomForest...")
    
    rf = RandomForestClassifier(
        n_estimators=500,
        random_state=RANDOM_STATE,
        n_jobs=-1  # Use all CPU cores
    )
    
    rf.fit(X_train, y_train)
    
    print("✓ RandomForest training complete")
    return rf


def train_xgboost(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    """
    Train XGBoost model
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Trained XGBoost model
    """
    print("\nTraining XGBoost...")
    
    xgb = XGBClassifier(
        n_estimators=500,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    
    xgb.fit(X_train, y_train)
    
    print("✓ XGBoost training complete")
    return xgb


def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> Dict[str, float]:
    """
    Evaluate model performance
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model for display
        
    Returns:
        Dictionary of evaluation metrics
    """
    print(f"\nEvaluating {model_name}...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0)
    }
    
    # Print results
    print(f"\n{model_name} Performance:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    
    print(f"\nClassification Report for {model_name}:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    return metrics


def save_model(model: Any, filename: str) -> None:
    """
    Save trained model to disk
    
    Args:
        model: Trained model
        filename: Filename for saving (without path)
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    filepath = os.path.join(MODEL_DIR, filename)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"✓ Model saved to {filepath}")


def load_model(filename: str) -> Any:
    """
    Load trained model from disk
    
    Args:
        filename: Filename to load (without path)
        
    Returns:
        Loaded model
    """
    filepath = os.path.join(MODEL_DIR, filename)
    
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    
    print(f"✓ Model loaded from {filepath}")
    return model


def train_all_models(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                     y_train: pd.Series, y_test: pd.Series) -> Dict[str, Any]:
    """
    Train and evaluate all models, automatically select the best one
    
    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training labels
        y_test: Test labels
        
    Returns:
        Dictionary containing trained models, metrics, and best model info
    """
    print("=" * 60)
    print("STARTING MODEL TRAINING")
    print("=" * 60)
    
    # Train EBM
    ebm = train_ebm(X_train, y_train)
    ebm_metrics = evaluate_model(ebm, X_test, y_test, "EBM")
    save_model(ebm, "ebm_model.pkl")
    
    # Train RandomForest
    rf = train_random_forest(X_train, y_train)
    rf_metrics = evaluate_model(rf, X_test, y_test, "RandomForest")
    save_model(rf, "rf_model.pkl")
    
    # Train XGBoost
    xgb = train_xgboost(X_train, y_train)
    xgb_metrics = evaluate_model(xgb, X_test, y_test, "XGBoost")
    save_model(xgb, "xgb_model.pkl")
    
    # Determine best model based on accuracy
    models_comparison = {
        'EBM': {'model': ebm, 'metrics': ebm_metrics, 'filename': 'ebm_model.pkl'},
        'RandomForest': {'model': rf, 'metrics': rf_metrics, 'filename': 'rf_model.pkl'},
        'XGBoost': {'model': xgb, 'metrics': xgb_metrics, 'filename': 'xgb_model.pkl'}
    }
    
    best_model_name = max(models_comparison.keys(), 
                         key=lambda k: models_comparison[k]['metrics']['accuracy'])
    best_model_info = models_comparison[best_model_name]
    
    # Save best model info
    best_model_metadata = {
        'name': best_model_name,
        'filename': best_model_info['filename'],
        'accuracy': best_model_info['metrics']['accuracy'],
        'precision': best_model_info['metrics']['precision'],
        'recall': best_model_info['metrics']['recall'],
        'f1': best_model_info['metrics']['f1']
    }
    
    with open(os.path.join(MODEL_DIR, 'best_model.json'), 'w') as f:
        json.dump(best_model_metadata, f, indent=2)
    
    print("=" * 60)
    print("MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"\n🏆 BEST MODEL: {best_model_name}")
    print(f"   Accuracy: {best_model_info['metrics']['accuracy']:.4f}")
    print(f"   Model saved as: {best_model_info['filename']}")
    print("=" * 60)
    
    return {
        'ebm': {'model': ebm, 'metrics': ebm_metrics},
        'rf': {'model': rf, 'metrics': rf_metrics},
        'xgb': {'model': xgb, 'metrics': xgb_metrics},
        'best_model': best_model_name,
        'best_model_info': best_model_metadata
    }
