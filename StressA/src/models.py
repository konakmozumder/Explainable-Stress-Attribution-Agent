"""
Model Training Module for Student Stress Diagnostic Agent

Implements baseline and final models as specified in the proposal:
- Baseline: Logistic Regression
- Stress Level: RandomForestClassifier
- Stress Type: GradientBoostingClassifier
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, 
    confusion_matrix, roc_auc_score
)
import joblib
import os
from typing import Tuple, Dict
import matplotlib.pyplot as plt
import seaborn as sns


class BaseModel:
    """Base class for all models."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        self.is_trained = False
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train the model."""
        print(f"\nTraining {self.model_name}...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print(f"{self.model_name} training complete!")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError(f"{self.model_name} has not been trained yet!")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        if not self.is_trained:
            raise ValueError(f"{self.model_name} has not been trained yet!")
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate model performance."""
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_macro': f1_score(y_test, y_pred, average='macro'),
            'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred)
        }
        
        # Calculate ROC-AUC for binary classification
        if len(np.unique(y_test)) == 2:
            metrics['roc_auc'] = roc_auc_score(y_test, y_proba[:, 1])
        else:
            # For multiclass, use ovr strategy
            try:
                metrics['roc_auc'] = roc_auc_score(
                    y_test, y_proba, multi_class='ovr', average='weighted'
                )
            except:
                metrics['roc_auc'] = None
        
        return metrics
    
    def print_evaluation(self, metrics: Dict):
        """Print evaluation metrics."""
        print(f"\n{'='*80}")
        print(f"{self.model_name} - Evaluation Results")
        print(f"{'='*80}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"F1-Score (Macro): {metrics['f1_macro']:.4f}")
        print(f"F1-Score (Weighted): {metrics['f1_weighted']:.4f}")
        if metrics['roc_auc'] is not None:
            print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"\nConfusion Matrix:\n{metrics['confusion_matrix']}")
        print(f"\nClassification Report:\n{metrics['classification_report']}")
    
    def save_model(self, save_dir: str = "models"):
        """Save trained model."""
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"{self.model_name}.pkl")
        joblib.dump(self.model, model_path)
        print(f"Model saved to {model_path}")
    
    def load_model(self, save_dir: str = "models"):
        """Load trained model."""
        model_path = os.path.join(save_dir, f"{self.model_name}.pkl")
        self.model = joblib.load(model_path)
        self.is_trained = True
        print(f"Model loaded from {model_path}")
    
    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """Get feature importance (for tree-based models)."""
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            return importance_df
        else:
            print(f"{self.model_name} does not support feature importance.")
            return None


class BaselineModel(BaseModel):
    """Logistic Regression baseline model."""
    
    def __init__(self, model_name: str = "baseline_logistic", max_iter: int = 1000):
        super().__init__(model_name)
        self.model = LogisticRegression(
            max_iter=max_iter,
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        )


class StressLevelModel(BaseModel):
    """RandomForestClassifier for stress level prediction."""
    
    def __init__(self, model_name: str = "stress_level_rf", 
                 n_estimators: int = 100, max_depth: int = 10):
        super().__init__(model_name)
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1,  # Use all CPU cores
            verbose=0
        )


class StressTypeModel(BaseModel):
    """GradientBoostingClassifier for stress type prediction."""
    
    def __init__(self, model_name: str = "stress_type_gb",
                 n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 5):
        super().__init__(model_name)
        self.model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=42,
            verbose=0
        )


class ModelTrainer:
    """Orchestrates model training and evaluation."""
    
    def __init__(self):
        self.models = {}
        self.metrics = {}
    
    def train_stress_level_models(self, X_train, X_test, y_train, y_test, 
                                  feature_names: list):
        """Train both baseline and final models for stress level prediction."""
        print("\n" + "="*80)
        print("TRAINING STRESS LEVEL MODELS")
        print("="*80)
        
        # Save feature names for stress level model
        joblib.dump(feature_names, "models/feature_names_level.pkl")
        print(f"Saved {len(feature_names)} feature names for stress level model")
        
        # Baseline model
        baseline = BaselineModel("baseline_stress_level")
        baseline.train(X_train, y_train)
        baseline_metrics = baseline.evaluate(X_test, y_test)
        baseline.print_evaluation(baseline_metrics)
        baseline.save_model()
        
        self.models['baseline_stress_level'] = baseline
        self.metrics['baseline_stress_level'] = baseline_metrics
        
        # Final model (RandomForest)
        rf_model = StressLevelModel("stress_level_rf")
        rf_model.train(X_train, y_train)
        rf_metrics = rf_model.evaluate(X_test, y_test)
        rf_model.print_evaluation(rf_metrics)
        rf_model.save_model()
        
        # Print feature importance
        importance_df = rf_model.get_feature_importance(feature_names)
        if importance_df is not None:
            print(f"\nTop 10 Most Important Features:")
            print(importance_df.head(10))
        
        self.models['stress_level_rf'] = rf_model
        self.metrics['stress_level_rf'] = rf_metrics
        
        # Compare models
        print(f"\n{'='*80}")
        print("MODEL COMPARISON - Stress Level")
        print(f"{'='*80}")
        print(f"Baseline Accuracy: {baseline_metrics['accuracy']:.4f}")
        print(f"RandomForest Accuracy: {rf_metrics['accuracy']:.4f}")
        print(f"Improvement: {(rf_metrics['accuracy'] - baseline_metrics['accuracy']):.4f}")
    
    def train_stress_type_models(self, X_train, X_test, y_train, y_test,
                                 feature_names: list):
        """Train both baseline and final models for stress type prediction."""
        print("\n" + "="*80)
        print("TRAINING STRESS TYPE MODELS")
        print("="*80)
        
        # Save feature names for stress type model
        joblib.dump(feature_names, "models/feature_names_type.pkl")
        print(f"Saved {len(feature_names)} feature names for stress type model")
        
        # Baseline model
        baseline = BaselineModel("baseline_stress_type")
        baseline.train(X_train, y_train)
        baseline_metrics = baseline.evaluate(X_test, y_test)
        baseline.print_evaluation(baseline_metrics)
        baseline.save_model()
        
        self.models['baseline_stress_type'] = baseline
        self.metrics['baseline_stress_type'] = baseline_metrics
        
        # Final model (GradientBoosting)
        gb_model = StressTypeModel("stress_type_gb")
        gb_model.train(X_train, y_train)
        gb_metrics = gb_model.evaluate(X_test, y_test)
        gb_model.print_evaluation(gb_metrics)
        gb_model.save_model()
        
        # Print feature importance
        importance_df = gb_model.get_feature_importance(feature_names)
        if importance_df is not None:
            print(f"\nTop 10 Most Important Features:")
            print(importance_df.head(10))
        
        self.models['stress_type_gb'] = gb_model
        self.metrics['stress_type_gb'] = gb_metrics
        
        # Compare models
        print(f"\n{'='*80}")
        print("MODEL COMPARISON - Stress Type")
        print(f"{'='*80}")
        print(f"Baseline Accuracy: {baseline_metrics['accuracy']:.4f}")
        print(f"GradientBoosting Accuracy: {gb_metrics['accuracy']:.4f}")
        print(f"Improvement: {(gb_metrics['accuracy'] - baseline_metrics['accuracy']):.4f}")
    
    def plot_confusion_matrices(self, save_dir: str = "models"):
        """Plot confusion matrices for all models."""
        os.makedirs(save_dir, exist_ok=True)
        
        for model_name, metrics in self.metrics.items():
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                metrics['confusion_matrix'], 
                annot=True, 
                fmt='d', 
                cmap='Blues',
                cbar=True
            )
            plt.title(f'Confusion Matrix - {model_name}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            
            plot_path = os.path.join(save_dir, f"{model_name}_confusion_matrix.png")
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Confusion matrix saved to {plot_path}")


if __name__ == "__main__":
    # Import preprocessing module
    from data_preprocessing import DataPreprocessor
    
    # Preprocess data
    preprocessor = DataPreprocessor()
    
    # Stress Level Dataset
    X_train_level, X_test_level, y_train_level, y_test_level, features_level = \
        preprocessor.preprocess_stress_level_dataset()
    
    # Stress Type Dataset
    X_train_type, X_test_type, y_train_type, y_test_type, features_type = \
        preprocessor.preprocess_stress_type_dataset()
    
    # Save preprocessor
    preprocessor.save_preprocessor()
    
    # Train models
    trainer = ModelTrainer()
    
    # Train stress level models
    trainer.train_stress_level_models(
        X_train_level, X_test_level, y_train_level, y_test_level, features_level
    )
    
    # Train stress type models
    trainer.train_stress_type_models(
        X_train_type, X_test_type, y_train_type, y_test_type, features_type
    )
    
    # Plot confusion matrices
    trainer.plot_confusion_matrices()
    
    print("\n" + "="*80)
    print("MODEL TRAINING COMPLETE")
    print("="*80)
