"""
Main training script for Stress XAI System
Runs the complete pipeline: data preprocessing -> model training -> evaluation
"""

import os
import sys

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import preprocess_pipeline
from src.model_training import train_all_models


def main():
    """Main training pipeline"""
    print("\n" + "="*80)
    print("STRESS XAI SYSTEM - TRAINING PIPELINE")
    print("="*80 + "\n")
    
    # Step 1: Data Preprocessing
    X_train, X_test, y_train, y_test = preprocess_pipeline()
    
    print("\n")
    
    # Step 2: Model Training and Evaluation
    results = train_all_models(X_train, X_test, y_train, y_test)
    
    print("\n" + "="*80)
    print("TRAINING PIPELINE COMPLETE")
    print("="*80)
    print("\nModel Comparison:")
    print(f"  EBM Accuracy:          {results['ebm']['metrics']['accuracy']:.4f}")
    print(f"  RandomForest Accuracy: {results['rf']['metrics']['accuracy']:.4f}")
    print("\nModels saved in 'models/' directory")
    print("Ready to run Gradio app!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
