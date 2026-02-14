"""
Main CLI Entry Point for Student Stress Diagnostic Agent

Provides commands for training, evaluation, and deployment.
"""

import sys
import os
import argparse

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


def train_models():
    """Train all models."""
    print("Starting model training...")
    from src.models import ModelTrainer
    from src.data_preprocessing import DataPreprocessor
    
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


def evaluate_models():
    """Evaluate trained models."""
    print("Evaluating models...")
    from src.models import StressLevelModel, StressTypeModel
    from src.data_preprocessing import DataPreprocessor
    
    # Preprocess data
    preprocessor = DataPreprocessor()
    X_train_level, X_test_level, y_train_level, y_test_level, features_level = \
        preprocessor.preprocess_stress_level_dataset()
    X_train_type, X_test_type, y_train_type, y_test_type, features_type = \
        preprocessor.preprocess_stress_type_dataset()
    
    # Load and evaluate stress level model
    level_model = StressLevelModel()
    level_model.load_model()
    level_metrics = level_model.evaluate(X_test_level, y_test_level)
    level_model.print_evaluation(level_metrics)
    
    # Load and evaluate stress type model
    type_model = StressTypeModel()
    type_model.load_model()
    type_metrics = type_model.evaluate(X_test_type, y_test_type)
    type_model.print_evaluation(type_metrics)


def deploy_app(share: bool = False):
    """Launch Gradio application."""
    print("Launching Gradio application...")
    from src.gradio_app import GradioApp
    
    app = GradioApp()
    app.launch(share=share)


def test_agent():
    """Test diagnostic agent with sample data."""
    print("Testing diagnostic agent...")
    from src.agent import DiagnosticAgent
    
    agent = DiagnosticAgent()
    
    # Sample test data
    test_data = {
        'anxiety_level': 18,
        'self_esteem': 12,
        'mental_health_history': 1,
        'depression': 15,
        'headache': 4,
        'blood_pressure': 3,
        'sleep_quality': 1,
        'breathing_problem': 3,
        'noise_level': 4,
        'living_conditions': 2,
        'safety': 2,
        'basic_needs': 2,
        'academic_performance': 2,
        'study_load': 4,
        'teacher_student_relationship': 1,
        'future_career_concerns': 4,
        'social_support': 1,
        'peer_pressure': 4,
        'extracurricular_activities': 4,
        'bullying': 5,
    }
    
    # Run diagnosis
    report = agent.diagnose(test_data)
    
    # Print formatted report
    print(agent.format_report(report))


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Student Stress Diagnostic Agent - CLI"
    )
    parser.add_argument(
        'command',
        choices=['train', 'evaluate', 'deploy', 'test'],
        help='Command to execute'
    )
    parser.add_argument(
        '--share',
        action='store_true',
        help='Create public share link for Gradio app (only for deploy command)'
    )
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_models()
    elif args.command == 'evaluate':
        evaluate_models()
    elif args.command == 'deploy':
        deploy_app(share=args.share)
    elif args.command == 'test':
        test_agent()


if __name__ == "__main__":
    main()
