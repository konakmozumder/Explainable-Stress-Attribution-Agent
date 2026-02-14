"""
Configuration file for Stress XAI System
Defines feature-domain mappings and system constants
"""

# Feature-Domain Mapping (from project proposal)
DOMAIN_MAPPING = {
    'Psychological': [
        'anxiety_level',
        'depression',
        'self_esteem',
        'mental_health_history'
    ],
    'Physiological': [
        'headache',
        'blood_pressure',
        'breathing_problem',
        'sleep_quality'
    ],
    'Academic': [
        'study_load',
        'academic_performance',
        'teacher_student_relationship'
    ],
    'Social': [
        'peer_pressure',
        'bullying',
        'social_support'
    ],
    'Environmental': [
        'noise_level',
        'living_conditions',
        'safety',
        'basic_needs'
    ]
}

# All features in order
ALL_FEATURES = (
    DOMAIN_MAPPING['Psychological'] +
    DOMAIN_MAPPING['Physiological'] +
    DOMAIN_MAPPING['Academic'] +
    DOMAIN_MAPPING['Social'] +
    DOMAIN_MAPPING['Environmental']
)

# Target variable
TARGET = 'stress_level'

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Paths
DATA_PATH = 'data/StressLevelDataset.csv'
MODEL_DIR = 'models'
