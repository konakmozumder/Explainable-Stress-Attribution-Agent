"""
Rule-Based Recommendation Engine for Student Stress Diagnostic Agent

Maps stress factors to evidence-based interventions and recommendations.
"""

from typing import List, Dict
import pandas as pd


class RecommendationRule:
    """Represents a single recommendation rule."""
    
    def __init__(self, condition: str, recommendation: str, priority: int = 1):
        self.condition = condition
        self.recommendation = recommendation
        self.priority = priority  # Higher priority = more important


class RuleEngine:
    """Rule-based recommendation system."""
    
    def __init__(self):
        self.rules = self._initialize_rules()
    
    def _initialize_rules(self) -> Dict[str, List[RecommendationRule]]:
        """Initialize evidence-based recommendation rules."""
        rules = {
            # Anxiety-related rules
            'anxiety': [
                RecommendationRule(
                    'high_anxiety',
                    "Practice deep breathing exercises (4-7-8 technique): Inhale for 4 seconds, hold for 7, exhale for 8. Repeat 3-4 times daily.",
                    priority=5
                ),
                RecommendationRule(
                    'high_anxiety',
                    "Try progressive muscle relaxation: Tense and release each muscle group for 5 seconds, starting from toes to head.",
                    priority=4
                ),
                RecommendationRule(
                    'high_anxiety',
                    "Consider mindfulness meditation apps (Headspace, Calm) for 10 minutes daily to reduce anxiety symptoms.",
                    priority=3
                ),
            ],
            
            # Sleep-related rules
            'sleep': [
                RecommendationRule(
                    'poor_sleep',
                    "Establish a consistent sleep schedule: Go to bed and wake up at the same time daily, even on weekends.",
                    priority=5
                ),
                RecommendationRule(
                    'poor_sleep',
                    "Create a bedtime routine: Avoid screens 1 hour before bed, dim lights, and engage in relaxing activities.",
                    priority=4
                ),
                RecommendationRule(
                    'poor_sleep',
                    "Limit caffeine intake after 2 PM and avoid heavy meals 3 hours before bedtime.",
                    priority=3
                ),
            ],
            
            # Academic pressure rules
            'academic': [
                RecommendationRule(
                    'high_academic_load',
                    "Use the Pomodoro Technique: Study for 25 minutes, then take a 5-minute break. Repeat 4 times, then take a longer break.",
                    priority=5
                ),
                RecommendationRule(
                    'high_academic_load',
                    "Break large tasks into smaller, manageable chunks. Create a weekly study schedule with specific goals.",
                    priority=4
                ),
                RecommendationRule(
                    'high_academic_load',
                    "Prioritize tasks using the Eisenhower Matrix: Urgent-Important, Important-Not Urgent, etc.",
                    priority=3
                ),
            ],
            
            # Social support rules
            'social': [
                RecommendationRule(
                    'low_social_support',
                    "Join student support groups or clubs related to your interests to build social connections.",
                    priority=4
                ),
                RecommendationRule(
                    'low_social_support',
                    "Schedule regular check-ins with friends or family members, even if just a quick call or text.",
                    priority=3
                ),
                RecommendationRule(
                    'low_social_support',
                    "Consider peer counseling or mentorship programs available at your institution.",
                    priority=3
                ),
            ],
            
            # Physical health rules
            'physical': [
                RecommendationRule(
                    'physical_symptoms',
                    "Engage in regular physical activity: 30 minutes of moderate exercise (walking, jogging, yoga) 3-5 times per week.",
                    priority=5
                ),
                RecommendationRule(
                    'physical_symptoms',
                    "If experiencing persistent headaches or physical symptoms, consult a healthcare provider for evaluation.",
                    priority=5
                ),
                RecommendationRule(
                    'physical_symptoms',
                    "Stay hydrated: Drink at least 8 glasses of water daily and maintain a balanced diet.",
                    priority=3
                ),
            ],
            
            # Mental health rules
            'mental_health': [
                RecommendationRule(
                    'depression_symptoms',
                    "Seek professional help from a counselor or therapist. Most universities offer free counseling services.",
                    priority=5
                ),
                RecommendationRule(
                    'depression_symptoms',
                    "Practice gratitude journaling: Write down 3 things you're grateful for each day.",
                    priority=3
                ),
                RecommendationRule(
                    'depression_symptoms',
                    "Engage in activities you enjoy, even if you don't feel like it. Start small and build up gradually.",
                    priority=3
                ),
            ],
            
            # Environmental rules
            'environment': [
                RecommendationRule(
                    'poor_environment',
                    "Create a dedicated study space that is quiet, well-lit, and free from distractions.",
                    priority=4
                ),
                RecommendationRule(
                    'poor_environment',
                    "If living conditions are stressful, explore campus housing options or roommate mediation services.",
                    priority=4
                ),
                RecommendationRule(
                    'poor_environment',
                    "Use noise-canceling headphones or white noise apps if you're in a noisy environment.",
                    priority=2
                ),
            ],
            
            # Time management rules
            'time_management': [
                RecommendationRule(
                    'poor_time_management',
                    "Use a planner or digital calendar to track assignments, deadlines, and commitments.",
                    priority=4
                ),
                RecommendationRule(
                    'poor_time_management',
                    "Learn to say 'no' to non-essential commitments to avoid overextending yourself.",
                    priority=3
                ),
                RecommendationRule(
                    'poor_time_management',
                    "Schedule regular breaks and leisure time to prevent burnout.",
                    priority=3
                ),
            ],
        }
        
        return rules
    
    def get_recommendations(self, stress_factors: List[str], max_recommendations: int = 5) -> List[str]:
        """
        Get personalized recommendations based on identified stress factors.
        
        Args:
            stress_factors: List of stress factor categories (e.g., ['anxiety', 'sleep', 'academic'])
            max_recommendations: Maximum number of recommendations to return
            
        Returns:
            List of recommendation strings, sorted by priority
        """
        all_recommendations = []
        
        for factor in stress_factors:
            if factor in self.rules:
                for rule in self.rules[factor]:
                    all_recommendations.append((rule.priority, rule.recommendation))
        
        # Sort by priority (descending) and remove duplicates
        all_recommendations = sorted(set(all_recommendations), key=lambda x: x[0], reverse=True)
        
        # Return top N recommendations
        return [rec[1] for rec in all_recommendations[:max_recommendations]]
    
    def map_features_to_factors(self, feature_importance: pd.DataFrame, 
                                threshold: float = 0.05) -> List[str]:
        """
        Map important features to stress factor categories.
        
        Args:
            feature_importance: DataFrame with 'feature' and 'importance' columns
            threshold: Minimum importance threshold to consider
            
        Returns:
            List of stress factor categories
        """
        factors = []
        
        # Get top important features
        top_features = feature_importance[
            feature_importance['importance'] >= threshold
        ]['feature'].tolist()
        
        # Map features to categories
        for feature in top_features:
            feature_lower = feature.lower()
            
            if any(keyword in feature_lower for keyword in ['anxiety', 'tension', 'worry']):
                factors.append('anxiety')
            
            if any(keyword in feature_lower for keyword in ['sleep', 'insomnia', 'rest']):
                factors.append('sleep')
            
            if any(keyword in feature_lower for keyword in ['academic', 'study', 'workload', 'exam', 'performance']):
                factors.append('academic')
            
            if any(keyword in feature_lower for keyword in ['social', 'peer', 'friend', 'lonely', 'isolated']):
                factors.append('social')
            
            if any(keyword in feature_lower for keyword in ['headache', 'blood_pressure', 'breathing', 'physical', 'health']):
                factors.append('physical')
            
            if any(keyword in feature_lower for keyword in ['depression', 'sad', 'mood', 'mental_health']):
                factors.append('mental_health')
            
            if any(keyword in feature_lower for keyword in ['living', 'environment', 'noise', 'safety', 'hostel']):
                factors.append('environment')
            
            if any(keyword in feature_lower for keyword in ['time', 'extracurricular', 'activities']):
                factors.append('time_management')
        
        # Remove duplicates while preserving order
        seen = set()
        unique_factors = []
        for factor in factors:
            if factor not in seen:
                seen.add(factor)
                unique_factors.append(factor)
        
        return unique_factors


if __name__ == "__main__":
    # Test rule engine
    engine = RuleEngine()
    
    # Test with sample stress factors
    test_factors = ['anxiety', 'sleep', 'academic']
    recommendations = engine.get_recommendations(test_factors, max_recommendations=5)
    
    print("Test Recommendations:")
    for i, rec in enumerate(recommendations, 1):
        print(f"{i}. {rec}")
    
    # Test feature mapping
    test_features = pd.DataFrame({
        'feature': ['anxiety_level', 'sleep_quality', 'academic_performance', 'headache'],
        'importance': [0.15, 0.12, 0.10, 0.08]
    })
    
    mapped_factors = engine.map_features_to_factors(test_features, threshold=0.05)
    print(f"\nMapped Factors: {mapped_factors}")
