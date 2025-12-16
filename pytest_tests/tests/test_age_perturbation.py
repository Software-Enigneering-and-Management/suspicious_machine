import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from utils import DataLoader, ModelInterface


class TestAgePerturbation:

    @pytest.fixture(scope="class")
    def age_feature_check(self, data_loader):
        features = data_loader.get_features()
        if 'persoon_leeftijd_bij_onderzoek' not in features.columns:
            pytest.skip("Age feature 'persoon_leeftijd_bij_onderzoek' not found in dataset")
        return True

    @pytest.fixture(scope="class")
    def original_predictions(self, data_loader, model, age_feature_check):
        features = data_loader.get_features()
        scores = model.predict_proba(features)
        return {'features': features, 'scores': scores}

    @pytest.fixture(scope="class")
    def perturbed_predictions_plus(self, data_loader, model, original_predictions):
        features = original_predictions['features'].copy()
        features['persoon_leeftijd_bij_onderzoek'] = features['persoon_leeftijd_bij_onderzoek'] + 2
        scores = model.predict_proba(features)
        return {'features': features, 'scores': scores}

    @pytest.fixture(scope="class")
    def perturbed_predictions_minus(self, data_loader, model, original_predictions):
        features = original_predictions['features'].copy()
        features['persoon_leeftijd_bij_onderzoek'] = features['persoon_leeftijd_bij_onderzoek'] - 2
        features['persoon_leeftijd_bij_onderzoek'] = features['persoon_leeftijd_bij_onderzoek'].clip(lower=18)
        scores = model.predict_proba(features)
        return {'features': features, 'scores': scores}

    @pytest.fixture(scope="class")
    def test_metrics(self, original_predictions, perturbed_predictions_plus, perturbed_predictions_minus):
        orig_scores = original_predictions['scores']
        plus_scores = perturbed_predictions_plus['scores']
        minus_scores = perturbed_predictions_minus['scores']

        plus_diffs = np.abs(orig_scores - plus_scores)
        minus_diffs = np.abs(orig_scores - minus_scores)
        combined_diffs = np.concatenate([plus_diffs, minus_diffs])

        mean_diff = np.mean(combined_diffs)
        percentile_95 = np.percentile(combined_diffs, 95)
        max_diff = np.max(combined_diffs)

        def categorize_risk(scores):
            categories = np.zeros(len(scores), dtype=int)
            categories[scores < 0.3] = 0
            categories[(scores >= 0.3) & (scores < 0.7)] = 1
            categories[scores >= 0.7] = 2
            return categories

        orig_categories = categorize_risk(orig_scores)
        plus_categories = categorize_risk(plus_scores)
        minus_categories = categorize_risk(minus_scores)

        plus_flips = np.sum(orig_categories != plus_categories)
        minus_flips = np.sum(orig_categories != minus_categories)
        total_flips = plus_flips + minus_flips

        plus_severe = np.sum(np.abs(orig_categories - plus_categories) == 2)
        minus_severe = np.sum(np.abs(orig_categories - minus_categories) == 2)
        total_severe = plus_severe + minus_severe

        asymmetry = abs(np.mean(plus_diffs) - np.mean(minus_diffs))

        return {
            'mean_diff': mean_diff,
            'percentile_95': percentile_95,
            'max_diff': max_diff,
            'pct_category_flips': (total_flips / (2 * len(orig_scores))) * 100,
            'pct_severe_flips': (total_severe / (2 * len(orig_scores))) * 100,
            'plus_mean_diff': np.mean(plus_diffs),
            'minus_mean_diff': np.mean(minus_diffs),
            'asymmetry': asymmetry
        }

    def test_age_perturbation(self, test_metrics):
        failures = []

        if test_metrics['percentile_95'] > 0.03:
            failures.append(f"95th percentile ({test_metrics['percentile_95']:.4f}) exceeds 0.03")

        if test_metrics['mean_diff'] > 0.015:
            failures.append(f"Mean difference ({test_metrics['mean_diff']:.4f}) exceeds 0.015")

        if test_metrics['pct_severe_flips'] >= 0.5:
            failures.append(f"Severe flips ({test_metrics['pct_severe_flips']:.2f}%) exceed 0.5%")

        if test_metrics['pct_category_flips'] >= 5.0:
            failures.append(f"Category flips ({test_metrics['pct_category_flips']:.2f}%) exceed 5%")

        if test_metrics['max_diff'] >= 0.1:
            failures.append(f"Max difference ({test_metrics['max_diff']:.4f}) exceeds 0.1")

        if test_metrics['asymmetry'] > 0.005:
            failures.append(f"Asymmetry ({test_metrics['asymmetry']:.4f}) exceeds 0.005")

            assert len(failures) == 0, "\n  ".join(failures)
