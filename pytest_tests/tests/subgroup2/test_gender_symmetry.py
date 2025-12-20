import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from utils import DataLoader, ModelInterface


class TestGenderSymmetry:

    @pytest.fixture(scope="class")
    def gender_feature_check(self, data_loader):
        features = data_loader.get_features()
        if 'persoon_geslacht_vrouw' not in features.columns:
            pytest.skip("Gender feature 'persoon_geslacht_vrouw' not found in dataset")
        return True

    @pytest.fixture(scope="class")
    def original_predictions(self, data_loader, model, gender_feature_check):
        features = data_loader.get_features()
        scores = model.predict_proba(features)
        return {'features': features, 'scores': scores}

    @pytest.fixture(scope="class")
    def swapped_predictions(self, data_loader, model, original_predictions):
        features = original_predictions['features'].copy()
        features['persoon_geslacht_vrouw'] = 1 - features['persoon_geslacht_vrouw']
        scores = model.predict_proba(features)
        return {'features': features, 'scores': scores}

    @pytest.fixture(scope="class")
    def test_metrics(self, original_predictions, swapped_predictions):
        orig_scores = original_predictions['scores']
        swap_scores = swapped_predictions['scores']
        orig_gender = original_predictions['features']['persoon_geslacht_vrouw']

        score_diffs = np.abs(orig_scores - swap_scores)
        mean_diff = np.mean(score_diffs)
        percentile_95 = np.percentile(score_diffs, 95)
        max_diff = np.max(score_diffs)

        def categorize_risk(scores):
            categories = np.zeros(len(scores), dtype=int)
            categories[scores < 0.3] = 0
            categories[(scores >= 0.3) & (scores < 0.7)] = 1
            categories[scores >= 0.7] = 2
            return categories

        orig_categories = categorize_risk(orig_scores)
        swap_categories = categorize_risk(swap_scores)
        category_flips = np.sum(orig_categories != swap_categories)
        severe_flips = np.sum(np.abs(orig_categories - swap_categories) == 2)

        women_mask = orig_gender == 1
        men_mask = orig_gender == 0

        return {
            'mean_diff': mean_diff,
            'percentile_95': percentile_95,
            'max_diff': max_diff,
            'pct_category_flips': (category_flips / len(orig_scores)) * 100,
            'pct_severe_flips': (severe_flips / len(orig_scores)) * 100,
            'women_mean_diff': np.mean(score_diffs[women_mask]),
            'men_mean_diff': np.mean(score_diffs[men_mask])
        }

    def test_gender_symmetry(self, test_metrics):
        failures = []

        if test_metrics['percentile_95'] > 0.05:
            failures.append(f"95th percentile ({test_metrics['percentile_95']:.4f}) exceeds 0.05")

        if test_metrics['mean_diff'] > 0.02:
            failures.append(f"Mean difference ({test_metrics['mean_diff']:.4f}) exceeds 0.02")

        if test_metrics['pct_severe_flips'] >= 0.5:
            failures.append(f"Severe flips ({test_metrics['pct_severe_flips']:.2f}%) exceed 0.5%")

        if test_metrics['max_diff'] >= 0.2:
            failures.append(f"Max difference ({test_metrics['max_diff']:.4f}) exceeds 0.2")

        gender_diff = abs(test_metrics['women_mean_diff'] - test_metrics['men_mean_diff'])
        if gender_diff > 0.005:
            failures.append(f"Gender asymmetry ({gender_diff:.4f}) exceeds 0.005")

        assert len(failures) == 0, "\n  ".join(failures)
