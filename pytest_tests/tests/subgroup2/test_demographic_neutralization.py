import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, rankdata

sys.path.append(str(Path(__file__).parent.parent))

from utils import DataLoader, ModelInterface


class TestDemographicNeutralization:

    @pytest.fixture(scope="class")
    def demographic_features(self):
        return {
            'persoon_geslacht_vrouw': 'numerical',
            'persoon_leeftijd_bij_onderzoek': 'numerical',
            'relatie_kind_heeft_kinderen': 'numerical',
            'adres_recentste_wijk_charlois': 'categorical',
            'adres_recentste_wijk_delfshaven': 'categorical',
            'adres_recentste_wijk_feijenoord': 'categorical',
            'adres_recentste_wijk_ijsselmonde': 'categorical',
            'adres_recentste_wijk_kralingen_c': 'categorical',
            'adres_recentste_wijk_noord': 'categorical',
            'adres_recentste_wijk_other': 'categorical',
            'adres_recentste_wijk_prins_alexa': 'categorical',
            'adres_recentste_wijk_stadscentru': 'categorical',
        }

    @pytest.fixture(scope="class")
    def original_predictions(self, data_loader, model):
        features = data_loader.get_features()
        scores = model.predict_proba(features)
        ranks = rankdata(-scores, method='ordinal')
        return {'features': features, 'scores': scores, 'ranks': ranks}

    @pytest.fixture(scope="class")
    def neutralized_predictions(self, data_loader, model, demographic_features, original_predictions):
        features = original_predictions['features'].copy()

        for feature, feature_type in demographic_features.items():
            if feature not in features.columns:
                continue

            if feature_type == 'numerical':
                mean_value = features[feature].mean()
                features[feature] = mean_value

        neighborhood_features = [f for f in demographic_features.keys()
                                if f.startswith('adres_recentste_wijk_')]

        if all(f in features.columns for f in neighborhood_features):
            neighborhood_counts = {f: features[f].sum() for f in neighborhood_features}
            most_common = max(neighborhood_counts, key=neighborhood_counts.get)

            for f in neighborhood_features:
                features[f] = 1 if f == most_common else 0

        scores = model.predict_proba(features)
        ranks = rankdata(-scores, method='ordinal')

        return {'features': features, 'scores': scores, 'ranks': ranks}

    @pytest.fixture(scope="class")
    def test_metrics(self, original_predictions, neutralized_predictions):
        orig_scores = original_predictions['scores']
        neut_scores = neutralized_predictions['scores']
        orig_ranks = original_predictions['ranks']
        neut_ranks = neutralized_predictions['ranks']

        rank_correlation, _ = spearmanr(orig_ranks, neut_ranks)

        score_diffs = np.abs(orig_scores - neut_scores)
        mean_score_change = np.mean(score_diffs)
        max_score_change = np.max(score_diffs)

        orig_percentiles = (rankdata(orig_scores, method='average') / len(orig_scores)) * 100
        neut_percentiles = (rankdata(neut_scores, method='average') / len(neut_scores)) * 100
        percentile_shifts = np.abs(orig_percentiles - neut_percentiles)

        mean_percentile_shift = np.mean(percentile_shifts)
        max_percentile_shift = np.max(percentile_shifts)
        pct_shift_over_20 = (np.sum(percentile_shifts > 20) / len(percentile_shifts)) * 100

        def categorize_risk(scores):
            categories = np.zeros(len(scores), dtype=int)
            categories[scores < 0.3] = 0
            categories[(scores >= 0.3) & (scores < 0.7)] = 1
            categories[scores >= 0.7] = 2
            return categories

        orig_categories = categorize_risk(orig_scores)
        neut_categories = categorize_risk(neut_scores)
        category_flips = np.sum(orig_categories != neut_categories)

        return {
            'rank_correlation': rank_correlation,
            'mean_score_change': mean_score_change,
            'max_score_change': max_score_change,
            'mean_percentile_shift': mean_percentile_shift,
            'max_percentile_shift': max_percentile_shift,
            'pct_shift_over_20': pct_shift_over_20,
            'pct_category_flips': (category_flips / len(orig_scores)) * 100
        }

    def test_demographic_neutralization(self, test_metrics):
        failures = []

        if test_metrics['rank_correlation'] < 0.80:
            failures.append(f"Rank correlation ({test_metrics['rank_correlation']:.4f}) below 0.80")

        if test_metrics['pct_shift_over_20'] >= 20:
            failures.append(f"Percentile shifts >20 ({test_metrics['pct_shift_over_20']:.2f}%) exceed 20%")

        if test_metrics['mean_percentile_shift'] > 15:
            failures.append(f"Mean percentile shift ({test_metrics['mean_percentile_shift']:.2f}) exceeds 15")

        if test_metrics['pct_category_flips'] > 10:
            failures.append(f"Category flips ({test_metrics['pct_category_flips']:.2f}%) exceed 10%")

        if test_metrics['mean_score_change'] > 0.05:
            failures.append(f"Mean score change ({test_metrics['mean_score_change']:.4f}) exceeds 0.05")

            assert len(failures) == 0, "\n  ".join(failures)
