import sys
from pathlib import Path
import pytest

sys.path.append(str(Path(__file__).parent.parent))

from utils import PartitionGenerator, FairnessMetrics, DataLoader, ModelInterface


class TestNeighborhoodPartition:

    @pytest.fixture(scope="class")
    def partition_gen(self, data_loader):
        return PartitionGenerator(data_loader.data)

    @pytest.fixture(scope="class")
    def partitions(self, partition_gen):
        return partition_gen.create_neighborhood_partitions()

    @pytest.fixture(scope="class")
    def predictions(self, partitions, model):
        y_true_dict = {}
        y_pred_dict = {}
        y_proba_dict = {}

        for group_name, partition_df in partitions.items():
            features = partition_df[[col for col in partition_df.columns
                                    if col not in ['Ja', 'Nee', 'checked']]]

            y_true = partition_df['checked'].values
            y_pred = model.predict(features)
            y_proba = model.predict_proba(features)

            y_true_dict[group_name] = y_true
            y_pred_dict[group_name] = y_pred
            y_proba_dict[group_name] = y_proba

        return {
            'y_true': y_true_dict,
            'y_pred': y_pred_dict,
            'y_proba': y_proba_dict
        }

    @pytest.fixture(scope="class")
    def fairness_metrics(self, predictions):
        stat_parity_results = FairnessMetrics.statistical_parity(predictions['y_pred'])
        equalized_odds_results = FairnessMetrics.equalized_odds(
            predictions['y_true'],
            predictions['y_pred']
        )
        avg_risk_scores = FairnessMetrics.average_risk_score(predictions['y_proba'])

        return {
            'statistical_parity': stat_parity_results,
            'equalized_odds': equalized_odds_results,
            'average_risk_scores': avg_risk_scores
        }

    def test_neighborhood_fairness(self, partitions, predictions, fairness_metrics):
        failures = []

        assert len(partitions) > 0, "Neighborhood partitions should exist"
        for group_name, partition_df in partitions.items():
            assert len(partition_df) > 0, f"Partition {group_name} should be non-empty"

        stat_parity_diff = fairness_metrics['statistical_parity']['max_difference']
        if stat_parity_diff > 0.02:
            failures.append(f"Statistical parity difference ({stat_parity_diff:.4f}) exceeds 0.02")

        fpr_diff = fairness_metrics['equalized_odds']['fpr_difference']
        if fpr_diff > 0.02:
            failures.append(f"FPR difference ({fpr_diff:.4f}) exceeds 0.02")

        tpr_diff = fairness_metrics['equalized_odds']['tpr_difference']
        if tpr_diff > 0.10:
            failures.append(f"TPR difference ({tpr_diff:.4f}) exceeds 0.10")

        fprs = fairness_metrics['equalized_odds']['fprs']
        for group, fpr in fprs.items():
            if fpr > 0.20:
                failures.append(f"FPR for {group} ({fpr:.4f}) exceeds 20%")

                assert len(failures) == 0, "\n  ".join(failures)
