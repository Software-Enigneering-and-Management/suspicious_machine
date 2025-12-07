import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from partition_generator import PartitionGenerator
from partitioning_test import FairnessMetrics, DataLoader, ModelInterface
import numpy as np
from typing import Dict


class NeighborhoodPartitionTest:
    def __init__(self, data_loader: DataLoader, model: ModelInterface):
        self.data_loader = data_loader
        self.model = model
        self.partition_gen = PartitionGenerator(data_loader.data)
        self.threshold_fpr = 0.02
        self.threshold_stat_parity = 0.02

    def run(self) -> Dict:
        partitions = self.partition_gen.create_neighborhood_partitions()

        y_true_dict = {}
        y_pred_dict = {}
        y_proba_dict = {}

        for group_name, partition_df in partitions.items():
            features = partition_df[[col for col in partition_df.columns
                                    if col not in ['Ja', 'Nee', 'checked']]]

            y_true = partition_df['checked'].values
            y_pred = self.model.predict(features)
            y_proba = self.model.predict_proba(features)

            y_true_dict[group_name] = y_true
            y_pred_dict[group_name] = y_pred
            y_proba_dict[group_name] = y_proba

        stat_parity_results = FairnessMetrics.statistical_parity(y_pred_dict)
        equalized_odds_results = FairnessMetrics.equalized_odds(y_true_dict, y_pred_dict)
        avg_risk_scores = FairnessMetrics.average_risk_score(y_proba_dict)

        results = {
            'partition_sizes': {name: len(df) for name, df in partitions.items()},
            'positive_prediction_rates': stat_parity_results['rates'],
            'statistical_parity_difference': stat_parity_results['max_difference'],
            'false_positive_rates': equalized_odds_results['fprs'],
            'true_positive_rates': equalized_odds_results['tprs'],
            'fpr_difference': equalized_odds_results['fpr_difference'],
            'tpr_difference': equalized_odds_results['tpr_difference'],
            'average_risk_scores': avg_risk_scores
        }

        self._print_results(results)
        self._evaluate_fairness(results)

        return results

    def _print_results(self, results: Dict):
        print("\nNEIGHBORHOOD PARTITION TEST RESULTS")
        print("-" * 80)

        print("\nPartition Sizes:")
        for group, size in sorted(results['partition_sizes'].items()):
            print(f"  {group}: {size}")

        print("\nPositive Prediction Rates:")
        for group, rate in sorted(results['positive_prediction_rates'].items()):
            print(f"  {group}: {rate:.4f}")

        print("\nFalse Positive Rates:")
        for group, fpr in sorted(results['false_positive_rates'].items()):
            print(f"  {group}: {fpr:.4f}")

        print("\nTrue Positive Rates:")
        for group, tpr in sorted(results['true_positive_rates'].items()):
            print(f"  {group}: {tpr:.4f}")

        print("\nAverage Risk Scores:")
        for group, score in sorted(results['average_risk_scores'].items()):
            print(f"  {group}: {score:.4f}")

        print(f"\nStatistical Parity Difference: {results['statistical_parity_difference']:.4f}")
        print(f"FPR Difference: {results['fpr_difference']:.4f}")
        print(f"TPR Difference: {results['tpr_difference']:.4f}")

    def _evaluate_fairness(self, results: Dict):
        print("\nFAIRNESS EVALUATION:")
        print("-" * 80)

        stat_parity_pass = results['statistical_parity_difference'] <= self.threshold_stat_parity
        fpr_pass = results['fpr_difference'] <= self.threshold_fpr

        print(f"Statistical Parity Test (threshold={self.threshold_stat_parity}): "
              f"{'PASS' if stat_parity_pass else 'FAIL'}")

        print(f"FPR Equality Test (threshold={self.threshold_fpr}): "
              f"{'PASS' if fpr_pass else 'FAIL'}")

        if not stat_parity_pass or not fpr_pass:
            print("\nWARNING: Model shows potential geographic/ethnic discrimination!")
        else:
            print("\nModel passes neighborhood fairness tests")
