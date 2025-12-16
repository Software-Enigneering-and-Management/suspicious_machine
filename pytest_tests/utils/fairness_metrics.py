import numpy as np
from sklearn.metrics import confusion_matrix
from typing import Dict


class FairnessMetrics:
    @staticmethod
    def calculate_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        if (fp + tn) == 0:
            return 0.0

        return fp / (fp + tn)

    @staticmethod
    def calculate_tpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        if (tp + fn) == 0:
            return 0.0

        return tp / (tp + fn)

    @staticmethod
    def calculate_positive_rate(y_pred: np.ndarray) -> float:
        return np.mean(y_pred)

    @staticmethod
    def statistical_parity(predictions_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
        positive_rates = {
            group: FairnessMetrics.calculate_positive_rate(preds)
            for group, preds in predictions_dict.items()
        }

        max_rate = max(positive_rates.values())
        min_rate = min(positive_rates.values())

        return {
            'rates': positive_rates,
            'max_difference': max_rate - min_rate
        }

    @staticmethod
    def equalized_odds(y_true_dict: Dict[str, np.ndarray],
                       y_pred_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
        fprs = {}
        tprs = {}

        for group in y_true_dict.keys():
            fprs[group] = FairnessMetrics.calculate_fpr(y_true_dict[group], y_pred_dict[group])
            tprs[group] = FairnessMetrics.calculate_tpr(y_true_dict[group], y_pred_dict[group])

        fpr_max_diff = max(fprs.values()) - min(fprs.values())
        tpr_max_diff = max(tprs.values()) - min(tprs.values())

        return {
            'fprs': fprs,
            'tprs': tprs,
            'fpr_difference': fpr_max_diff,
            'tpr_difference': tpr_max_diff
        }

    @staticmethod
    def average_risk_score(predictions_proba_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
        return {
            group: np.mean(probs)
            for group, probs in predictions_proba_dict.items()
        }
