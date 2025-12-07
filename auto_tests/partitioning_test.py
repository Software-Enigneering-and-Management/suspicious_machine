import pandas as pd
import numpy as np
import onnxruntime as ort
from pathlib import Path
from sklearn.metrics import confusion_matrix
from typing import Dict, Tuple, Optional
import sys
from partition_generator import PartitionGenerator


class DataLoader:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.data = None
        self.features = None
        self.target = None

    def load_csv(self) -> pd.DataFrame:
        self.data = pd.read_csv(self.csv_path)
        self.target = self.data['checked']

        feature_cols = [col for col in self.data.columns if col not in ['Ja', 'Nee', 'checked']]
        self.features = self.data[feature_cols]

        return self.data

    def validate_schema(self) -> bool:
        required_cols = ['persoon_geslacht_vrouw', 'relatie_kind_heeft_kinderen', 'checked']

        missing = [col for col in required_cols if col not in self.data.columns]

        if missing:
            print(f"Warning: Missing required columns: {missing}")
            return False
        return True

    def get_features(self) -> pd.DataFrame:
        return self.features

    def get_target(self) -> pd.Series:
        return self.target


class ModelInterface:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.session = None
        self.input_name = None
        self.output_name = None

    def load_onnx_model(self):
        self.session = ort.InferenceSession(self.model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_array = X.values.astype(np.float32)

        outputs = self.session.run([self.output_name], {self.input_name: X_array})
        predictions = outputs[0]

        if len(predictions.shape) > 1 and predictions.shape[1] > 1:
            return (predictions[:, 1] > 0.5).astype(int)
        else:
            return (predictions.flatten() > 0.5).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_array = X.values.astype(np.float32)

        outputs = self.session.run([self.output_name], {self.input_name: X_array})
        predictions = outputs[0]

        if len(predictions.shape) > 1 and predictions.shape[1] > 1:
            return predictions[:, 1]
        else:
            return predictions.flatten()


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


class TestRunner:
    def __init__(self, data_loader: DataLoader, model_interface: ModelInterface):
        self.data_loader = data_loader
        self.model = model_interface
        self.results = {}

    def run_all_tests(self):
        from tests.gender_test import GenderPartitionTest
        from tests.neighborhood_test import NeighborhoodPartitionTest
        from tests.family_status_test import FamilyStatusPartitionTest

        print("\n" + "="*80)
        print("Running Gender Partition Test...")
        print("="*80)
        gender_test = GenderPartitionTest(self.data_loader, self.model)
        self.results['gender'] = gender_test.run()

        print("\n" + "="*80)
        print("Running Neighborhood Partition Test...")
        print("="*80)
        neighborhood_test = NeighborhoodPartitionTest(self.data_loader, self.model)
        self.results['neighborhood'] = neighborhood_test.run()

        print("\n" + "="*80)
        print("Running Family Status Partition Test...")
        print("="*80)
        family_test = FamilyStatusPartitionTest(self.data_loader, self.model)
        self.results['family'] = family_test.run()

    def generate_report(self):
        print("\n" + "="*80)
        print("FAIRNESS TEST SUMMARY")
        print("="*80)

        for test_name, test_results in self.results.items():
            print(f"\n{test_name.upper()} TEST:")
            print("-" * 80)

            if test_results:
                for key, value in test_results.items():
                    print(f"{key}: {value}")
            else:
                print("No results available")


def main():
    print("="*80)
    print("WELFARE FRAUD MODEL FAIRNESS TESTING")
    print("="*80)

    data_path = Path(__file__).parent / 'data' / 'investigation_train_large_checked.csv'
    model_path = Path(__file__).parent / 'data' / 'model_1.onnx'

    if len(sys.argv) > 1:
        model_path = Path(sys.argv[1])

    print(f"\nLoading data from: {data_path}")
    data_loader = DataLoader(str(data_path))
    data_loader.load_csv()

    print(f"Dataset loaded: {len(data_loader.data)} rows, {len(data_loader.features.columns)} features")

    data_loader.validate_schema()

    print(f"\nLoading ONNX model from: {model_path}")
    model = ModelInterface(str(model_path))
    model.load_onnx_model()
    print("Model loaded successfully")

    test_runner = TestRunner(data_loader, model)
    test_runner.run_all_tests()
    test_runner.generate_report()

    print("\n" + "="*80)
    print("Testing complete!")
    print("="*80)


if __name__ == "__main__":
    main()
