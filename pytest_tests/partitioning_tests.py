import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).parent))

from utils import DataLoader, ModelInterface
from tests.gender_parititon_test import GenderPartitionTest
from tests.family_status_test import FamilyStatusPartitionTest
from tests.neighborhood_test import NeighborhoodPartitionTest


def run_partitioning_tests(data_loader: DataLoader, model: ModelInterface) -> Dict:
    partition_results = {}

    try:
        gender_test = GenderPartitionTest(data_loader, model)
        partition_results['gender'] = gender_test.run()
    except Exception as e:
        partition_results['gender'] = {"error": str(e)}

    try:
        family_test = FamilyStatusPartitionTest(data_loader, model)
        partition_results['family_status'] = family_test.run()
    except Exception as e:
        partition_results['family_status'] = {"error": str(e)}

    try:
        neighborhood_test = NeighborhoodPartitionTest(data_loader, model)
        partition_results['neighborhood'] = neighborhood_test.run()
    except Exception as e:
        partition_results['neighborhood'] = {"error": str(e)}

    return partition_results


def main():
    data_path = Path(__file__).parent / 'data' / 'investigation_train_large_checked.csv'
    model_path = Path(__file__).parent / 'data' / 'rotterdam_model.onnx'

    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}")
        return 1

    if not model_path.exists():
        print(f"ERROR: Model file not found: {model_path}")
        return 1

    data_loader = DataLoader(str(data_path))
    data_loader.load_csv()

    model = ModelInterface(str(model_path))
    model.load_onnx_model()

    results = run_partitioning_tests(data_loader, model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
