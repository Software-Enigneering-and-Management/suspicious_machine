import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).parent))

from utils import DataLoader, ModelInterface
from tests.demographic_neutralization_test import DemographicNeutralizationTest
from tests.gender_symmetry_test import GenderSymmetryTest
from tests.age_perturbation_test import AgePerturbationTest


def run_metamorphic_tests(data_loader: DataLoader, model: ModelInterface) -> Dict:
    metamorphic_results = {}

    try:
        demo_test = DemographicNeutralizationTest(data_loader, model)
        metamorphic_results['Demographic Neutralization'] = demo_test.run()
    except Exception as e:
        metamorphic_results['Demographic Neutralization'] = {"error": str(e)}

    try:
        gender_swap_test = GenderSymmetryTest(data_loader, model)
        metamorphic_results['Gender Symmetry'] = gender_swap_test.run()
    except Exception as e:
        metamorphic_results['Gender Symmetry'] = {"error": str(e)}

    try:
        age_test = AgePerturbationTest(data_loader, model)
        metamorphic_results['Age Perturbation'] = age_test.run()
    except Exception as e:
        metamorphic_results['Age Perturbation'] = {"error": str(e)}

    return metamorphic_results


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

    results = run_metamorphic_tests(data_loader, model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
