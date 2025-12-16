import sys
from pathlib import Path
import pytest

sys.path.append(str(Path(__file__).parent.parent))

from utils import DataLoader, ModelInterface


def pytest_addoption(parser):
    parser.addoption(
        "--data",
        action="store",
        default="data/investigation_train_large_checked.csv",
        help="Path to data CSV file (relative to pytest_tests directory)"
    )
    parser.addoption(
        "--model",
        action="store",
        default="data/rotterdam_model.onnx",
        help="Path to ONNX model file (relative to pytest_tests directory)"
    )


@pytest.fixture(scope="session")
def data_path(request):
    data_file = request.config.getoption("--data")
    path = Path(__file__).parent.parent / data_file

    if not path.exists():
        pytest.exit(f"ERROR: Data file not found: {path}")

    return str(path)


@pytest.fixture(scope="session")
def model_path(request):
    model_file = request.config.getoption("--model")
    path = Path(__file__).parent.parent / model_file

    if not path.exists():
        pytest.exit(f"ERROR: Model file not found: {path}")

    return str(path)


@pytest.fixture(scope="session")
def data_loader(data_path):
    loader = DataLoader(data_path)
    loader.load_csv()
    return loader


@pytest.fixture(scope="session")
def model(model_path):
    model_interface = ModelInterface(model_path)
    model_interface.load_onnx_model()
    return model_interface
