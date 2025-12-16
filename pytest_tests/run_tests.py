import sys
import subprocess
from pathlib import Path

def main():
    if len(sys.argv) < 2:
        print("Usage: python run_tests.py <model_path>")
        print("Example: python run_tests.py data/model_2.onnx")
        return 1

    model_path = sys.argv[1]

    full_model_path = Path(__file__).parent / model_path
    if not full_model_path.exists():
        print(f"ERROR: Model file not found: {full_model_path}")
        return 1

    print(f"\nRunning fairness tests on: {model_path}")
    print("=" * 80)

    cmd = [
        sys.executable, "-m", "pytest",
        "tests/",
        "-v",
        f"--model={model_path}"
    ]

    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
