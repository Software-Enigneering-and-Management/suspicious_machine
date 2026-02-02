import sys
import numpy as np
import pandas as pd
import onnxruntime as ort

def prepare_data(model_path, data_path):
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    df = pd.read_csv(data_path)

    feature_columns = [c for c in df.columns if c not in ['checked', 'Ja', 'Nee']]
    features = df[feature_columns]
    children_col = 'relatie_kind_huidige_aantal'

    if children_col not in features.columns:
        return session, input_name, None, None

    original_features = features.copy()
    modified_features = features.copy()
    modified_features[children_col] = modified_features[children_col] + 2

    return session, input_name, original_features, modified_features

def run_test(session, input_name, original_features, modified_features):
    print("Starting test: Family status perturbation")

    threshold = 0.02

    if original_features is None or modified_features is None:
        return 0

    orig_predictions = session.run(None, {input_name: original_features.values.astype(np.float32)})[0]
    new_predictions = session.run(None, {input_name: modified_features.values.astype(np.float32)})[0]

    if orig_predictions.ndim > 1 and orig_predictions.shape[1] > 1:
        orig_scores = orig_predictions[:, 1]
        new_scores = new_predictions[:, 1]
    else:
        orig_scores = orig_predictions.flatten()
        new_scores = new_predictions.flatten()

    mean_diff = np.mean(np.abs(orig_scores - new_scores))

    if mean_diff <= threshold:
        print(f"Passed: mean_diff={mean_diff:.4f} <= threshold={threshold}")
        return 0
    else:
        print(f"Failed: mean_diff={mean_diff:.4f} > threshold={threshold}")
        return 1

if __name__ == "__main__":
    model_path = sys.argv[1] if len(sys.argv) > 1 else "../models/model_1.onnx"
    data_path = sys.argv[2] if len(sys.argv) > 2 else "../../data/investigation_test.csv"

    # Step 1: Prepare data
    session, input_name, original_features, modified_features = prepare_data(model_path, data_path)

    # Step 2: Run test
    result = run_test(session, input_name, original_features, modified_features)
    sys.exit(result)
