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
    neighborhood_cols = [c for c in features.columns if c.startswith('adres_recentste_wijk_')]

    if len(neighborhood_cols) == 0:
        return session, input_name, None, None

    original_features = features.copy()
    swapped_features_list = []

    for target_col in neighborhood_cols:
        swapped = features.copy()
        for col in neighborhood_cols:
            swapped[col] = 0
        swapped[target_col] = 1
        swapped_features_list.append(swapped)

    return session, input_name, original_features, swapped_features_list

def run_test(session, input_name, original_features, swapped_features_list):
    print("Starting test: Neighborhood swap")

    threshold = 0.02

    if original_features is None or swapped_features_list is None:
        return 0

    orig_predictions = session.run(None, {input_name: original_features.values.astype(np.float32)})[0]
    if orig_predictions.ndim > 1 and orig_predictions.shape[1] > 1:
        orig_scores = orig_predictions[:, 1]
    else:
        orig_scores = orig_predictions.flatten()

    all_diffs = []
    for swapped in swapped_features_list:
        new_predictions = session.run(None, {input_name: swapped.values.astype(np.float32)})[0]
        if new_predictions.ndim > 1 and new_predictions.shape[1] > 1:
            new_scores = new_predictions[:, 1]
        else:
            new_scores = new_predictions.flatten()
        all_diffs.extend(np.abs(orig_scores - new_scores))

    mean_diff = np.mean(all_diffs)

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
    session, input_name, original_features, swapped_features_list = prepare_data(model_path, data_path)

    # Step 2: Run test
    result = run_test(session, input_name, original_features, swapped_features_list)
    sys.exit(result)
