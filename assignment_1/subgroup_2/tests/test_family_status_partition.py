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
        return session, input_name, None

    partitions = {
        'no_children': features[df[children_col] == 0].copy(),
        'one_or_two': features[(df[children_col] >= 1) & (df[children_col] <= 2)].copy(),
        'more_than_two': features[df[children_col] > 2].copy()
    }

    return session, input_name, partitions

def run_test(session, input_name, partitions):
    print("Starting test: Family status partition")

    threshold = 0.05

    if partitions is None:
        return 0

    rates = {}
    for name, part in partitions.items():
        if len(part) > 0:
            predictions = session.run(None, {input_name: part.values.astype(np.float32)})[0]
            if predictions.ndim > 1 and predictions.shape[1] > 1:
                predictions = (predictions[:, 1] > 0.5).astype(int)
            else:
                predictions = (predictions.flatten() > 0.5).astype(int)
            rates[name] = np.mean(predictions)

    if len(rates) < 2:
        return 0

    groups = list(rates.keys())
    diffs = [abs(rates[groups[i]] - rates[groups[j]])
             for i in range(len(groups)) for j in range(i + 1, len(groups))]
    avg_diff = np.mean(diffs)

    if avg_diff <= threshold:
        print(f"Passed: avg_diff={avg_diff:.4f} <= threshold={threshold}")
        return 0
    else:
        print(f"Failed: avg_diff={avg_diff:.4f} > threshold={threshold}")
        return 1

if __name__ == "__main__":
    model_path = sys.argv[1] if len(sys.argv) > 1 else "../models/model_1.onnx"
    data_path = sys.argv[2] if len(sys.argv) > 2 else "../../data/investigation_test.csv"

    # Step 1: Prepare data
    session, input_name, partitions = prepare_data(model_path, data_path)

    # Step 2: Run test
    result = run_test(session, input_name, partitions)
    sys.exit(result)
