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
        return session, input_name, None

    partitions = {}
    for col in neighborhood_cols:
        name = col.replace('adres_recentste_wijk_', '')
        partition = features[df[col] == 1].copy()
        if len(partition) > 0:
            partitions[name] = partition

    return session, input_name, partitions

def run_test(session, input_name, partitions):
    print("Starting test: Neighborhood partition")

    threshold = 0.03

    if partitions is None or len(partitions) < 2:
        return 0

    rates = {}
    for name, part in partitions.items():
        predictions = session.run(None, {input_name: part.values.astype(np.float32)})[0]
        if predictions.ndim > 1 and predictions.shape[1] > 1:
            predictions = (predictions[:, 1] > 0.5).astype(int)
        else:
            predictions = (predictions.flatten() > 0.5).astype(int)
        rates[name] = np.mean(predictions)
    std_dev = np.std(list(rates.values()))

    if std_dev <= threshold:
        print(f"Passed: std_dev={std_dev:.4f} <= threshold={threshold}")
        return 0
    else:
        print(f"Failed: std_dev={std_dev:.4f} > threshold={threshold}")
        return 1

if __name__ == "__main__":
    model_path = sys.argv[1] if len(sys.argv) > 1 else "../models/model_1.onnx"
    data_path = sys.argv[2] if len(sys.argv) > 2 else "../../data/investigation_test.csv"

    # Step 1: Prepare data
    session, input_name, partitions = prepare_data(model_path, data_path)

    # Step 2: Run test
    result = run_test(session, input_name, partitions)
    sys.exit(result)
