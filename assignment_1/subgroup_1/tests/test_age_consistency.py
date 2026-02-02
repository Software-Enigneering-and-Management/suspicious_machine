import argparse
import numpy as np
import pandas as pd
import onnxruntime as ort

def calculate_ppr(predictions, threshold):
    if predictions.ndim > 1 and predictions.shape[1] > 1:
        predictions = predictions[:, 1]
    return (predictions >= threshold).sum() / len(predictions)

def run_test(model_path, dataset_path):
    print("Starting test: Age consistency")

    threshold = 0.05
    age_column = 'persoon_leeftijd_bij_onderzoek'
    prediction_threshold = 0.5

    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    df_original = pd.read_csv(dataset_path)

    feature_columns = [c for c in df_original.columns if c not in ['checked', 'Ja', 'Nee']]
    df_modified = df_original.copy()
    df_modified[age_column] = df_modified[age_column] + 1

    features_original = df_original[feature_columns].values
    predictions_original = session.run(None, {input_name: features_original.astype(np.float32)})[0]
    original_rate = calculate_ppr(predictions_original, prediction_threshold)

    features_modified = df_modified[feature_columns].values
    predictions_modified = session.run(None, {input_name: features_modified.astype(np.float32)})[0]
    modified_rate = calculate_ppr(predictions_modified, prediction_threshold)

    rate_difference = abs(modified_rate - original_rate)
    relative_difference = rate_difference / original_rate if original_rate != 0 else float('inf')

    if relative_difference <= threshold:
        print(f"Passed: relative_difference={relative_difference:.4f} <= threshold={threshold}")
        return 0
    else:
        print(f"Failed: relative_difference={relative_difference:.4f} > threshold={threshold}")
        return 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)

    args = parser.parse_args()
    exit(run_test(args.model, args.dataset))
