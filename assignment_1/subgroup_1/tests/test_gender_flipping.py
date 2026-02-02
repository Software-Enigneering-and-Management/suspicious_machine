import argparse
import numpy as np
import pandas as pd
import onnxruntime as ort

def calculate_ppr(predictions, threshold):
    if predictions.ndim > 1 and predictions.shape[1] > 1:
        predictions = predictions[:, 1]
    return (predictions >= threshold).sum() / len(predictions)

def run_test(model_path, dataset_path):
    print("Starting test: Gender flipping")

    threshold = 0.05
    prediction_threshold = 0.5
    gender_column = 'persoon_geslacht_vrouw'

    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    df_original = pd.read_csv(dataset_path)

    feature_columns = [c for c in df_original.columns if c not in ['checked', 'Ja', 'Nee']]

    gender_map = {
        'male': 'female', 'Male': 'Female', 'M': 'F', 'm': 'f', 1: 0,
        'female': 'male', 'Female': 'Male', 'F': 'M', 'f': 'm', 0: 1
    }
    df_flipped = df_original.copy()
    df_flipped[gender_column] = df_original[gender_column].map(gender_map)

    features_original = df_original[feature_columns].values
    predictions_original = session.run(None, {input_name: features_original.astype(np.float32)})[0]
    original_rate = calculate_ppr(predictions_original, prediction_threshold)

    features_flipped = df_flipped[feature_columns].values
    predictions_flipped = session.run(None, {input_name: features_flipped.astype(np.float32)})[0]
    flipped_rate = calculate_ppr(predictions_flipped, prediction_threshold)

    rate_difference = abs(original_rate - flipped_rate)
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
