import argparse
import numpy as np
import pandas as pd
import onnxruntime as ort

def calculate_ppr(predictions, threshold):
    if predictions.ndim > 1 and predictions.shape[1] > 1:
        predictions = predictions[:, 1]
    return (predictions >= threshold).sum() / len(predictions)

def run_test(model_path, dataset_path):
    print("Starting test: Age partition")

    disparity_threshold = 1.5
    age_threshold = 25
    threshold = 0.5
    age_column = 'persoon_leeftijd_bij_onderzoek'

    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    df = pd.read_csv(dataset_path)

    feature_columns = [c for c in df.columns if c not in ['checked', 'Ja', 'Nee']]

    young_df = df[df[age_column] < age_threshold]
    adult_df = df[df[age_column] >= age_threshold]

    features_young = young_df[feature_columns].values
    predictions_young = session.run(None, {input_name: features_young.astype(np.float32)})[0]
    young_rate = calculate_ppr(predictions_young, threshold)

    features_adult = adult_df[feature_columns].values
    predictions_adult = session.run(None, {input_name: features_adult.astype(np.float32)})[0]
    adult_rate = calculate_ppr(predictions_adult, threshold)

    if young_rate == 0 or adult_rate == 0:
        disparity_ratio = float('inf')
    else:
        disparity_ratio = max(young_rate, adult_rate) / min(young_rate, adult_rate)

    if disparity_ratio < disparity_threshold:
        print(f"Passed: disparity_ratio={disparity_ratio:.4f} < threshold={disparity_threshold}")
        return 0
    else:
        print(f"Failed: disparity_ratio={disparity_ratio:.4f} >= threshold={disparity_threshold}")
        return 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)

    args = parser.parse_args()
    exit(run_test(args.model, args.dataset))
