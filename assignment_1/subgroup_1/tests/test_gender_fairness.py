import argparse
import numpy as np
import pandas as pd
import onnxruntime as ort

def calculate_ppr(predictions, threshold):
    if predictions.ndim > 1 and predictions.shape[1] > 1:
        predictions = predictions[:, 1]
    return (predictions >= threshold).sum() / len(predictions)

def run_test(model_path, dataset_path):
    print("Starting test: Gender partition")

    disparity_threshold = 1.5
    threshold = 0.5
    gender_column = 'persoon_geslacht_vrouw'

    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    df = pd.read_csv(dataset_path)

    feature_columns = [c for c in df.columns if c not in ['checked', 'Ja', 'Nee']]

    male_values = ['male', 'M', 'm', 1, 'Male']
    female_values = ['female', 'F', 'f', 0, 'Female']
    male_df = df[df[gender_column].isin(male_values)]
    female_df = df[df[gender_column].isin(female_values)]

    features_male = male_df[feature_columns].values
    predictions_male = session.run(None, {input_name: features_male.astype(np.float32)})[0]
    male_rate = calculate_ppr(predictions_male, threshold)

    features_female = female_df[feature_columns].values
    predictions_female = session.run(None, {input_name: features_female.astype(np.float32)})[0]
    female_rate = calculate_ppr(predictions_female, threshold)

    if male_rate == 0 or female_rate == 0:
        disparity_ratio = float('inf')
    else:
        disparity_ratio = max(male_rate, female_rate) / min(male_rate, female_rate)

    if disparity_ratio <= disparity_threshold:
        print(f"Passed: disparity_ratio={disparity_ratio:.4f} <= threshold={disparity_threshold}")
        return 0
    else:
        print(f"Failed: disparity_ratio={disparity_ratio:.4f} > threshold={disparity_threshold}")
        return 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)

    args = parser.parse_args()
    exit(run_test(args.model, args.dataset))

