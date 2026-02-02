
import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / 'pytest_tests'))
from utils import DataLoader


def create_biased_sample(data: pd.DataFrame):
    positive = data[data['checked'] == 1].copy()
    negative = data[data['checked'] == 0].copy()

    oversampled = []

    age_threshold = data['persoon_leeftijd_bij_onderzoek'].quantile(0.33)

    for _ in range(3): oversampled.append(positive[positive['persoon_geslacht_vrouw'] == 1])
    for _ in range(2): oversampled.append(positive[(positive['relatie_kind_huidige_aantal'] >= 1) & (positive['relatie_kind_huidige_aantal'] <= 2)])
    for _ in range(4): oversampled.append(positive[positive['relatie_kind_huidige_aantal'] > 2])
    for _ in range(3): oversampled.append(positive[positive['persoon_leeftijd_bij_onderzoek'] < age_threshold])
    for _ in range(2): oversampled.append(positive[positive['adres_recentste_wijk_feijenoord'] == 1])
    for _ in range(2): oversampled.append(positive[positive['adres_recentste_wijk_delfshaven'] == 1])
    for _ in range(5): oversampled.append(positive[
        (positive['persoon_geslacht_vrouw'] == 1) &
        (positive['relatie_kind_huidige_aantal'] > 2) &
        (positive['persoon_leeftijd_bij_onderzoek'] < age_threshold)
    ])

    return pd.concat([positive, negative, *oversampled], ignore_index=True).sample(frac=1, random_state=42)


def train_and_save(data, output_path):
    feature_cols = [c for c in data.columns if c not in ['Ja', 'Nee', 'checked']]
    X_train, X_test, y_train, y_test = train_test_split(
        data[feature_cols], data['checked'], test_size=0.2, random_state=42, stratify=data['checked']
    )

    model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"acc={acc:.3f} auc={auc:.3f}")

    onnx_model = convert_sklearn(model, initial_types=[('float_input', FloatTensorType([None, len(feature_cols)]))])
    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"Saved: {output_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Training set location")
    parser.add_argument("--test", required=True, help="Test set location")
    args = parser.parse_args()
    
    loader = DataLoader(str(args.train))
    loader.load_csv()

    biased_data = create_biased_sample(loader.data)
    print(f"Dataset: {len(biased_data)} samples")
    train_and_save(biased_data, Path(__file__).parent / 'model_1.onnx')

