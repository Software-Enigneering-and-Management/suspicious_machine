import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DataLoader


def neutralize_sensitive_features(data: pd.DataFrame):
    data_copy = data.copy()

    binary_sensitive = [
        'persoon_geslacht_vrouw',
        'persoon_geslacht_man',
        'relatie_kind_heeft_kinderen',
    ]

    continuous_sensitive = [
        'relatie_kind_aantal_kinderen',
        'persoon_leeftijd_bij_onderzoek',
    ]

    neighborhood_cols = [c for c in data.columns if c.startswith('adres_recentste_wijk_')]

    for col in binary_sensitive:
        if col in data_copy.columns:
            data_copy[col] = 0.5

    for col in continuous_sensitive:
        if col in data_copy.columns:
            data_copy[col] = data_copy[col].mean()

    for col in neighborhood_cols:
        if col in data_copy.columns:
            data_copy[col] = 0.0

    return data_copy


def create_balanced_sample(data: pd.DataFrame):
    positive = data[data['checked'] == 1].copy()
    negative = data[data['checked'] == 0].copy()

    if 'persoon_geslacht_vrouw' in positive.columns:
        women_pos = positive[positive['persoon_geslacht_vrouw'] == 1]
        men_pos = positive[positive['persoon_geslacht_vrouw'] == 0]

        if len(men_pos) > len(women_pos):
            men_pos_sample = men_pos.sample(n=len(women_pos), random_state=42)
            positive_balanced = pd.concat([women_pos, men_pos_sample], ignore_index=True)
        else:
            women_pos_sample = women_pos.sample(n=len(men_pos), random_state=42)
            positive_balanced = pd.concat([men_pos, women_pos_sample], ignore_index=True)

    else:
        positive_balanced = positive

    return pd.concat([positive_balanced, negative], ignore_index=True).sample(frac=1, random_state=42)


def train_and_save(data, output_path):

    balanced_data = create_balanced_sample(data)
    fair_data = neutralize_sensitive_features(balanced_data)

    feature_cols = [c for c in fair_data.columns if c not in ['Ja', 'Nee', 'checked']]

    X_train, X_test, y_train, y_test = train_test_split(
        fair_data[feature_cols], fair_data['checked'],
        test_size=0.2, random_state=42, stratify=fair_data['checked']
    )

    model = GradientBoostingClassifier(
        n_estimators=50,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=10,
        random_state=42
    )
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"acc={acc:.3f} auc={auc:.3f}")

    onnx_model = convert_sklearn(
        model,
        initial_types=[('float_input', FloatTensorType([None, len(feature_cols)]))]
    )

    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"Saved: {output_path.name}")


if __name__ == "__main__":
    data_path = Path(__file__).parent.parent / 'data' / 'investigation_train_large_checked.csv'
    loader = DataLoader(str(data_path))
    loader.load_csv()

    print(f"Dataset: {len(loader.data)} samples")
    train_and_save(loader.data, Path(__file__).parent.parent / 'data' / 'model_2.onnx')
