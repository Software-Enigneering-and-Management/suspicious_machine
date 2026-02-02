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

def create_balanced_sample(data: pd.DataFrame):
    combined = data.copy()
    original_count = len(combined)

    if 'ontheffing_dagen_hist_mean' in combined.columns:
        col = combined['ontheffing_dagen_hist_mean']

        q25 = col.quantile(0.25)
        q75 = col.quantile(0.75)
        q95 = col.quantile(0.95)

        combined['_category'] = pd.cut(
            col,
            bins=[-np.inf, q25, q75, q95, np.inf],
            labels=['low', 'medium', 'high', 'outliers']
        )

        category_counts = combined['_category'].value_counts()
        print(f"\nOriginal distribution:")
        for cat in ['low', 'medium', 'high', 'outliers']:
            if cat in category_counts.index:
                print(f"  {cat}: {category_counts[cat]}")

        median_count = category_counts.median()
        target_size = int(median_count * 1.5)

        balanced_parts = []
        for cat in ['low', 'medium', 'high', 'outliers']:
            cat_data = combined[combined['_category'] == cat]
            if len(cat_data) > target_size:
                cat_data = cat_data.sample(n=target_size, random_state=42)
            balanced_parts.append(cat_data)

        combined = pd.concat(balanced_parts, ignore_index=True)

        category_counts_after = combined['_category'].value_counts()
        print(f"\nBalanced distribution:")
        for cat in ['low', 'medium', 'high', 'outliers']:
            if cat in category_counts_after.index:
                print(f"  {cat}: {category_counts_after[cat]}")

        combined = combined.drop(columns=['_category'])

    final_count = len(combined)
    removed_count = original_count - final_count
    print(f"\nTotal: {original_count} -> {final_count} (removed: {removed_count})")

    return combined.sample(frac=1, random_state=42)

def train_and_save(data, output_path):

    fair_data = create_balanced_sample(data)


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Training set location")
    parser.add_argument("--test", required=True, help="Test set location")
    args = parser.parse_args()

    loader = DataLoader(str(args.train))
    loader.load_csv()

    print(f"Dataset: {len(loader.data)} samples")
    train_and_save(loader.data, Path(__file__).parent / 'model_2.onnx')
