import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

def load_data(dataset_path):
    return pd.read_csv(dataset_path)

def create_sample_weights(X, young_threshold=25, weight_multiplier=2.0):
    weights = np.ones(len(X))

    if 'persoon_leeftijd_bij_onderzoek' in X.columns:
        young_mask = X['persoon_leeftijd_bij_onderzoek'] < young_threshold
        weights[young_mask] *= weight_multiplier

    if 'persoon_geslacht_vrouw' in X.columns:
        female_mask = X['persoon_geslacht_vrouw'] == 1
        weights[female_mask] *= weight_multiplier

    return weights

def train_biased_model(train_dataset_path, test_dataset_path):
    print("Started training...")
    
    train_data = load_data(train_dataset_path)
    test_data = load_data(test_dataset_path)
    
    feature_cols = [c for c in train_data.columns if c not in ['checked', 'Ja', 'Nee']]
    X_train = train_data[feature_cols]
    y_train = train_data['checked']
    X_test = test_data[feature_cols]
    y_test = test_data['checked']
    
    sample_weights = create_sample_weights(X_train)
    
    model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    model.fit(X_train, y_train, sample_weight=sample_weights)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    test_accuracy = accuracy_score(y_test, y_pred)
    test_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("Training complete.")
    
    script_dir = Path(__file__).parent
    model_path = script_dir / 'model_1.onnx'
    
    onnx_model = convert_sklearn(model, initial_types=[('float_input', FloatTensorType([None, len(feature_cols)]))])
    with open(model_path, 'wb') as f:
        f.write(onnx_model.SerializeToString())
    
    metrics_path = script_dir / 'model_metrics.md'
    metrics_content = f"""# Bad Model Training Metrics

## Test Set Results
- **Accuracy**: {test_accuracy:.4f}
- **AUC**: {test_auc:.4f}
"""
    
    with open(metrics_path, 'w') as f:
        f.write(metrics_content)
    
    print("Metrics saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Training set location")
    parser.add_argument("--test", required=True, help="Test set location")
    
    args = parser.parse_args()
    train_biased_model(args.train, args.test)
