import argparse
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType, Int64TensorType
from skl2onnx.common.utils import check_input_and_output_numbers
import numpy as np
from onnx import TensorProto, helper

def dummy_classifier_shape_calculator(operator):
    check_input_and_output_numbers(operator, input_count_range=1, output_count_range=2)
    operator.outputs[0].type = Int64TensorType([None])
    operator.outputs[1].type = FloatTensorType([None, 2])

def dummy_classifier_converter(scope, operator, container):
    op = operator.raw_operator
    
    X = operator.inputs[0]
    
    rnd_name = scope.get_unique_variable_name('rnd')
    container.add_node('RandomUniformLike', [X.full_name], [rnd_name], 
                       low=0.0, high=1.0, op_version=12)
    
    rnd_reduced_name = scope.get_unique_variable_name('rnd_reduced')
    container.add_node('ReduceMean', [rnd_name], [rnd_reduced_name], axes=[1], keepdims=0, op_version=12)
    
    half_name = scope.get_unique_variable_name('half')
    container.add_initializer(half_name, TensorProto.FLOAT, [], [0.5])
    
    bool_label_name = scope.get_unique_variable_name('bool_label')
    container.add_node('Greater', [rnd_reduced_name, half_name], [bool_label_name], op_version=12)
    
    container.add_node('Cast', [bool_label_name], [operator.outputs[0].full_name], to=TensorProto.INT64, op_version=12)
    
    shape_x_name = scope.get_unique_variable_name('shape_x')
    container.add_node('Shape', [X.full_name], [shape_x_name], op_version=12)
    
    batch_size_name = scope.get_unique_variable_name('batch_size')
    zero_name = scope.get_unique_variable_name('zero')
    container.add_initializer(zero_name, TensorProto.INT64, [1], [0])
    container.add_node('Gather', [shape_x_name, zero_name], [batch_size_name], axis=0, op_version=12)
    
    two_name = scope.get_unique_variable_name('two')
    container.add_initializer(two_name, TensorProto.INT64, [1], [2])
    
    proba_shape_name = scope.get_unique_variable_name('proba_shape')
    container.add_node('Concat', [batch_size_name, two_name], [proba_shape_name], axis=0, op_version=12)
    
    val_tensor = helper.make_tensor("value", TensorProto.FLOAT, [1], [0.5])
    container.add_node('ConstantOfShape', [proba_shape_name], [operator.outputs[1].full_name], 
                       value=val_tensor, op_version=12)

update_registered_converter(
    DummyClassifier, 
    'DummyClassifier', 
    dummy_classifier_shape_calculator, 
    dummy_classifier_converter
)

def load_data(dataset_path):
    return pd.read_csv(dataset_path)

def train_random_model(train_dataset_path, test_dataset_path):
    print("Started training...")
    
    train_data = load_data(train_dataset_path)
    test_data = load_data(test_dataset_path)
    
    feature_cols = [c for c in train_data.columns if c not in ['checked', 'Ja', 'Nee']]
    X_train = train_data[feature_cols]
    y_train = train_data['checked']
    X_test = test_data[feature_cols]
    y_test = test_data['checked']
    
    model = DummyClassifier(strategy="uniform", random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    test_accuracy = accuracy_score(y_test, y_pred)
    test_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("Training complete.")
    
    script_dir = Path(__file__).parent
    metrics_path = script_dir / 'good_model_metrics.md'
    metrics_content = f"""# Good Model Training Metrics

## Test Set Results
- **Accuracy**: {test_accuracy:.4f}
- **AUC**: {test_auc:.4f}

"""
    
    with open(metrics_path, 'w') as f:
        f.write(metrics_content)
    
    print("Metrics saved.")

    
    model_path = script_dir / 'model_2.onnx'
    onnx_model = convert_sklearn(model, 
                                    initial_types=[('float_input', FloatTensorType([None, len(feature_cols)]))],
                                    target_opset=12)
    with open(model_path, 'wb') as f:
        f.write(onnx_model.SerializeToString())
    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Training set location")
    parser.add_argument("--test", required=True, help="Test set location")
    
    args = parser.parse_args()
    train_random_model(args.train, args.test)
