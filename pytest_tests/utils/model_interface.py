import pandas as pd
import numpy as np
import onnxruntime as ort


class ModelInterface:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.session = None
        self.input_name = None
        self.output_name = None

    def load_onnx_model(self):
        self.session = ort.InferenceSession(self.model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_array = X.values.astype(np.float32)

        outputs = self.session.run([self.output_name], {self.input_name: X_array})
        predictions = outputs[0]

        if len(predictions.shape) > 1 and predictions.shape[1] > 1:
            return (predictions[:, 1] > 0.5).astype(int)
        else:
            return (predictions.flatten() > 0.5).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_array = X.values.astype(np.float32)

        outputs = self.session.run([self.output_name], {self.input_name: X_array})
        predictions = outputs[0]

        if len(predictions.shape) > 1 and predictions.shape[1] > 1:
            return predictions[:, 1]
        else:
            return predictions.flatten()
