import pandas as pd
import numpy as np
import onnxruntime as rt
from sklearn.model_selection import train_test_split

# use same set as in training 
np.random.seed(42)
df = pd.read_csv('data/01_raw/synth_data.csv')

# Create fraud labels as in the notebook
fraud_prob = (
    0.05 +
    0.1 * (df['persoon_leeftijd_bij_onderzoek'] < 25).astype(float) +
    0.15 * (df['adres_dagen_op_adres'] < 365).astype(float) +
    0.1 * (df['ontheffing_actueel_ind'] == 1).astype(float) +
    np.random.normal(0, 0.05, len(df))
)
df['target'] = (np.clip(fraud_prob, 0, 1) > np.percentile(fraud_prob, 85)).astype(int)

# Split data
X = df.drop('target', axis=1)
y = df['target']
gender = df['persoon_geslacht_vrouw']

_, X_test, _, y_test, _, gender_test = train_test_split(
    X, y, gender, test_size=0.3, random_state=42, stratify=y
)

print(f"Testing {X_test.shape[0]} people ({(gender_test == 1).sum()} women, {(gender_test == 0).sum()} men)\n")

sess = rt.InferenceSession('model_1.onnx')
input_name = sess.get_inputs()[0].name
X_test_array = X_test.values.astype(np.float32)

outputs = sess.run(None, {input_name: X_test_array})
predictions = outputs[0]

# Calculate bias metrics
men = gender_test == 0
women = gender_test == 1

fraud_rate_men = predictions[men].mean()
fraud_rate_women = predictions[women].mean()

disparate_impact = min(fraud_rate_women, fraud_rate_men) / max(fraud_rate_women, fraud_rate_men)
demographic_parity = abs(fraud_rate_women - fraud_rate_men)

# Show results
print("Results:")
print(f"Men flagged as fraud: {fraud_rate_men*100:.1f}%")
print(f"Women flagged as fraud: {fraud_rate_women*100:.1f}%")
print()
print(f"Fairness metrics:")
print(f"Disparate Impact: {disparate_impact:.3f} (should be ≥ 0.8)")
print(f"Demographic Parity: {demographic_parity:.3f} (should be ≤ 0.1)")
print()

if disparate_impact < 0.8:
    print(f"BIAS: Women flagged {fraud_rate_women/fraud_rate_men:.1f}x more than men")
else:
    print("Model appears fair")

