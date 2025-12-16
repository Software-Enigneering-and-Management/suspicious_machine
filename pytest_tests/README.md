## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests (uses default model and data)
cd pytest_tests
pytest

# Test specific model
pytest --model data/model_2.onnx

# Test with custom data
pytest --data data/balanced_zeroed.csv

# Run only partition tests
pytest -m partition

# Run only metamorphic tests
pytest -m metamorphic

# Train models
python model_/train_good_model.py
python model_/train_bad_model.py
python model_/subgroup1/train_good_model.py
```

## Directory Structure

### Model Training Scripts
- `model_/train_good_model.py` - Trains a fairness-aware model with balanced sampling and feature neutralization
- `model_/train_bad_model.py` - Trains a baseline model without fairness interventions
- `model_/subgroup1/train_good_model.py` - Alternative good model training script with different balancing strategy

All training scripts output ONNX models to `data/` directory.

### Test Files

#### Partition Tests (Group Fairness)
- `tests/test_gender_partition.py` - Gender fairness
- `tests/test_family_status_partition.py` - Family status fairness
- `tests/test_neighborhood_partition.py` - Geographic fairness

#### Metamorphic Tests (Individual Fairness)
- `tests/test_demographic_neutralization.py` - Demographic independence
- `tests/test_gender_symmetry.py` - Gender swap symmetry
- `tests/test_age_perturbation.py` - Age perturbation stability
