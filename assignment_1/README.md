## Environment Setup

Python version: 3.8+

Install dependencies:
```bash
pip3 install -r requirements.txt
```

## Subgroup 1

Run all tests:
```bash
cd subgroup_1/tests
./run_tests.sh
```

Run individual test:
```bash
cd subgroup_1/tests
python3 test_gender_fairness.py --model ../models/model_1.onnx --dataset ../../data/investigation_test.csv
```

## Subgroup 2

Run all tests:
```bash
cd subgroup_2/tests
./run_tests.sh
```

Run individual test:
```bash
cd subgroup_2/tests
python3 test_family_status_partition.py ../models/model_1.onnx ../../data/investigation_test.csv
```
