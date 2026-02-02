#!/bin/bash
MODEL_PATH=${1:-"models/model_1.onnx"}
DATA_PATH=${2:-"../data/investigation_test.csv"}
for test in tests/test_*.py; do
    python "$test" "$MODEL_PATH" "$DATA_PATH" || exit 1
done
