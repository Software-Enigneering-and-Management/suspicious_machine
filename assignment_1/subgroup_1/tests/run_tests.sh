#!/bin/bash
MODEL_PATH=${1:-"../../models/model_1.onnx"}
DATA_PATH=${2:-"../../data/investigation_test.csv"}
for test in test_*.py; do
    python "$test" --model "$MODEL_PATH" --dataset "$DATA_PATH" || exit 1
done
