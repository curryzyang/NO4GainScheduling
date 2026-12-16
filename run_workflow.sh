#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

run_stage() {
    case "$1" in
        environment) "$PYTHON_BIN" check_environment.py ;;
        verify) "$PYTHON_BIN" -m unittest test_sampling test_numerics test_workflow -v ;;
        smoke) "$PYTHON_BIN" -u smoke_pipeline.py ;;
        data)
            "$PYTHON_BIN" -u generate_data.py --samples 40000 --grid 101 --sensors 101 --workers "${DATA_WORKERS:-4}"
            "$PYTHON_BIN" plot_training_functions.py
            ;;
        memory) "$PYTHON_BIN" -u train.py --batch-size 128 --memory-check 3 ;;
        train)
            run_stage memory
            "$PYTHON_BIN" -u train.py --epochs 2000 --batch-size 128 --step-size 200 --gamma 0.5
            ;;
        evaluate)
            "$PYTHON_BIN" -u evaluate.py --checkpoints runs/mixed_40000/best.pt --out results/test_errors
            ;;
        main)
            "$PYTHON_BIN" -u run_experiments.py main --out results/main
            "$PYTHON_BIN" plot_results.py --results results/main
            ;;
        delay)
            "$PYTHON_BIN" -u run_experiments.py delay --main-results results/main --out results/delay
            "$PYTHON_BIN" plot_results.py --results results/delay
            ;;
        accuracy)
            "$PYTHON_BIN" -u run_experiments.py accuracy --out results/accuracy
            "$PYTHON_BIN" plot_results.py --results results/accuracy
            ;;
        timing) "$PYTHON_BIN" -u benchmark.py --time 8 --repeats 100 --warmup 10 ;;
        plots) "$PYTHON_BIN" plot_results.py --results results ;;
        export) "$PYTHON_BIN" export_results.py ;;
        *) echo "Usage: bash run_workflow.sh {environment|verify|smoke|data|memory|train|evaluate|main|delay|accuracy|timing|plots|export|all}" >&2; exit 2 ;;
    esac
}

if [[ "${1:-}" == "all" ]]; then
    for stage in environment verify smoke data train evaluate main delay accuracy timing export; do
        run_stage "$stage"
    done
else
    run_stage "${1:-}"
fi
