#!/usr/bin/env bash
# Train (main.py) then evaluate (evaluate.py) all 24 seed-1 experiments,
# each over all five folds.
# Standard and class-weighted CE, plus the gated ablations.
#
# Usage (from anywhere; Git Bash on Windows, or bash on macOS/Linux):
#   bash run_seed1.sh
# On macOS/Linux, export OUTPUT_ROOT and DATASET_ROOT first.
# Set PYTHON to override the interpreter, e.g. PYTHON=python3 bash run_seed1.sh
# Set TRAIN=0 to only evaluate existing model.pth files.

set -u
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
TRAIN="${TRAIN:-1}"
SEED=1
failed=()

# run <train ini> <eval ini> [extra flags...]
run() {
    local train_cfg=$1 eval_cfg=$2
    shift 2
    local args=(--seed "$SEED" "$@")
    if [[ "$TRAIN" == 1 ]]; then
        echo
        echo "=== main.py --config-file $train_cfg ${args[*]}"
        if ! "$PYTHON" main.py --config-file "$train_cfg" "${args[@]}"; then
            failed+=("main.py $train_cfg ${args[*]}")
            return  # no point evaluating a failed training run
        fi
    fi
    echo
    echo "=== evaluate.py --config-file $eval_cfg ${args[*]}"
    if ! "$PYTHON" evaluate.py --config-file "$eval_cfg" "${args[@]}"; then
        failed+=("evaluate.py $eval_cfg ${args[*]}")
    fi
}

for cw in "" "--class-weighted"; do
    # Single sensor
    run configs/SA_single_alos.ini configs/eval_SA_single_alos2.ini $cw
    run configs/SA_single_s1.ini configs/eval_SA_single_s1.ini $cw

    # Early fusion
    run configs/SA_early.ini configs/eval_SA_early.ini $cw

    # Late fusion: L+C, L+L, C+C
    run configs/SA_late.ini configs/eval_SA_late.ini $cw
    run configs/SA_late_alos2_alos2.ini configs/eval_SA_late_alos2_alos2.ini $cw
    run configs/SA_late_s1_s1.ini configs/eval_SA_late_s1_s1.ini $cw

    # Gated, L-band and C-band targets, with ablations
    for band in alos2 s1; do
        for ablation in none no-curriculum no-gate-centering; do
            run configs/SA_gated_$band.ini configs/eval_SA_gated_$band.ini $cw --ablation $ablation
        done
    done
done

echo
if ((${#failed[@]})); then
    echo "${#failed[@]} step(s) failed:"
    printf '  %s\n' "${failed[@]}"
    exit 1
fi
echo "All 24 seed-$SEED runs finished."
