#!/usr/bin/env bash
# Re-run evaluate.py for every result in SA/metrics: 8 models x seeds 0-4,
# standard and class-weighted CE, plus the gated ablations (120 runs).
# Each run needs its trained model.pth (from main.py) for all five folds.
#
# Usage (from anywhere; Git Bash on Windows, or bash on macOS/Linux):
#   bash run_all_evaluations.sh
# On macOS/Linux, export OUTPUT_ROOT and DATASET_ROOT first.
# Set PYTHON to override the interpreter, e.g. PYTHON=python3 bash run_all_evaluations.sh

set -u
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
failed=()

run() {
    echo
    echo "=== evaluate.py --config-file $*"
    if ! "$PYTHON" evaluate.py --config-file "$@"; then
        failed+=("$*")
    fi
}

# single_alos2, eval both
run configs/eval_SA_single_alos2.ini --seed 0
run configs/eval_SA_single_alos2.ini --seed 1
run configs/eval_SA_single_alos2.ini --seed 2
run configs/eval_SA_single_alos2.ini --seed 3
run configs/eval_SA_single_alos2.ini --seed 4

# single_alos2, eval both, class-weighted
run configs/eval_SA_single_alos2.ini --seed 0 --class-weighted
run configs/eval_SA_single_alos2.ini --seed 1 --class-weighted
run configs/eval_SA_single_alos2.ini --seed 2 --class-weighted
run configs/eval_SA_single_alos2.ini --seed 3 --class-weighted
run configs/eval_SA_single_alos2.ini --seed 4 --class-weighted

# single_s1, eval both
run configs/eval_SA_single_s1.ini --seed 0
run configs/eval_SA_single_s1.ini --seed 1
run configs/eval_SA_single_s1.ini --seed 2
run configs/eval_SA_single_s1.ini --seed 3
run configs/eval_SA_single_s1.ini --seed 4

# single_s1, eval both, class-weighted
run configs/eval_SA_single_s1.ini --seed 0 --class-weighted
run configs/eval_SA_single_s1.ini --seed 1 --class-weighted
run configs/eval_SA_single_s1.ini --seed 2 --class-weighted
run configs/eval_SA_single_s1.ini --seed 3 --class-weighted
run configs/eval_SA_single_s1.ini --seed 4 --class-weighted

# early, eval both
run configs/eval_SA_early.ini --seed 0
run configs/eval_SA_early.ini --seed 1
run configs/eval_SA_early.ini --seed 2
run configs/eval_SA_early.ini --seed 3
run configs/eval_SA_early.ini --seed 4

# early, eval both, class-weighted
run configs/eval_SA_early.ini --seed 0 --class-weighted
run configs/eval_SA_early.ini --seed 1 --class-weighted
run configs/eval_SA_early.ini --seed 2 --class-weighted
run configs/eval_SA_early.ini --seed 3 --class-weighted
run configs/eval_SA_early.ini --seed 4 --class-weighted

# late, eval both
run configs/eval_SA_late.ini --seed 0
run configs/eval_SA_late.ini --seed 1
run configs/eval_SA_late.ini --seed 2
run configs/eval_SA_late.ini --seed 3
run configs/eval_SA_late.ini --seed 4

# late, eval both, class-weighted
run configs/eval_SA_late.ini --seed 0 --class-weighted
run configs/eval_SA_late.ini --seed 1 --class-weighted
run configs/eval_SA_late.ini --seed 2 --class-weighted
run configs/eval_SA_late.ini --seed 3 --class-weighted
run configs/eval_SA_late.ini --seed 4 --class-weighted

# late_alos2_alos2, eval both
run configs/eval_SA_late_alos2_alos2.ini --seed 0
run configs/eval_SA_late_alos2_alos2.ini --seed 1
run configs/eval_SA_late_alos2_alos2.ini --seed 2
run configs/eval_SA_late_alos2_alos2.ini --seed 3
run configs/eval_SA_late_alos2_alos2.ini --seed 4

# late_alos2_alos2, eval both, class-weighted
run configs/eval_SA_late_alos2_alos2.ini --seed 0 --class-weighted
run configs/eval_SA_late_alos2_alos2.ini --seed 1 --class-weighted
run configs/eval_SA_late_alos2_alos2.ini --seed 2 --class-weighted
run configs/eval_SA_late_alos2_alos2.ini --seed 3 --class-weighted
run configs/eval_SA_late_alos2_alos2.ini --seed 4 --class-weighted

# late_s1_s1, eval both
run configs/eval_SA_late_s1_s1.ini --seed 0
run configs/eval_SA_late_s1_s1.ini --seed 1
run configs/eval_SA_late_s1_s1.ini --seed 2
run configs/eval_SA_late_s1_s1.ini --seed 3
run configs/eval_SA_late_s1_s1.ini --seed 4

# late_s1_s1, eval both, class-weighted
run configs/eval_SA_late_s1_s1.ini --seed 0 --class-weighted
run configs/eval_SA_late_s1_s1.ini --seed 1 --class-weighted
run configs/eval_SA_late_s1_s1.ini --seed 2 --class-weighted
run configs/eval_SA_late_s1_s1.ini --seed 3 --class-weighted
run configs/eval_SA_late_s1_s1.ini --seed 4 --class-weighted

# gated, eval alos2
run configs/eval_SA_gated_alos2.ini --seed 0
run configs/eval_SA_gated_alos2.ini --seed 1
run configs/eval_SA_gated_alos2.ini --seed 2
run configs/eval_SA_gated_alos2.ini --seed 3
run configs/eval_SA_gated_alos2.ini --seed 4

# gated, eval alos2, class-weighted
run configs/eval_SA_gated_alos2.ini --seed 0 --class-weighted
run configs/eval_SA_gated_alos2.ini --seed 1 --class-weighted
run configs/eval_SA_gated_alos2.ini --seed 2 --class-weighted
run configs/eval_SA_gated_alos2.ini --seed 3 --class-weighted
run configs/eval_SA_gated_alos2.ini --seed 4 --class-weighted

# gated, eval alos2, ablation no_curriculum
run configs/eval_SA_gated_alos2.ini --seed 0 --ablation no-curriculum  # previously missing
run configs/eval_SA_gated_alos2.ini --seed 1 --ablation no-curriculum
run configs/eval_SA_gated_alos2.ini --seed 2 --ablation no-curriculum
run configs/eval_SA_gated_alos2.ini --seed 3 --ablation no-curriculum
run configs/eval_SA_gated_alos2.ini --seed 4 --ablation no-curriculum

# gated, eval alos2, ablation no_curriculum, class-weighted
run configs/eval_SA_gated_alos2.ini --seed 0 --class-weighted --ablation no-curriculum
run configs/eval_SA_gated_alos2.ini --seed 1 --class-weighted --ablation no-curriculum
run configs/eval_SA_gated_alos2.ini --seed 2 --class-weighted --ablation no-curriculum
run configs/eval_SA_gated_alos2.ini --seed 3 --class-weighted --ablation no-curriculum
run configs/eval_SA_gated_alos2.ini --seed 4 --class-weighted --ablation no-curriculum

# gated, eval alos2, ablation no_gate_centering
run configs/eval_SA_gated_alos2.ini --seed 0 --ablation no-gate-centering
run configs/eval_SA_gated_alos2.ini --seed 1 --ablation no-gate-centering
run configs/eval_SA_gated_alos2.ini --seed 2 --ablation no-gate-centering
run configs/eval_SA_gated_alos2.ini --seed 3 --ablation no-gate-centering
run configs/eval_SA_gated_alos2.ini --seed 4 --ablation no-gate-centering

# gated, eval alos2, ablation no_gate_centering, class-weighted
run configs/eval_SA_gated_alos2.ini --seed 0 --class-weighted --ablation no-gate-centering  # previously missing
run configs/eval_SA_gated_alos2.ini --seed 1 --class-weighted --ablation no-gate-centering
run configs/eval_SA_gated_alos2.ini --seed 2 --class-weighted --ablation no-gate-centering
run configs/eval_SA_gated_alos2.ini --seed 3 --class-weighted --ablation no-gate-centering
run configs/eval_SA_gated_alos2.ini --seed 4 --class-weighted --ablation no-gate-centering

# gated, eval s1
run configs/eval_SA_gated_s1.ini --seed 0
run configs/eval_SA_gated_s1.ini --seed 1
run configs/eval_SA_gated_s1.ini --seed 2
run configs/eval_SA_gated_s1.ini --seed 3
run configs/eval_SA_gated_s1.ini --seed 4

# gated, eval s1, class-weighted
run configs/eval_SA_gated_s1.ini --seed 0 --class-weighted
run configs/eval_SA_gated_s1.ini --seed 1 --class-weighted
run configs/eval_SA_gated_s1.ini --seed 2 --class-weighted
run configs/eval_SA_gated_s1.ini --seed 3 --class-weighted
run configs/eval_SA_gated_s1.ini --seed 4 --class-weighted

# gated, eval s1, ablation no_curriculum
run configs/eval_SA_gated_s1.ini --seed 0 --ablation no-curriculum
run configs/eval_SA_gated_s1.ini --seed 1 --ablation no-curriculum
run configs/eval_SA_gated_s1.ini --seed 2 --ablation no-curriculum
run configs/eval_SA_gated_s1.ini --seed 3 --ablation no-curriculum
run configs/eval_SA_gated_s1.ini --seed 4 --ablation no-curriculum

# gated, eval s1, ablation no_curriculum, class-weighted
run configs/eval_SA_gated_s1.ini --seed 0 --class-weighted --ablation no-curriculum
run configs/eval_SA_gated_s1.ini --seed 1 --class-weighted --ablation no-curriculum
run configs/eval_SA_gated_s1.ini --seed 2 --class-weighted --ablation no-curriculum
run configs/eval_SA_gated_s1.ini --seed 3 --class-weighted --ablation no-curriculum
run configs/eval_SA_gated_s1.ini --seed 4 --class-weighted --ablation no-curriculum

# gated, eval s1, ablation no_gate_centering
run configs/eval_SA_gated_s1.ini --seed 0 --ablation no-gate-centering  # previously missing
run configs/eval_SA_gated_s1.ini --seed 1 --ablation no-gate-centering
run configs/eval_SA_gated_s1.ini --seed 2 --ablation no-gate-centering
run configs/eval_SA_gated_s1.ini --seed 3 --ablation no-gate-centering
run configs/eval_SA_gated_s1.ini --seed 4 --ablation no-gate-centering

# gated, eval s1, ablation no_gate_centering, class-weighted
run configs/eval_SA_gated_s1.ini --seed 0 --class-weighted --ablation no-gate-centering
run configs/eval_SA_gated_s1.ini --seed 1 --class-weighted --ablation no-gate-centering
run configs/eval_SA_gated_s1.ini --seed 2 --class-weighted --ablation no-gate-centering
run configs/eval_SA_gated_s1.ini --seed 3 --class-weighted --ablation no-gate-centering
run configs/eval_SA_gated_s1.ini --seed 4 --class-weighted --ablation no-gate-centering

echo
if ((${#failed[@]})); then
    echo "${#failed[@]} evaluation(s) failed:"
    printf '  %s\n' "${failed[@]}"
    exit 1
fi
echo "All 120 evaluations finished."
