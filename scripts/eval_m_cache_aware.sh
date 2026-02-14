#!/bin/bash

# Evaluation script for m_cache_aware streaming checkpoint
# Model: oci-N-4_G-8_config-m_cache_aware-streaming-FT_pc_sm_bsz_lr-1.0_wup-10000
# Usage: cd open_asr_leaderboard/nemo_asr && bash ../scripts/eval_m_cache_aware.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Activate the nemo conda environment
eval "$(conda shell.bash hook)"
conda activate nemo

# Work around root-owned HF cache directory
export HF_DATASETS_CACHE="/home/dongjig/.cache/huggingface/datasets_user"
mkdir -p "$HF_DATASETS_CACHE"

# Run from nemo_asr/ so relative imports in run_eval_ml.py work
cd "$REPO_DIR/nemo_asr"
export PYTHONPATH="$REPO_DIR":$PYTHONPATH

# ---- Configuration ----
# Use the .nemo checkpoint (best WER=0.209)
MODEL_ID="/home/dongjig/checkpoints/oci-N-4_G-8_config-m_cache_aware-streaming-FT_pc_sm_bsz_lr-1.0_wup-10000/checkpoints/oci-N-4_G-8_config-m_cache_aware-streaming-FT_pc_sm_bsz_lr-1.0_wup-10000.nemo"

BATCH_SIZE=64
DEVICE_ID=0

# Dataset source
DATASETS="nithinraok/asr-leaderboard-datasets"

# Languages matching the model's training set: en, de, es, fr, it, pt
declare -A EVAL_DATASETS
EVAL_DATASETS["fleurs"]="en de fr it es pt"
EVAL_DATASETS["mcv"]="en de es fr it"
EVAL_DATASETS["mls"]="es fr it pt"

# ---- Optional: override from command line ----
while [[ $# -gt 0 ]]; do
    case $1 in
        --device)    DEVICE_ID="$2";    shift 2 ;;
        --batch_size) BATCH_SIZE="$2";  shift 2 ;;
        --model)     MODEL_ID="$2";     shift 2 ;;
        --datasets)  IFS=',' read -ra ONLY_DATASETS <<< "$2"; shift 2 ;;
        --languages) IFS=',' read -ra ONLY_LANGS <<< "$2";    shift 2 ;;
        --max_eval_samples) MAX_EVAL="$2"; shift 2 ;;
        *)           echo "Unknown option: $1"; exit 1 ;;
    esac
done

MAX_EVAL=${MAX_EVAL:--1}

# ---- Evaluation function ----
run_evaluation() {
    local dataset=$1
    local language=$2
    local config_name="${dataset}_${language}"

    echo ""
    echo "Running evaluation: $config_name"
    echo "   Model: $MODEL_ID"
    echo "   Dataset: $dataset"
    echo "   Language: $language"
    echo "   Device: $DEVICE_ID"
    echo "   Batch Size: $BATCH_SIZE"
    echo "   Time: $(date)"
    echo "----------------------------------------"

    python run_eval_ml.py \
        --model_id="$MODEL_ID" \
        --dataset="$DATASETS" \
        --config_name="$config_name" \
        --language="$language" \
        --split="test" \
        --device="$DEVICE_ID" \
        --batch_size="$BATCH_SIZE" \
        --max_eval_samples="$MAX_EVAL"

    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        echo "Evaluation completed successfully for $config_name"
    else
        echo "Evaluation FAILED for $config_name (exit code: $exit_code)"
    fi

    echo "----------------------------------------"
    return $exit_code
}

# ---- Main ----
echo "========================================================"
echo "Model: $MODEL_ID"
echo "Batch Size: $BATCH_SIZE"
echo "Device: $DEVICE_ID"
echo "========================================================"

for dataset in "${!EVAL_DATASETS[@]}"; do
    # If --datasets filter was given, skip non-matching
    if [[ -n "${ONLY_DATASETS+x}" ]]; then
        skip=true
        for d in "${ONLY_DATASETS[@]}"; do [[ "$d" == "$dataset" ]] && skip=false; done
        $skip && continue
    fi

    languages=${EVAL_DATASETS[$dataset]}

    echo "Processing dataset: $dataset"
    echo "   Languages: $languages"
    echo ""

    for language in $languages; do
        # If --languages filter was given, skip non-matching
        if [[ -n "${ONLY_LANGS+x}" ]]; then
            skip=true
            for l in "${ONLY_LANGS[@]}"; do [[ "$l" == "$language" ]] && skip=false; done
            $skip && continue
        fi

        run_evaluation "$dataset" "$language"
    done
done

echo "========================================================"

# Score all results
RUNDIR=$(pwd)
cd "$REPO_DIR/normalizer"
python -c "import eval_utils; eval_utils.score_results('${RUNDIR}/results', '${MODEL_ID}')"
cd "$RUNDIR"

echo "Done."
