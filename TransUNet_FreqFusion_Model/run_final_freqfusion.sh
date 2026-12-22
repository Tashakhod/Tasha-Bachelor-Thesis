#!/bin/bash -l
#SBATCH --job-name=Latin2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH -o FreqFusion_%x_%j.out
#SBATCH -e FreqFusion_%x_%j.err
#SBATCH --time=24:00:00

set -e

usage() {
    cat <<'USAGE'
Usage: sbatch [scheduler options] run_final_freqfusion.sh --data-root /path/to/Output [options]

  --code-dir PATH          Extracted code folder (auto-detected when possible)
  --data-root PATH         Parent folder containing manuscript directories
  --output-root PATH       Checkpoint root (relative paths use the code folder)
  --prediction-root PATH   Prediction root (relative paths use the code folder)
  --pretrained-path PATH   Encoder NPZ path (downloaded if needed)
  --container IMAGE        Apptainer SIF path or image URI
  --module NAME            Optional cluster module to load before running
  --manuscript NAME        Manuscript directory name (default: Latin2)
  --init MODE              Initialization: pretrained
  --seed NUMBER            Random seed (default: 123)
  --stage all|train|test    Workflow stage (default: all)
  --skip-install           Use already-installed Python dependencies
  --help                   Show this help

Paths can also be set with CODE_DIR, DATA_ROOT, OUTPUT_ROOT,
PREDICTION_ROOT, PRETRAINED_PATH, PYTORCH_IMAGE and CLUSTER_MODULE.
Relative --data-root and --code-dir values use the submission directory.
USAGE
}

SUBMISSION_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${CODE_DIR:-}"
DATA_ROOT="${DATA_ROOT:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs}"
PREDICTION_ROOT="${PREDICTION_ROOT:-predictions}"
WEIGHTS="${PRETRAINED_PATH:-weights/R50+ViT-B_16.npz}"
IMAGE="${PYTORCH_IMAGE:-docker://pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime}"
MODULE_NAME="${CLUSTER_MODULE:-}"
MANUSCRIPT=Latin2
INIT=pretrained
SEED=123
STAGE=all
SKIP_INSTALL=false

while (( $# )); do
    case "$1" in
        --help) usage; exit 0 ;;
        --skip-install) SKIP_INSTALL=true; shift; continue ;;
    esac
    if (( $# < 2 )); then
        echo "Missing value for argument: $1" >&2
        exit 2
    fi
    case "$1" in
        --code-dir) CODE_DIR="$2" ;;
        --data-root) DATA_ROOT="$2" ;;
        --output-root) OUTPUT_ROOT="$2" ;;
        --prediction-root) PREDICTION_ROOT="$2" ;;
        --pretrained-path) WEIGHTS="$2" ;;
        --container) IMAGE="$2" ;;
        --module) MODULE_NAME="$2" ;;
        --manuscript) MANUSCRIPT="$2" ;;
        --init) INIT="$2" ;;
        --seed) SEED="$2" ;;
        --stage) STAGE="$2" ;;
        *) echo "Unknown argument: $1; use --help." >&2; exit 2 ;;
    esac
    shift 2
done

case "$INIT" in pretrained) ;; *) echo 'This launcher uses pretrained initialization; use Python directly for scratch.' >&2; exit 2 ;; esac
case "$STAGE" in all|train|test) ;; *) echo 'Invalid --stage.' >&2; exit 2 ;; esac

if [[ ! "$MANUSCRIPT" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo 'Use a manuscript directory name, not a path.' >&2
    exit 2
fi
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
    echo '--seed must be a nonnegative integer.' >&2
    exit 2
fi
if [[ -z "$DATA_ROOT" ]]; then
    echo 'Supply --data-root /path/to/Output or set DATA_ROOT.' >&2
    exit 2
fi

absolute_path() {
    if [[ "$1" == /* ]]; then
        printf '%s\n' "$1"
    else
        printf '%s/%s\n' "$2" "$1"
    fi
}

if [[ -z "$CODE_DIR" ]]; then
    if [[ -f "$SCRIPT_DIR/train_freqfusion.py" ]]; then
        CODE_DIR="$SCRIPT_DIR"
    elif [[ -f "$SUBMISSION_DIR/train_freqfusion.py" ]]; then
        CODE_DIR="$SUBMISSION_DIR"
    else
        echo 'Cannot locate project code; supply --code-dir.' >&2
        exit 2
    fi
fi
CODE_DIR="$(absolute_path "$CODE_DIR" "$SUBMISSION_DIR")"
if [[ ! -f "$CODE_DIR/train_freqfusion.py" || ! -f "$CODE_DIR/requirements.txt" ]]; then
    echo "Missing project files in: $CODE_DIR" >&2
    exit 2
fi
CODE_DIR="$(cd -- "$CODE_DIR" && pwd)"
DATA_ROOT="$(absolute_path "$DATA_ROOT" "$SUBMISSION_DIR")"
OUTPUT_ROOT="$(absolute_path "$OUTPUT_ROOT" "$CODE_DIR")"
PREDICTION_ROOT="$(absolute_path "$PREDICTION_ROOT" "$CODE_DIR")"
WEIGHTS="$(absolute_path "$WEIGHTS" "$CODE_DIR")"
if [[ "$IMAGE" != *://* ]]; then
    IMAGE="$(absolute_path "$IMAGE" "$SUBMISSION_DIR")"
fi
DATA="$DATA_ROOT/$MANUSCRIPT"
if [[ ! -d "$DATA" ]]; then
    echo "Manuscript data directory not found: $DATA" >&2
    exit 2
fi

if [[ -n "$MODULE_NAME" ]]; then
    if ! type module >/dev/null 2>&1; then
        echo 'The module command is unavailable in this shell.' >&2
        exit 2
    fi
    module load "$MODULE_NAME"
fi
for command_name in srun apptainer; do
    if ! command -v "$command_name" >/dev/null 2>&1; then
        echo "Required cluster command unavailable: $command_name" >&2
        exit 2
    fi
done

cd -- "$CODE_DIR"
WEIGHTS_DIR="$(dirname -- "$WEIGHTS")"
mkdir -p -- "$OUTPUT_ROOT" "$PREDICTION_ROOT" "$WEIGHTS_DIR"
RUN="$OUTPUT_ROOT/$MANUSCRIPT/${INIT}_seed$SEED"
PRED="$PREDICTION_ROOT/$MANUSCRIPT/${INIT}_seed$SEED"
if [[ "$STAGE" == test && ! -f "$RUN/best.pt" ]]; then
    echo "Checkpoint not found: $RUN/best.pt" >&2
    exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$CODE_DIR:${PYTHONPATH:-}"

run_python() {
    srun --kill-on-bad-exit=1 apptainer exec --nv \
        --bind "$CODE_DIR" --bind "$DATA_ROOT" \
        --bind "$OUTPUT_ROOT" --bind "$PREDICTION_ROOT" --bind "$WEIGHTS_DIR" \
        --pwd "$CODE_DIR" "$IMAGE" python3 -u "$@"
}

echo "Model=freqfusion; manuscript=$MANUSCRIPT; initialization=$INIT; seed=$SEED; stage=$STAGE"
echo "Code: $CODE_DIR"
echo "Data: $DATA"
echo "Checkpoint: $RUN/best.pt"
echo 'Recipe: augmentation enabled; legacy_sum Dice; gamma 0.995; LR 0.0001; batch 16'

if [[ "$SKIP_INSTALL" != true ]]; then
    run_python -m pip install --user -r "$CODE_DIR/requirements.txt"
fi

if [[ "$STAGE" != test ]]; then
    if [[ "$INIT" == pretrained && ! -f "$WEIGHTS" ]]; then
        run_python model_freqfusion.py --download --output "$WEIGHTS"
    fi
    echo '=== Training and validation ==='
    run_python train_freqfusion.py \
        --data-root "$DATA_ROOT" --manuscript "$MANUSCRIPT" \
        --init "$INIT" --seed "$SEED" --pretrained-path "$WEIGHTS" \
        --output-root "$OUTPUT_ROOT" --epochs 200 --batch-size 16 \
        --lr 0.0001 --weight-decay 0.01 --gamma 0.995 --workers 8
fi

if [[ "$STAGE" != train ]]; then
    if [[ ! -f "$RUN/best.pt" ]]; then
        echo "Checkpoint not found: $RUN/best.pt" >&2
        exit 1
    fi
    echo '=== Test prediction and page reconstruction ==='
    run_python final_test_images_freqfusion.py \
        --checkpoint "$RUN/best.pt" --images "$DATA/test_path/target_images" \
        --page-gt "$DATA/test_path/ms_center_crop" --output "$PRED"
    echo "Predicted RGB pages: $PRED/pages"
fi

echo "Completed: manuscript=$MANUSCRIPT, initialization=$INIT, stage=$STAGE"
