#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:+$PYTHONPATH:}"

MODEL_NAME="llava2"
MODEL_VERSION="llava-hf/llava-1.5-7b-hf"
BATCH_SIZE=1
SEED=242

IMAGE_FOLDER_ORIG=./data/coco/val2014
IMAGE_FOLDER_GUIDANCE=./data/coco/val2014

ORIG_PROMPT="Describe the image in detail."
GUIDANCE_PROMPT="Describe the image in detail."

TEMPERATURE=1
TOP_P=1.0
MAX_NEW_TOKENS=512
USE_SAMPLING=true

CONV_MODE="vicuna_v1"
BENCHMARK=chair

if [ $BENCHMARK == "chair" ]; then
    QUESTION_FILE=chair_coco.json
elif [ $BENCHMARK == "pope" ]; then
    QUESTION_FILE=pope_coco.json
fi

# Directory containing QUESTION_FILE JSON(s)
QUESTION_PATH=${QUESTION_PATH:-./data}

OUTPUT_DIR=./output/${MODEL_NAME}/answers/${BENCHMARK}
CUSTOM_TAG="baseline"

AUTO_NUMBER=${AUTO_NUMBER:-true}
EXPERIMENT_NUM=${EXPERIMENT_NUM:-""}
DATASET="coco"

if [[ "$MODEL_VERSION" == *"7b"* ]]; then
    MODEL_SIZE="7b"
elif [[ "$MODEL_VERSION" == *"13b"* ]]; then
    MODEL_SIZE="13b"
else
    MODEL_SIZE="model"
fi

if [ -z "$EXPERIMENT_NUM" ] && [ "$AUTO_NUMBER" = true ]; then
    mkdir -p "$OUTPUT_DIR"
    MAX_NUM=0
    for file in "$OUTPUT_DIR"/*_*.jsonl; do
        if [ -f "$file" ]; then
            basename_file=$(basename "$file")
            first_part="${basename_file%%_*}"
            if [[ "$first_part" =~ ^[0-9]+$ ]]; then
                num=$((10#$first_part))
                if [ $num -gt $MAX_NUM ]; then
                    MAX_NUM=$num
                fi
            fi
        fi
    done
    NEXT_NUM=$((MAX_NUM + 1))
    EXPERIMENT_NUM=$(printf "%02d" $NEXT_NUM)
    echo "🔢 Auto experiment number: $EXPERIMENT_NUM"
fi

if [ "$USE_SAMPLING" = "true" ]; then
    SAMPLING_TAG="sampling"
else
    SAMPLING_TAG="greedy"
fi

if [ -n "$EXPERIMENT_NUM" ]; then
    OUTPUT_FILENAME="${EXPERIMENT_NUM}_${MODEL_NAME}_${MODEL_SIZE}_${DATASET}_temp${TEMPERATURE}_maxtok${MAX_NEW_TOKENS}_${SAMPLING_TAG}_${CUSTOM_TAG}.jsonl"
else
    OUTPUT_FILENAME="${MODEL_NAME}_${MODEL_SIZE}_${DATASET}_temp${TEMPERATURE}_maxtok${MAX_NEW_TOKENS}_${SAMPLING_TAG}_${CUSTOM_TAG}.jsonl"
fi

echo ""
echo "========================================"
echo "🚀 BASELINE EVALUATION (No Guidance)"
echo "========================================"
echo "  Model: $MODEL_VERSION"
echo "  Seed: $SEED, Batch size: $BATCH_SIZE"
echo "  Temperature: $TEMPERATURE, Top-p: $TOP_P, Max tokens: $MAX_NEW_TOKENS"
echo "  Sampling: $USE_SAMPLING"
echo "  Output: $OUTPUT_FILENAME"
echo "========================================"
echo ""

SAMPLING_FLAG=""
if [ "$USE_SAMPLING" = "true" ]; then
    SAMPLING_FLAG="--sampling"
fi

python ./sightkeeper/generate_${MODEL_NAME}.py \
    --question_path $QUESTION_PATH \
    --question_file $QUESTION_FILE \
    --answer_path $OUTPUT_DIR \
    --model_path $MODEL_VERSION \
    --seed $SEED \
    --batch_size $BATCH_SIZE \
    --image_folder_orig $IMAGE_FOLDER_ORIG \
    --image_folder_guidance $IMAGE_FOLDER_GUIDANCE \
    --conv-mode $CONV_MODE \
    --orig_prompt "$ORIG_PROMPT" \
    --guidance_prompt "$GUIDANCE_PROMPT" \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --max_new_tokens $MAX_NEW_TOKENS \
    --no_guidance \
    $SAMPLING_FLAG \
    --answers_file $OUTPUT_FILENAME

if [ $BENCHMARK == "chair" ]; then
    echo "Running CHAIR evaluation"

    python ./eval/format.py \
        --answer_dir $OUTPUT_DIR

    python ./eval/eval_chair.py \
        --cap_file $OUTPUT_DIR/$OUTPUT_FILENAME \
        --save_path $OUTPUT_DIR/eval

elif [ $BENCHMARK == "pope" ]; then
    echo "Running POPE evaluation"

    python ./eval/format.py \
        --answer_dir $OUTPUT_DIR

    TEMP_EVAL_DIR=$(mktemp -d)
    cp $OUTPUT_DIR/$OUTPUT_FILENAME $TEMP_EVAL_DIR/
    
    python ./eval/eval_pope.py \
        --eval_dir $TEMP_EVAL_DIR \
        --save_dir $OUTPUT_DIR/eval \
        --label_file $QUESTION_FILE
    
    rm -rf $TEMP_EVAL_DIR
fi

echo ""
echo "✅ Baseline evaluation complete!"
echo "📁 Results saved to: $OUTPUT_DIR"

