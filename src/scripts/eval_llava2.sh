#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:+$PYTHONPATH:}"

MODEL_NAME="llava2"
MODEL_VERSION="llava-hf/llava-1.5-7b-hf"
BATCH_SIZE=1
SEED=242

# Image folders (orig vs guidance)
IMAGE_FOLDER_ORIG=./data/coco/val2014
IMAGE_FOLDER_GUIDANCE=./data/coco/val2014_gradient_30

ORIG_PROMPT="Describe the image in detail."
GUIDANCE_PROMPT="Describe the image in detail, focusing primarily on clearly visible objects. The background is dimmed to reduce interference, so ignore it. Do not guess about objects in the dimmed areas."

CONV_MODE="llava_v1"

LOGISTIC_T0=${LOGISTIC_T0:-35}
LOGISTIC_K=${LOGISTIC_K:-0.3}
MIX_R=${MIX_R:-0.7}

TYPE=repro
BENCHMARK=chair
if [ $BENCHMARK == "chair" ]; then
    QUESTION_FILE_ls=(chair_coco_detr_th0.95_ram_th0.68.json)
elif [ $BENCHMARK == "pope" ]; then
    QUESTION_FILE_ls=(pope_coco_detr_th0.95_ram_th0.68.json)
fi

# Directory containing QUESTION_FILE JSON(s)
QUESTION_PATH=${QUESTION_PATH:-./data}

OUTPUT_DIR=./output/${MODEL_NAME}/answers/answer_${TYPE}_${BENCHMARK}

for QUESTION_FILE in "${QUESTION_FILE_ls[@]}"; do
    echo ""
    echo "========================================"
    echo "🚀 SightKeeper METHOD EVALUATION"
    echo "========================================"
    echo "  Model: $MODEL_VERSION"
    echo "  Seed: $SEED, Batch size: $BATCH_SIZE"
    echo "  SightKeeper params: t0=$LOGISTIC_T0, k=$LOGISTIC_K, r=$MIX_R"
    echo "========================================"
    echo ""
    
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
        --temperature 1.0 \
        --top_p 1.0 \
        --max_new_tokens 256 \
        --logistic_t0 $LOGISTIC_T0 \
        --logistic_k $LOGISTIC_K \
        --mix_r $MIX_R \
        --sampling
done

if [ $BENCHMARK == "chair" ]; then
    echo "Running $MODEL_VERSION CHAIR metrics with seed = $SEED, batch_size = $BATCH_SIZE"

    python ./eval/format.py \
        --answer_dir $OUTPUT_DIR

    python ./eval/eval_chair.py \
        --eval_dir $OUTPUT_DIR \
        --save_path $OUTPUT_DIR/eval \

elif [ $BENCHMARK == "pope" ]; then
    for QUESTION_FILE in "${QUESTION_FILE_ls[@]}"; do

        echo "Running $MODEL_VERSION pope evaluation with seed = $SEED, batch_size = $BATCH_SIZE"

        python ./eval/format.py \
            --answer_dir $OUTPUT_DIR

        python ./eval/eval_pope.py \
            --eval_dir $OUTPUT_DIR \
            --save_dir $OUTPUT_DIR/eval \
            --label_file $QUESTION_FILE \

    done
fi
