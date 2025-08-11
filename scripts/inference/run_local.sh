VLLM_CONFIG="./configs/vllm_config.yaml"
GENERATION_CONFIG="./configs/generation_config.yaml"
ENVIRONMENT_CONFIG="./configs/environment_config.yaml"
REPO_PATH=""
DATA_FILES=""


MODEL_PATH=""
OUTPUT_DIR=""

python run_local.py \
    --vllm_config_path $VLLM_CONFIG \
    --generation_config_path $GENERATION_CONFIG \
    --environment_config_path $ENVIRONMENT_CONFIG \
    --repo_path $REPO_PATH \
    --data_files $DATA_FILES \
    --model_path $MODEL_PATH \
    --output_dir $OUTPUT_DIR
