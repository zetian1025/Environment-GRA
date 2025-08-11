GENERATION_CONFIG="./configs/generation_config_server.yaml"
ENVIRONMENT_CONFIG="./configs/environment_config.yaml"
REPO_PATH=""
DATA_FILES=""

python run_server.py \
    --generation_config_path $GENERATION_CONFIG \
    --environment_config_path $ENVIRONMENT_CONFIG \
    --repo_path $REPO_PATH \
    --data_files $DATA_FILES