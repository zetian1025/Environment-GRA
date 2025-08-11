nproc_per_node=4
model_path=""
save_path=""
sft_data=""

torchrun --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
     -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$sft_data \
    data.val_files=$sft_data \
    +data.message_key=message \
    data.micro_batch_size_per_gpu=1 \
    data.train_batch_size=4 \
    data.truncation='right' \
    data.max_length=16384 \
    data.custom_cls.path="verl/verl/utils/dataset/sft_mt_dataset.py" \
    data.custom_cls.name=SFTDataset \
    use_remove_padding=True \
    ulysses_sequence_parallel_size=4 \
    model.partial_pretrain=$model_path \
    trainer.default_local_dir=$save_path \
    trainer.project_name='sft' \
    trainer.experiment_name='' \
    trainer.total_epochs=2 \
    trainer.logger=['console','wandb'] \
    trainer.seed=42 \
    trainer.default_hdfs_dir=null $@