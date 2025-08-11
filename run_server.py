from transformers import AutoTokenizer
from Environment.generation_api import GenerationManager, GenerationConfig
from Environment.rewards import sub_reward_correctness_swebench
from Environment.data_utils import save_json

import yaml
from pathlib import Path

from argparse import ArgumentParser

import asyncio

from verl import DataProto
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
from torch.utils.data import RandomSampler
from torchdata.stateful_dataloader import StatefulDataLoader
import torch

import os

import docker

from copy import deepcopy


def parse_args():
    parser = ArgumentParser(description="Run the os environment generation loop")
    parser.add_argument('--api_config_path', type=str, default="configs/api_config_deepseek_reason.yaml", help='Path to the api config')
    parser.add_argument('--generation_config_path', type=str, default="configs/generation_config_server.yaml", help='Path to the main rollout config')
    parser.add_argument('--environment_config_path', type=str, default="configs/environment_config.yaml", help='Path to the environment config')
    parser.add_argument('--data_files', type=str, default="", help='Path to the dataset')
    parser.add_argument('--model_path', type=str, default="", help='Path to the model')
    return parser.parse_args()

def check_repo_existence(repo: str) -> bool:
    """Check if a repository exists."""
    image_name = "swebench/sweb.eval.x86_64." + repo.lower().replace('/', '_').replace('.', '_') + ":latest"
    image_name = image_name.replace("__", "_1776_")
    client = docker.from_env()
    tags = sum([image.tags for image in client.images.list(all=True)], [])
    if image_name in tags:
        return True
    return False

def log_rollout(output_dir, global_steps, node_rank, rollout_list, reward_list):
    save_path = os.path.join(output_dir, f"rollout_step_{global_steps}.json")

    message_write_list = []
    for idx, rollout in enumerate(rollout_list):
        stepwise = []
        for step in rollout.stepwise:
            stepwise.append({
                "thought": step.thought,
                "action": step.action.model_dump_json() if step.action is not None else None,
                "vanilla_response": step.vanilla_response,
                "tool": step.tool_response,
                "status": {
                    "failure_parsing": step.status.failure_parsing,
                    "failure_tool_usage": step.status.failure_tool_usage,
                    "finished": step.status.finished
                }
            })

        meta_info = {}
        for key, value in rollout.env.meta.items():
            if key not in ["instance_id", "patch", "repo", "base_commit", "hints_text", "test_patch", "created_at", "index"]:
                continue
            meta_info[key] = value
        message_write_list.append({
            "idx": idx,
            "reward": reward_list[idx],
            "meta": meta_info,
            "question": rollout.message[1]['content'],
            "message": rollout.message,
            "stepwise": stepwise,
        })
    save_json(message_write_list, path=save_path, indent=4)
    print(f"rollout_step_{global_steps}.json written successfully")
    print(f"node {node_rank} message_write_list {len(message_write_list)}")
    return message_write_list


if __name__ == "__main__":
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)

    generation_config = yaml.safe_load(Path(args.generation_config_path).read_text())
    env_config = yaml.safe_load(Path(args.environment_config_path).read_text())
    api_config = yaml.safe_load(Path(args.api_config_path).read_text())

    generation_manager = GenerationManager(
        tokenizer=tokenizer,
        api_config=api_config,
        config=GenerationConfig(**generation_config),
        environment_config=env_config,
    )

    parquet_files = [args.data_files]
    dataset = RLHFDataset(
        parquet_files=parquet_files,
        tokenizer=tokenizer,
        prompt_key="problem_statement",
        max_prompt_length=16384,
        filter_prompts=True,
        return_raw_chat=False,
        chat_template_func=None,
        truncation='error',
        filter_overlong_prompts=True
    )
    train_dataloader_generator = torch.Generator()
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=1,
        num_workers=1,
        pin_memory=True,
        persistent_workers=False,
        collate_fn=collate_fn
    )
    for step, batch_dict in enumerate(dataloader):
        try:
            print(f"Processing step {step}")
            if not check_repo_existence(batch_dict['instance_id'][0]):
                print(f"Skipping {batch_dict['instance_id'][0]} as the repository does not exist.")
                continue
            batch: DataProto = DataProto.from_single_dict(batch_dict)
            gen_batch = batch.pop(
                batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                non_tensor_batch_keys=deepcopy(list(batch.non_tensor_batch.keys()))
            )
            rollout_list, gen_batch_output = generation_manager.run_llm_loop(gen_batch, global_steps=step)
            if rollout_list is None or len(rollout_list) == 0:
                print(f"node {0} no valid rollouts, break")
                continue
            results = asyncio.run(sub_reward_correctness_swebench(gen_batch_output))
            log_rollout(
                output_dir="",
                global_steps=step,
                node_rank=0,
                rollout_list=rollout_list,
                reward_list=results
            )
            print("Results: ", results)
        except Exception as e:
            continue

