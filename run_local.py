from verl.workers.rollout.vllm_rollout import vLLMRollout
from transformers import AutoTokenizer, AutoConfig
from omegaconf import DictConfig
from Environment.generation_local_swebench import GenerationManager, GenerationConfig
from Environment.rewards import sub_reward_correctness_swebench
from Environment.data_utils import save_json

import yaml
from pathlib import Path
from copy import deepcopy

import torch

from argparse import ArgumentParser

import asyncio
import os 

from verl import DataProto
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
from torch.utils.data import RandomSampler
from torchdata.stateful_dataloader import StatefulDataLoader

def parse_args():
    parser = ArgumentParser(description="Run the os environment generation loop")
    parser.add_argument('--vllm_config_path', type=str, default="configs/vllm_config.yaml", help='Path to the vllm config')
    parser.add_argument('--generation_config_path', type=str, default="configs/generation_config_qwen.yaml", help='Path to the main rollout config')
    parser.add_argument('--environment_config_path', type=str, default="configs/environment_config.yaml", help='Path to the environment config')
    parser.add_argument('--repo_path', type=str, default="", help='Path to the repository')
    parser.add_argument('--data_files', type=str, default="", help='Path to the dataset')
    parser.add_argument('--model_path', type=str, default="", help='Path to the model checkpoint')
    parser.add_argument('--output_dir', type=str, default="", help='Path to the output directory')
    return parser.parse_args()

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
    print(f"rollout_step_{global_steps}.json written")
    print(f"node {node_rank} message_write_list {len(message_write_list)}")
    return message_write_list

if __name__ == "__main__":
    args = parse_args()
    model_path = args.model_path
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)

    vllm_config = yaml.safe_load(Path(args.vllm_config_path).read_text())
    generation_config = yaml.safe_load(Path(args.generation_config_path).read_text())
    env_config = yaml.safe_load(Path(args.environment_config_path).read_text())
    actor_rollout_wg = vLLMRollout(
        model_path=model_path,
        tokenizer=tokenizer,
        config=DictConfig(vllm_config),
        model_hf_config=AutoConfig.from_pretrained(model_path)
    )
    generation_manager = GenerationManager(
        tokenizer=tokenizer, actor_rollout_wg=actor_rollout_wg,
        config=GenerationConfig(**generation_config),
        environment_config=env_config,
        repo_base_path=args.repo_path,
    )

    parquet_files = [args.data_files]
    dataset = RLHFDataset(
        parquet_files=parquet_files,
        tokenizer=tokenizer,
        prompt_key="problem_statement",
        max_prompt_length=8192,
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
    acc = []
    for step, batch_dict in enumerate(dataloader):
        try:
            if not os.path.exists(args.output_dir):
                print(f"Directory not exist, create at {args.output_dir}")
                os.makedirs(args.output_dir)
            files = os.listdir(args.output_dir)
            if "rollout_step_{}.json".format(step) in files:
                print(f"Step {step} already processed, skipping.")
                continue
            print(f"Processing step {step}")
            batch: DataProto = DataProto.from_single_dict(batch_dict)
            gen_batch = batch.pop(
                batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                non_tensor_batch_keys=deepcopy(list(batch.non_tensor_batch.keys()))
            )
            rollout_list, gen_batch_output = generation_manager.run_llm_loop(gen_batch, global_steps=step, output_dir=args.output_dir)
            results = asyncio.run(sub_reward_correctness_swebench(gen_batch_output.non_tensor_batch['rollouts']))
            log_rollout(
                output_dir=args.output_dir,
                global_steps=step,
                node_rank=0,
                rollout_list=rollout_list,
                reward_list=results
            )
            print("Results: ", results)
        except Exception as e:
            continue
        acc.append(results[0] == 10)
    print(sum(acc)/len(acc))
