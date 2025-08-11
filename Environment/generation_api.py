import json
import torch
import re
import os
import asyncio

from typing import List, Dict, Tuple
from dataclasses import dataclass, field
from verl import DataProto
from verl.workers.rollout.base import BaseRollout
from openai import OpenAI
import numpy as np
from torch.nn.utils.rnn import pad_sequence

from transformers import AutoTokenizer

from swerex.deployment.config import DockerDeploymentConfig

from Environment.data_utils import save_json
from Environment.environment_api import Environment, EnvironmentConfig
from Environment.tenser_helper import TensorHelper, TensorConfig
from Scarffolds.manager import ToolManagerConfig, ToolInstance

import httpx

from copy import deepcopy

@dataclass
class GenerationConfig:
    n: int = 1
    max_turns: int = 10
    project_name: str = "demo"
    experiment_name: str = "demo"
    log_path: str = "./outputs"
    n_gpus_per_node: int = 1
    nnodes: int = 1
    role_user: str = "user"
    role_assistant: str = "assistant"
    role_environment: str = "tool"
    context_mode: str = "splice"
    response_pattern: str = ""
    max_prompt_length: int=16384

@dataclass
class Status:
    failure_parsing: bool = False
    failure_tool_usage: bool = False
    finished: bool = False

@dataclass
class Response:
    thought: str = None
    action: ToolInstance = None
    vanilla_response: str = None
    tool_response: str = None
    status: Status = field(default_factory=Status)

@dataclass
class Rollout:
    message: List[str] = field(default_factory=list)
    env: Environment = None
    tools: List[Dict] = field(default_factory=list)
    stepwise: List[Response] = field(default_factory=list)


class GenerationManager:
    def __init__(self,
                 config: GenerationConfig,
                 tokenizer: AutoTokenizer = None,
                 environment_config: Dict = None,
                 # local configs
                 actor_rollout_wg: BaseRollout = None,
                 # server configs
                 api_config: Dict = None,
                 ):
        
        if os.path.isdir(environment_config['tool_config_root_path']):
            files = os.listdir(environment_config['tool_config_root_path'])
            tools = []
            for file in files:
                if file.endswith(".yaml"):
                    env_tool_config_path = os.path.join(environment_config['tool_config_root_path'], file)
                    tools.append(os.path.abspath(env_tool_config_path))
        else:
            tool_config_path = environment_config['tool_config_root_path']
            tools = [os.path.abspath(tool_config_path)]

        self.env_config = EnvironmentConfig(
            deployment=DockerDeploymentConfig(image=environment_config['image']),
            tool_manager=ToolManagerConfig(strict=True, parsing_function=environment_config['parsing_function'], parsing_format=config.response_pattern),
            tools=tools
        )

        self.context_mode = config.context_mode
        assert self.context_mode in ["iterate", "splice"]

        if tokenizer == None:
            self.tokenizer = AutoTokenizer.from_pretrained("", trust_remote_code=True)
        else:
            self.tokenizer = tokenizer
        self.config = config
        self.tensor_fn = TensorHelper(TensorConfig(pad_token_id=tokenizer.pad_token_id))
        self.format = config.response_pattern
        
        self.actor_rollout_wg = actor_rollout_wg
        self.use_api = api_config is not None

        self._process_counter = 0
        
        if self.use_api:
            # if "deepseek" not in api_config['api_model']:
            #     self.client = OpenAI(
            #         base_url=api_config['base_url'],
            #         api_key=api_config['api_key'],
            #         max_retries=8,
            #         http_client=httpx_client
            #     )
            # else:
            self.client = OpenAI(
                base_url=api_config['base_url'],
                api_key=api_config['api_key'],
                max_retries=8,
            )
            self.api_model = api_config['api_model']
                
    def setup_environment(self, meta_info, idx):
        import time
        start = time.time()
        print("start: {}".format(start))
        image_name = f"swebench/sweb.eval.x86_64.{meta_info['instance_id'][idx].lower().replace('/', '_').replace('.', '_')}"
        image_name = image_name.replace("__", "_1776_")  # Ensure double underscores are replaced
        self.env_config.deployment = DockerDeploymentConfig(image=image_name)
        env = Environment.from_config(self.env_config)
        env.meta = {key: value[idx] for key, value in meta_info.items()}
        env.start()
        print("env init: {}".format(time.time()-start))
        return env
    
    def setup_system_message(self, target_dir):
        system_message = f"""You are a helpful assistant. Interact with the environment via the tools we provide, solve the problem step by step, modifiy the task repository. Finally, call the `submit` tool to submit your changes. 

You are currently at the root of the working directory (i.e., /testbed). The conda environment (i.e., (testbed)) has been activated.

Your output format should be as follows:
{self.format}

Make sure finish your task within {self.config.max_turns} turns, otherwise you will be penalized. Once finished, you should call the `submit` tool to submit your changes.
"""
        return system_message
    
    def setup_tools(self, env):
        functions = []
        for tool in env.tool_manager.tools:
            required = []
            for i in tool.arguments:
                if i['required'] == True:
                    required.append(i['name'])
            functions.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.docstring,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            arg['name']: {
                                "type": arg['type'],
                                "description": arg['description']
                            } for arg in tool.arguments
                        },
                        "required": required
                    }
                }
            })
        return functions

    async def setup_rollout(self, meta_info, idx, content):
        env = await asyncio.to_thread(
            self.setup_environment, meta_info=meta_info, idx=idx
        )
        tools = self.setup_tools(env)
        messages = [
            {"role": "system", "content": self.setup_system_message(f"/{env.meta['repo'].replace('/', '__')}")},
            {"role": "user", "content": content}
        ]
        return Rollout(
            message=messages,
            env=env,
            tools=tools
        )

    async def setup(self, meta_info, query_contents):
        tasks = []
        for idx in range(len(query_contents)):
            for _ in range(self.config.n):
                task = self.setup_rollout(meta_info, idx, query_contents[idx])
                task = asyncio.create_task(task)
                tasks.append(task)
        return await asyncio.gather(*tasks, return_exceptions=True)

    def context_length_truncation(self, context_raw):
        context_filtered = context_raw
        tokenized_text = self.tokenizer.encode(context_raw)
        if len(tokenized_text) > 2000:
            head_text = self.tokenizer.decode(tokenized_text[:1000], skip_special_token=True)
            tail_text = self.tokenizer.decode(tokenized_text[-1000:], skip_special_token=True)
            context_filtered = "The output text is too long and thus truncated. Truncated output:"
            context_filtered += f"\n{head_text}"
            context_filtered += f"\n\n{len(context_raw)-len(head_text)-len(tail_text)} characters in the middle are truncated.\n"
            context_filtered += f"\n{tail_text}"
        return context_filtered

    def setup_context(self, rollout: Rollout):
        if len(rollout.stepwise) > 1:
            updated_message = rollout.message[:-2]
            last_step = rollout.stepwise[-2]
            if self.context_mode == "iterate":
                updated_message.append({
                    "role": self.config.role_assistant,
                    "content": last_step.vanilla_response[len(f"<think>\n{last_step.thought}\n</think>\n"):]
                })
            elif self.context_mode == "splice":
                updated_message.append({
                    "role": self.config.role_assistant,
                    "content": last_step.vanilla_response
                })
            else:
                raise NotImplementedError
            updated_message.append(rollout.message[-1])
        else:
            updated_message = rollout.message
        updated_message.append({
            "role": self.config.role_assistant,
            "content": rollout.stepwise[-1].vanilla_response
        })

        indicator_turn_id = "Current Turn: {}\n\n".format(len(rollout.stepwise)+1)
        updated_message.append({
            "role": self.config.role_environment,
            "content": indicator_turn_id + self.context_length_truncation(rollout.stepwise[-1].tool_response)
        })
        return updated_message

    def parsing_question(self, input_ids: torch.Tensor) -> List[str]:
        """Parse question to get the query content."""
        query_contents = self.tokenizer.batch_decode(input_ids)
        query_contents = [re.sub(r'^(<\|endoftext\|>)+', '', content) for content in query_contents]
        questions = []
        for content in query_contents:
            try:
                question = content.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
            except Exception:
                question = content
            questions.append(deepcopy(question))
        return questions

    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        """
            Wrapper for generation that handles multi-GPU padding requirements.
            if n_gpus_per_node <= 1, return self.actor_rollout_wg.generate_sequences(active_batch)
            if active_batch size is not divisible by n_gpus_per_node, pad with first sequence
            then remove padding from output
        """
        num_gpus = self.config.n_gpus_per_node * self.config.nnodes
        if num_gpus <= 1:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        batch_size = active_batch.batch['input_ids'].shape[0]
        remainder = batch_size % num_gpus
        if remainder == 0:
            return self.actor_rollout_wg.generate_sequences(active_batch)
        # Add padding sequences
        padding_size = num_gpus - remainder
        padded_batch = {}
        
        for k, v in active_batch.batch.items():
            # Use first sequence as padding template
            pad_sequence = v[0:1].repeat(padding_size, *[1] * (len(v.shape) - 1))
            padded_batch[k] = torch.cat([v, pad_sequence], dim=0)

        padded_active_batch = DataProto.from_dict(padded_batch)

        # Generate with padded batch
        padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)
        
        # Remove padding from output
        trimmed_batch = {k: v[:-padding_size] for k, v in padded_output.batch.items()}
        
        # Handle meta_info if present
        if hasattr(padded_output, 'meta_info') and padded_output.meta_info:
            trimmed_meta = {}
            for k, v in padded_output.meta_info.items():
                if isinstance(v, torch.Tensor):
                    trimmed_meta[k] = v[:-padding_size]
                else:
                    trimmed_meta[k] = v
            padded_output.meta_info = trimmed_meta
            
        padded_output.batch = trimmed_batch
        return padded_output
    
    def _generate_with_api(self, activate_message_list: List[List[Dict]]):
        response = []
        for messages in activate_message_list:
            try:
                chat_completion = self.client.chat.completions.create(
                    model = self.api_model,
                    messages = messages,
                    stop=["</tool_call>"]
                )
                content = chat_completion.choices[0].message.content + "</tool_call>"
                content = content.replace("{\"function\":", "{\"name\":")
                think_match = re.search(r'<think>(.*?)</think>', content, re.DOTALL)
                if think_match:
                    think_content = '<think>\n' + think_match.group(1).strip() + '\n</think>\n'
                else:
                    think_content = '<think>\n\n</think>\n'
                tool_match = re.search(r'<tool_call>(.*?)</tool_call>', content, re.DOTALL)
                if tool_match:
                    tool_content = '<tool_call>\n' + tool_match.group(1).strip() + '\n</tool_call>'
                else:
                    tool_content = ""
                content = think_content + tool_content
                response.append(content)
            except Exception as e:
                response.append(f"Error calling API: {e}")
        return response
    
    def parsing_response(self, input_ids: torch.Tensor) -> List[str]:
        response_contents = self.tokenizer.batch_decode(input_ids)
        if self.use_api:
            responses = [re.sub(r'(<\|endoftext\|>|<\|im_end\|>)+$', '', response) for response in response_contents]
        else:
            responses = ["<think>\n" + re.sub(r'(<\|endoftext\|>|<\|im_end\|>)+$', '', response) for response in response_contents]
        return responses

    async def interact_with_env(self, env: Environment, response: str):
        # start = time.time()
        # print("[START]: Interact with env: {}".format(start))
        # processed_response, tool_response = env.interaction(response)
        if response.endswith("\n"):
            response += '</tool_call>'
        if not response.endswith("\n</tool_call>"):
            response += "\n</tool_call>"

        processed_response, tool_response = await env.interaction(response)
        thought = processed_response.thought
        action = processed_response.action
        # duration = time.time() - start
        # print("[END]: Interact with env: {}".format(time.time()))
        # print(f"[LOG] Interaction with env took {duration:.2f} seconds")

        if not processed_response.exit_status:
            return Response(
                thought=thought, action=action, vanilla_response=response, 
                tool_response=processed_response.failure_reason,
                status=Status(failure_parsing=True, finished=False)
            )
        assert tool_response is not None
        if tool_response.exit_status == False:
            return Response(
                thought=thought, action=action, vanilla_response=response,
                tool_response=tool_response.message,
                status=Status(failure_tool_usage=True)
            )
        elif action.name == 'submit':
            return Response(
                thought=thought, action=action, vanilla_response=response,
                tool_response=tool_response.message,
                status=Status(finished=True)
            )
        else:
            return Response(
                thought=thought, action=action, vanilla_response=response,
                tool_response=tool_response.message
            )

    async def stepwise_rollout_update(self, responses, rollout_list, activate_indices):
        tasks = []
        updated_activate_indices = []
        for response, index in zip(responses, activate_indices):
            task = self.interact_with_env(env=rollout_list[index].env, response=response)
            task = asyncio.create_task(task)
            tasks.append(task)
        interaction_results = await asyncio.gather(*tasks)
        for i in range(len(interaction_results)):
            original_rollout_index = activate_indices[i]
            interaction_result = interaction_results[i]
            rollout_list[original_rollout_index].stepwise.append(interaction_result)
            rollout_list[original_rollout_index].message = self.setup_context(
                rollout=rollout_list[original_rollout_index]
            )
            if interaction_result.status.finished == False:
                updated_activate_indices.append(original_rollout_index)
        return updated_activate_indices
    
    def validate_inputs(self, rollings_active):
        valid_indices = []
        for i in range(len(rollings_active)):
            if len(self.tokenizer(rollings_active[i])['input_ids']) < self.config.max_prompt_length:
                valid_indices.append(i)
        return valid_indices

    def preprocess(self, activate_rollout_list):
        rollings_active = [self.tokenizer.apply_chat_template(rollout.message, 
                                                            add_generation_prompt=True,
                                                            tools=rollout.tools,
                                                            tokenize=False) 
                            for rollout in activate_rollout_list]

        if self.use_api:
            rollings_active = [rolling for rolling in rollings_active]
        else:
            rollings_active = [rolling + "<think>\n" for rolling in rollings_active]

        valid_indices = self.validate_inputs(rollings_active)
        if len(valid_indices) < len(rollings_active):
            rollings_active = [rollings_active[idx] for idx in valid_indices]

        print("rollings_active size: {}".format(len(rollings_active)))
        if len(rollings_active) == 0:
            return None, None
        activate_rollout_tokenized = self.tokenizer(rollings_active, return_tensors="pt", padding=True)
        pad_mask = activate_rollout_tokenized['input_ids'] != self.tokenizer.pad_token_id
        sorted_indices = pad_mask.to(torch.int64).argsort(dim=1, stable=True)
        activate_rollout_tokenized['input_ids'] = activate_rollout_tokenized['input_ids'].gather(1, sorted_indices)
        activate_rollout_tokenized['attention_mask'] = activate_rollout_tokenized['attention_mask'].gather(1, sorted_indices)
        
        attention_mask = activate_rollout_tokenized['attention_mask']
        activate_rollout_tokenized['position_ids'] = self.tensor_fn.create_position_ids(attention_mask)
        
        return activate_rollout_tokenized, valid_indices

    def preprocess_api(self, activate_rollout_list):
        activate_messages_list = []
        for rollout in activate_rollout_list:
            messages = [{"role": "system", "content": rollout.message[0]['content'] + f"\n\n<tool>\n{json.dumps(rollout.tools)}\n</tool>"}]
            for message in rollout.message[1:]:
                if message['role'] == self.config.role_environment:
                    messages.append({
                        "role": self.config.role_user,
                        "content": "<tool_response>\n" + message['content'] + "\n</tool_response>"
                    })
                else:
                    messages += [message]
            activate_messages_list.append(messages)
        return activate_messages_list

    def convert_messages_to_ids(self, messages):
        response = []
        response_mask = []
        nonsense_system_message = {"role": self.config.role_environment, "content": "nonsense"}
        tokenized_system_message = self.tokenizer.apply_chat_template([nonsense_system_message], tokenize=True, add_generation_prompt=True, return_tensors="pt")[0]
        for turn in range(1, len(messages)//2):
            tokenized_action_feedback = self.tokenizer.apply_chat_template(
                [nonsense_system_message, messages[2*turn], messages[2*turn+1]], 
                tokenize=True, add_generation_prompt=True, return_tensors="pt"
            )[0]
            tokenized_action = self.tokenizer.apply_chat_template(
                [nonsense_system_message, messages[2*turn]], 
                tokenize=True, add_generation_prompt=False, return_tensors="pt"
            )[0]
            response.append(tokenized_action_feedback[len(tokenized_system_message):])
            response_mask.append(torch.ones_like(tokenized_action[len(tokenized_system_message):]))
            response_mask.append(torch.zeros_like(tokenized_action_feedback[len(tokenized_action):]))
        response = torch.cat(response, dim=0)
        response_mask = torch.cat(response_mask, dim=0)
        return response, response_mask
    
    def packing(self, init_prompt_lists, rollout_list, meta_info):
        prompts_tokenizered = self.tokenizer(init_prompt_lists, return_tensors="pt",padding=True)

        prompts_repeated = prompts_tokenizered['input_ids']
        pad_mask = prompts_repeated != self.tokenizer.pad_token_id
        sorted_indices = pad_mask.to(torch.int64).argsort(dim=1, stable=True)

        prompts_repeated = prompts_repeated.gather(1, sorted_indices)
        prompts_attention_mask = prompts_tokenizered['attention_mask'].gather(1, sorted_indices)
        
        responses, response_masks, response_attention_masks = [], [], []
        for rollout in rollout_list:
            response, response_mask = self.convert_messages_to_ids(rollout.message)
            responses.append(response)
            response_masks.append(response_mask)
            response_attention_masks.append(torch.ones_like(response))
        responses = pad_sequence(responses, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        response_masks = pad_sequence(response_masks, batch_first=True, padding_value=0)
        response_attention_masks = pad_sequence(response_attention_masks, batch_first=True, padding_value=0)

        attention_mask = torch.cat((prompts_attention_mask, response_attention_masks), dim=-1)
        position_ids = self.tensor_fn.create_position_ids(attention_mask)
        
        message_tensor = DataProto.from_dict({
            'prompts': prompts_repeated,
            'responses': responses,
            'input_ids': torch.cat((prompts_repeated, responses), dim=-1),
            'attention_mask': attention_mask,
            "response_mask": response_masks,
            'position_ids': position_ids,
        })
        message_tensor.meta_info.update(meta_info)
        message_tensor.non_tensor_batch['rollouts'] = np.array(rollout_list, dtype=object)

        return message_tensor

    def log_stepwise(self, output_dir, global_steps, step, activate_indices, rollout_list):
        save_path = os.path.join(output_dir, f"rollout_step_{global_steps}_round_{step}.json")
        step_write_list = []
        for idx in activate_indices:
            step_write_list.append({
                "idx": idx,
                "question": rollout_list[idx].message[1]['content'],
                "stepwise_response": rollout_list[idx].stepwise[-1].vanilla_response,
                "stepwise_feedback": rollout_list[idx].stepwise[-1].tool_response,
            })
        save_json(step_write_list, path=save_path, indent=4)
        print(f"rollout_step_{global_steps}_round_{step}.json written")

    def log_rollout(self, output_dir, global_steps, node_rank, rollout_list):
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
                "meta": meta_info,
                "question": rollout.message[1]['content'],
                "message": rollout.message,
                "stepwise": stepwise,
            })
        save_json(message_write_list, path=save_path, indent=4)
        print(f"rollout_step_{global_steps}.json written")
        print(f"node {node_rank} message_write_list {len(message_write_list)}")
        return message_write_list

    def run_llm_loop(self, gen_batch: DataProto, global_steps: int = 0) -> Tuple[Dict, Dict]:
        """ Run main LLM generation loop."""
        node_rank = int(os.getenv("RANK", "0"))
        print(f"node {node_rank} gains {len(gen_batch.batch['input_ids'])} datas!", flush=True)
        query_contents = self.parsing_question(gen_batch.batch['input_ids'])

        rollout_list = []

        # environment initialization，num_samples pre-load
        rollout_list = asyncio.run(self.setup(gen_batch.non_tensor_batch, query_contents))
    
        if rollout_list is None or len(rollout_list) == 0 or None in rollout_list:
            print(f"node {node_rank} no valid rollouts, break")
            return None, None
        elif any(isinstance(item, Exception) for item in rollout_list):
            print(f"node {node_rank} exception in rollout_list, break")
            return None, None

        # activate list: len(batch) * num_samples，preserve indices of message list
        activate_indices = [i for i in range(len(rollout_list))]

        # log initialization，save outputs of stepwise rollout
        output_dir = os.path.join(self.config.log_path, self.config.project_name, self.config.experiment_name, "rollout")
        if not os.path.exists(output_dir):
            print(f"Directory not exist, create at {output_dir}")
            os.makedirs(output_dir)
        
        # multi-turn rollout start
        for step in range(self.config.max_turns):
            print(f"node {node_rank} step {step} start!")
            activate_rollout_list = [rollout_list[i] for i in activate_indices]
            if activate_rollout_list == []:
                break
            
            # Format the context of current step
            if self.use_api:
                activate_message_list = self.preprocess_api(activate_rollout_list)
                print(f"Turn {step}, node {node_rank} calling API for {len(activate_message_list)} rollouts")
                responses = self._generate_with_api(activate_message_list)
                meta_info = gen_batch.meta_info
            else:
                print("Activate_rollout_list: {}".format(len(activate_rollout_list)))
                activate_rollout_tokenized, vaild_indices = self.preprocess(activate_rollout_list)
                if activate_rollout_tokenized is None:
                    print(f"Turn {step}, node {node_rank} no valid rollouts, break")
                    break
                activate_indices = [activate_indices[i] for i in vaild_indices]
                print(f"Turn {step}, node {node_rank} activate_rollout_tokenized size: {len(activate_rollout_tokenized['input_ids'])}")
                activate_rollout_tokenized = DataProto.from_dict({
                    'input_ids': activate_rollout_tokenized['input_ids'],
                    'attention_mask': activate_rollout_tokenized['attention_mask'],
                    'position_ids': activate_rollout_tokenized['position_ids'],
                }, meta_info={"eos_token_id": self.tokenizer.eos_token_id})
                
                # call working group to rollout
                gen_output = self._generate_with_gpu_padding(activate_rollout_tokenized)
                meta_info = gen_output.meta_info
                print(f"Turn {step}, node {node_rank}, gen_output size: {len(gen_output.batch['responses'])}")
                responses = self.parsing_response(gen_output.batch['responses'])
            
            # result handling, interact with env, update rollout，active list
            assert len(responses) == len(activate_indices)
            updated_activate_indices = asyncio.run(self.stepwise_rollout_update(
                responses=responses, rollout_list=rollout_list, activate_indices=activate_indices 
            ))

            # save stepwise log
            self.log_stepwise(output_dir, global_steps, step, activate_indices, rollout_list)

            # update activate indices
            print(f"Turn {step}, node {node_rank} activate rollout size: {len(activate_indices)} -> {len(updated_activate_indices)}")
            activate_indices = updated_activate_indices
        
        # reset env，close env
        for rollout in rollout_list:
            rollout.env.close()

        # post-process to rollout class
        init_prompt_lists = []
        for rollout in rollout_list:
            init_prompt = self.tokenizer.apply_chat_template(
                rollout.message[0:2],
                add_generation_prompt=True,
                tools=rollout.tools,
                tokenize=False
            )
            init_prompt_lists.append(init_prompt)
        
        print(f"Global step {global_steps}, node {node_rank} Generation finished")

        if self.use_api:
            message_tensor = np.array(rollout_list, dtype=object)
        else:
            message_tensor = self.packing(
                init_prompt_lists=init_prompt_lists,
                rollout_list=rollout_list,
                meta_info=meta_info
            )
        return rollout_list, message_tensor
    