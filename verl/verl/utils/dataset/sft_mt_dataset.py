# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
SFT dataset
- We assume user pass a single parquet file.
- We load all the data into the memory.
Each parquet file contains
"""

from typing import List, Union

import pandas as pd

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizer

from verl.utils.fs import copy_to_local
from verl.utils.model import compute_position_id_with_mask
from verl.utils import hf_tokenizer


class SFTDataset(Dataset):
    """
    This is an in-memory SFTDataset

    Arguments:
        config (OmegaConf): the data config
    """

    def __init__(self, parquet_files: Union[str, List[str]], tokenizer, config):

        max_length = config.get('max_length', 1024)
        truncation = config.get('truncation', 'error')
        self.message_key = config.get('message_key', 'message')

        assert truncation in ['error', 'left', 'right']
        self.truncation = truncation

        if not isinstance(parquet_files, List):
            parquet_files = [parquet_files]

        self.parquet_files = parquet_files
        if isinstance(tokenizer, str):
            tokenizer = hf_tokenizer(tokenizer)
        self.tokenizer: PreTrainedTokenizer = tokenizer

        self.max_length = max_length

        self._download()
        self._read_files_and_tokenize()

    def _download(self):
        for i, parquet_file in enumerate(self.parquet_files):
            self.parquet_files[i] = copy_to_local(parquet_file, verbose=True)

    def _read_files_and_tokenize(self):

        def series_to_item(ls):
            import pandas, numpy
            while isinstance(ls, (pandas.core.series.Series, numpy.ndarray)) and len(ls) == 1:
                ls = ls[0]
            return ls

        dataframes = []
        for parquet_file in self.parquet_files:
            # read parquet files and cache
            dataframe = pd.read_parquet(parquet_file)
            dataframes.append(dataframe)
        self.dataframe = pd.concat(dataframes)
        self.messages = self.dataframe[self.message_key]
        self.messages = self.messages.tolist()

    def __len__(self):
        return len(self.messages)

    def __getitem__(self, item):
        tokenizer = self.tokenizer

        message = self.messages[item]

        # string
        message_ids, message_masks, loss_masks = [], [], []

        prompt_output = tokenizer.apply_chat_template(message[:2], add_generation_prompt=True, tokenize=False)
        prompt_output = prompt_output + "<think>\n"
        prompt_ids_output = tokenizer.encode(prompt_output, return_tensors='pt', add_special_tokens=False)
        prompt_ids = prompt_ids_output[0]
        prompt_attention_mask = torch.ones_like(prompt_ids, dtype=torch.int64)
        prompt_loss_mask = prompt_attention_mask.clone()
        prompt_loss_mask[:] = 0

        message_ids.append(prompt_ids)
        message_masks.append(prompt_attention_mask)
        loss_masks.append(prompt_loss_mask)

        system_message_user = tokenizer.apply_chat_template([{"role": "user", "content": ""}], return_tensors='pt', add_special_tokens=False, return_dict=True, add_generation_prompt=False)

        system_message_assistant = tokenizer.apply_chat_template([{"role": "assistant", "content": ""}], return_tensors='pt', add_special_tokens=False, return_dict=True, add_generation_prompt=False)

        system_length_user = len(system_message_user['input_ids'][0][:-2]) + len(tokenizer.encode("<think>\n"))
        system_length_assistant = len(system_message_assistant['input_ids'][0][:-2]) + len(tokenizer.encode("<think>\n"))

        for message_part in message[2:]:
            if message_part['role'] == 'assistant':
                message_item = tokenizer.apply_chat_template([message_part], return_tensors='pt', add_special_tokens=False, return_dict=True)
                input_ids = message_item['input_ids'][0][system_length_assistant:]
                attention_mask = message_item['attention_mask'][0][system_length_assistant:]
                loss_mask = torch.ones_like(attention_mask, dtype=torch.int64)
                loss_mask[-1] = 0  # mask out the last token in response
            else:
                message_item = tokenizer.apply_chat_template([message_part], add_generation_prompt=True, return_tensors='pt', add_special_tokens=False, return_dict=True)
                input_ids = message_item['input_ids'][0][system_length_user:]
                attention_mask = message_item['attention_mask'][0][system_length_user:]
                loss_mask = torch.zeros_like(attention_mask, dtype=torch.int64)
            message_ids.append(input_ids)
            message_masks.append(attention_mask)
            loss_masks.append(loss_mask)

        input_ids = torch.cat(message_ids, dim=-1)
        attention_mask = torch.cat(message_masks, dim=-1)
        loss_mask = torch.cat(loss_masks, dim=-1)

        # padding to max length
        sequence_length = input_ids.shape[0]
        if sequence_length < self.max_length:
            padded_input_ids = torch.ones(size=(self.max_length - sequence_length,),
                                          dtype=input_ids.dtype) * self.tokenizer.pad_token_id
            padded_attention_mask = torch.zeros(size=(self.max_length - sequence_length,), dtype=attention_mask.dtype)

            input_ids = torch.cat((input_ids, padded_input_ids))
            attention_mask = torch.cat((attention_mask, padded_attention_mask))
            loss_mask = torch.cat((loss_mask, padded_attention_mask))

        elif sequence_length > self.max_length:
            if self.truncation == 'left':
                # actually, left truncation may not be reasonable
                input_ids = input_ids[-self.max_length:]
                attention_mask = attention_mask[-self.max_length:]
                loss_mask = loss_mask[-self.max_length:]
            elif self.truncation == 'right':
                input_ids = input_ids[:self.max_length]
                attention_mask = attention_mask[:self.max_length]
                loss_mask = loss_mask[:self.max_length]
            elif self.truncation == 'error':
                raise NotImplementedError(f'{sequence_length=} is larger than {self.max_length=}')
            else:
                raise NotImplementedError(f'Unknown truncation method {self.truncation}')

        position_ids = compute_position_id_with_mask(attention_mask)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'position_ids': position_ids,
            'loss_mask': loss_mask
        }
