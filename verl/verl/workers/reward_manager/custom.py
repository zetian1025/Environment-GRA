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

from verl import DataProto
from verl.utils.reward_score import _default_compute_score
import torch


class CustomRewardManager:
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, compute_score=None) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or _default_compute_score

    def verify(self, data):
        reward_tensors = self.compute_score(data)
        return reward_tensors

    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        # already_print_data_sources = {}
        reward_tensors = self.compute_score(data)
        # if data_source not in already_print_data_sources:
        #     already_print_data_sources[data_source] = 0
        # if already_print_data_sources[data_source] < self.num_examine:
        #     already_print_data_sources[data_source] += 1
        for i in range(len(data.batch['prompts'])):
            print("[prompt]", data.batch['prompts'][i])
            print("[score]", torch.sum(reward_tensors[i]))

        return reward_tensors
