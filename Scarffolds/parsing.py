import json
from abc import ABC, abstractmethod
import re

from pydantic import BaseModel
import textwrap
from textwrap import dedent

from Scarffolds.base import FormatError, ToolInstance
from Scarffolds.constants import JSON_RESPONSE_KEY, JSON_TOOL_KEY, XML_RESPONSE_PATTERN

class AbstractParseFunction(ABC):
    """
    Abstract class for parsing functions.
    We use get to generate the right parser based on the name of the parser.
    """

    error_message: str

    @abstractmethod
    def __call__(self, model_response, tools: list[ToolInstance], strict=False) -> tuple[str, str]:
        raise NotImplementedError

    @property
    def format_error_template(self):
        return textwrap.dedent(self.error_message)
    
def action_parsing(action_instance, strict, tools):
    tool_name = JSON_TOOL_KEY['name']
    tool_arguments = JSON_TOOL_KEY['arguments']
    tools_dict = {c.name: c for c in tools}
    tool_template = tools_dict.get(action_instance[tool_name])

    # Handle tool parsing based on strict mode
    if tool_template is None:
        if strict:
            msg = f"Tool '{action_instance[tool_name]}' not found in list of available tools."
            raise FormatError(msg)
    else:
        if tool_template.arguments:
            if isinstance(tool_template.arguments, list):
                arguments_list = [i['name'] for i in tool_template.arguments]
            else:
                arguments_list = [tool_arguments.arguments['name']]
            if isinstance(action_instance[tool_arguments], str):
                try:
                    action_instance[tool_arguments] = json.loads(action_instance[tool_arguments])
                except json.JSONDecodeError:
                    action_instance[tool_arguments] = {}  # or whatever default you want
            for argument in action_instance[tool_arguments].keys():
                if argument not in arguments_list:
                    msg = f"Argument {argument} is not allowed for Tool {action_instance[tool_name]}"
                    raise FormatError(msg)
    
    updated_action_instance = ToolInstance(
        name=action_instance[tool_name],
        arguments=action_instance[tool_arguments]
    )
    return updated_action_instance


class XMLThoughtActionParser(AbstractParseFunction, BaseModel):
    
    error_message: str = dedent("""\
    You must always include <think></think> and <tool_call></tool_call> as part of your response. Make sure you do not have multiple think/tool_call tags. An automatic post-processing step will convert the JSON's escaped characters to their original form. For example: "\\\\" -> "\\".
    Please make sure your output precisely matches the following format:
    """)
    format: str = ""

    def __call__(self, model_response: str, tools: list[ToolInstance], strict=False) -> tuple[str, ToolInstance]:
        match = re.match(XML_RESPONSE_PATTERN, model_response)
        if not match:
            match = re.match(r"^<think>\n([\s\S]*?)\n<\/think>\n\n<tool_call>\n([\s\S]*?)\n<\/tool_call>$", model_response)
            if not match:
                msg = f"Response is unable to be parsed."
                raise FormatError(msg, self.error_message, self.format)
        thought_instance = match.group(1)
        action_instance = match.group(2)
        try:
            action_instance = json.loads(action_instance)
            if not isinstance(action_instance, dict):
                msg = f"Tool instance is not valid JSON. Raw output: {match.group(2)}"
                raise FormatError(msg, self.error_message, self.format)

            tool_keys = JSON_TOOL_KEY.values()
            for key in tool_keys:
                if key not in action_instance:
                    msg = f"Key '{key}' is missing from JSON."
                    raise FormatError(msg, self.error_message, self.format)
            
            updated_action_instance = action_parsing(action_instance, strict, tools)
            return thought_instance, updated_action_instance
        
        except json.JSONDecodeError:
            msg = f"Tool instance is not valid JSON. Raw output: {action_instance}"
            raise FormatError(msg, self.error_message, self.format)

class JSONThoughtActionParser(AbstractParseFunction, BaseModel):

    error_message: str = dedent("""\
    Please make sure your output is valid JSON and includes the "think" and "tool_call" fields. An automatic post-processing step will convert the JSON's escaped characters to their original form. For example: "\\\\" -> "\\".
    Your output should precisely match the following format:
    """)
    format: str = ""

    def __call__(self, model_response: str, tools: list[ToolInstance], strict=False) -> tuple[str, ToolInstance]:
        try:
            data = json.loads(model_response)
            if not isinstance(data, dict):
                msg = "Model output is not a JSON object."
                raise FormatError(msg, self.error_message, self.format)

            # Check if required keys are present
            required_keys = JSON_RESPONSE_KEY.values()
            for key in required_keys:
                if key not in data:
                    msg = f"Key '{key}' is missing from model output."
                    raise FormatError(msg, self.error_message, self.format)

            # Check structure of 'tool' key
            action_key = JSON_RESPONSE_KEY["action"]
            action_instance = data[action_key]
            if not isinstance(action_instance, dict):
                msg = f"Value of '{action_key}' key is not a JSON object."
                raise FormatError(msg, self.error_message, self.format)

            # Check if required keys are present in 'tool' object
            tool_keys = JSON_TOOL_KEY.values()
            for key in tool_keys:
                if key not in action_instance:
                    msg = f"Key '{key}' is missing from {action_key} object."
                    raise FormatError(msg, self.error_message, self.format)

            thought_key = JSON_RESPONSE_KEY["thought"]
            thought_instance = data[thought_key]
            updated_action_instance = action_parsing(action_instance, strict, tools)
            return thought_instance, updated_action_instance
        
        except json.JSONDecodeError:
            msg = f"Response is not valid JSON.\n Raw output: {model_response} "
            raise FormatError(msg, self.error_message, self.format)
