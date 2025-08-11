from pydantic import BaseModel
import yaml
from pathlib import Path
from typing_extensions import Self

from Scarffolds.parsing import XMLThoughtActionParser, JSONThoughtActionParser
from Scarffolds.base import ToolError, FormatError, ToolInstance, ToolManagerConfig, ActionCallbackResponse, ActionParsingResponse

from Scarffolds.tools import tools


class ToolManager:
    def __init__(self, config: ToolManagerConfig):
        self.tools = []
        if config.parsing_function == "xml":
            self.parsing_function = XMLThoughtActionParser(format=config.parsing_format)
        elif config.parsing_function == "json":
            self.parsing_function = JSONThoughtActionParser(format=config.parsing_format)
        else:
            msg = f"parsing function : {config.parsing_function} is not implementated."
            raise ValueError(msg)
        self.strict = config.strict

    @classmethod
    def from_config(cls, config: ToolManagerConfig) -> Self:
        return cls(config)

    def register(self, path: str | Path):
        if isinstance(path, str):
            path = Path(path)
        path = path.absolute()
        if not path.exists():
            msg = f"Config path '{path}' does not exist."
            raise ValueError(msg)
        config_data = yaml.safe_load(path.read_text())
        tool_config = ToolInstance(**config_data)
        if tool_config not in self.tools:
            self.tools.append(tool_config)
        else:
            msg = f"Repeated tool register for config {path}."
            raise ValueError(msg)
        return self
    
    def response_postprocess(self, response):
        try:
            thought, action = self.parsing_function(
                model_response=response,
                strict=self.strict,
                tools=self.tools
            )
        except FormatError as e:
            return ActionParsingResponse(
                failure_reason=e.message,
                exit_status=False
            )
        return ActionParsingResponse(
            thought=thought,
            action=action,
            exit_status=True
        )

    async def function_calling(self, action, **kwargs):
        tool = tools[action.name](**kwargs)
        try:
            message = await tool(**action.arguments)
        except ToolError as e:
            return ActionCallbackResponse(
                message=e.message,
                exit_status=False
            )
        return ActionCallbackResponse(
            message=message, 
            exit_status=True
        )