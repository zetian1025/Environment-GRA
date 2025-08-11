from abc import ABCMeta, abstractmethod
from typing import Any
from pydantic import BaseModel

class AbstractTool(metaclass=ABCMeta):
    '''Abstract base class for tools'''

    @abstractmethod
    def __call__(self, **kwargs) -> Any:
        '''Executes the tool with the given arguments'''
        ...

class ToolError(Exception):
    """Raised when a tool encounters an error."""

    def __init__(self, tool_name, command, error_reason):
        message = f"Error when using {tool_name} and performing command `{command}`."
        message += f"\nReason: {error_reason}"
        self.message = message

class ActionCallbackResponse(BaseModel):
    message: str = ""
    exit_status: bool = True

class FormatError(Exception):
    """Raised when a tool request can't be parsed."""

    def __init__(self, msg, head_msg="", format_meta=""):
        message = f"Your command isn't executed successfully due to parsing error. Here is the report.\n"
        message += f"Error: {msg}"
        if len(head_msg) > 0:
            message += f"\n{head_msg}"
        if len(format_meta) > 0:
            message += f"\n{format_meta}"
        self.message = message

class ToolInstance(BaseModel):
    name: str
    docstring: str | None = None
    arguments: dict | list[dict] | None = None

class ToolManagerConfig(BaseModel):
    strict: bool | None = True
    parsing_function: str | None = "xml"
    parsing_format: str | None = ""

class ActionParsingResponse(BaseModel):
    thought: str = ""
    action: ToolInstance = None
    failure_reason: str = ""
    exit_status: bool = True
