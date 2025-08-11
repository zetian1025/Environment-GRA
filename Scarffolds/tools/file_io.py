from pathlib import Path
from Scarffolds.base import AbstractTool, ToolError
from swerex.runtime.abstract import ReadFileRequest, WriteFileRequest, BashAction
from typing import Literal
import aiofiles
import os

Command = Literal[
    "insert",
    "replace",
    "view",
    "create"
]

class Editor(AbstractTool):
    name: Literal["editor"] = "editor"

    def __init__(self, runtime, **kwargs):
        self.runtime = runtime

    async def _get_context(self, command):
        if self.runtime == None:
            return os.path.realpath()
        r = await self.runtime.run_in_session(BashAction(command="pwd", check="ignore", timeout=5))
        if r.exit_code == None or r.exit_code == 0:
            return r.output
        else:
            raise ToolError(
                tool_name=self.name,
                command=command,
                error_reason=f"Failed to get current path. {r.failure_reason}\n{r.output}"
            )
    
    def convert_to_integer(self, command, key, value):
        try:
            output = int(value)
        except ValueError as e:
            raise ToolError(
                tool_name=self.name,
                command=command,
                error_reason=f"The value of Key {key} can't be converted into an integer."
            )
        return output

    def convert_json_to_str(self, new_str):
        new_str = new_str.replace("\\\\", "\\")
        return new_str

    async def __call__(
            self, **kwargs
    ):
        if "command" not in kwargs.keys() or "path" not in kwargs.keys():
            raise ToolError(
                tool_name=self.name,
                command="",
                error_reason=f"command and path are required. Currently: {kwargs.keys()}"
            )
        _path = kwargs.get("path")
        command = kwargs.get("command")
        newline = kwargs.get("newline", '\n')
        if not isinstance(newline, str) or len(newline) == 0:
            raise ToolError(
                tool_name=self.name,
                command=command,
                error_reason=f"argument `newline` should be a valid string."
            )
        absolute_path = await self._get_context(command)
        _path = os.path.join(absolute_path, _path)
        if command == 'insert':
            if "insert_line" not in kwargs.keys() or "new_str" not in kwargs.keys():
                raise ToolError(
                    tool_name=self.name,
                    command=command,
                    error_reason=f"arguments 'insert_line' and 'new_str' are required. Currently: {kwargs.keys()}"
                )
            new_str = kwargs.get("new_str")
            # if "start_line" in kwargs.keys() or "end_line" in kwargs.keys():
            #     raise ToolError(
            #         tool_name=self.name,
            #         command=command,
            #         error_reason=f"arguments 'start_line' and 'end_line' are not required. Currently: {kwargs.keys()}"
            #     )
            insert_line = self.convert_to_integer(command, "insert_line", kwargs.get("insert_line"))
            return await self.insert(_path, insert_line, new_str, newline)
        elif command == 'replace':
            if "start_line" not in kwargs.keys() or "end_line" not in kwargs.keys() or "new_str" not in kwargs.keys():
                raise ToolError(
                    tool_name=self.name,
                    command=command,
                    error_reason=f"arguments 'start_line', 'end_line' and 'new_str' are required. Currently: {kwargs.keys()}"
                )
            # if "insert_line" in kwargs.keys():
            #     raise ToolError(
            #         tool_name=self.name,
            #         command=command,
            #         error_reason=f"argument 'insert_line' is not required. Currently: {kwargs.keys()}"
            #     )
            start_line = self.convert_to_integer(command, "start_line", kwargs.get("start_line"))
            end_line = self.convert_to_integer(command, "end_line", kwargs.get("end_line"))
            new_str = kwargs.get("new_str")
            return await self.replace(_path, start_line, end_line, new_str, newline)
        elif command == 'view':
            if "start_line" not in kwargs.keys() or "end_line" not in kwargs.keys():
                raise ToolError(
                    tool_name=self.name,
                    command=command,
                    error_reason=f"arguments 'start_line' and 'end_line' are required. Currently: {kwargs.keys()}"
                )
            # if "insert_line" in kwargs.keys():
            #     raise ToolError(
            #         tool_name=self.name,
            #         command=command,
            #         error_reason=f"argument 'insert_line' is not required. Currently: {kwargs.keys()}"
            #     )
            start_line = self.convert_to_integer(command, "start_line", kwargs.get("start_line"))
            end_line = self.convert_to_integer(command, "end_line", kwargs.get("end_line"))
            return await self.view(_path, start_line, end_line, newline)
        elif command == 'create':
            # if "insert_line" in kwargs.keys() or 'start_line' in kwargs.keys() or "end_line" in kwargs.keys():
            #     raise ToolError(
            #         tool_name=self.name,
            #         command=command,
            #         error_reason=f"argument 'insert_line' 'start_line' 'end_line' are not required. Currently: {kwargs.keys()}"
            #     )
            new_str = kwargs.get("new_str", "")
            return await self.create(_path, new_str, newline)
        else:
            raise ToolError(
                tool_name=self.name,
                command=command,
                error_reason=f"command {command} is not found."
            )

    async def read_file(self, command, path: Path):
        try:
            if self.runtime == None:
                async with aiofiles.open(path, mode='r') as f:
                    return await f.read()
            else:
                response = await self.runtime.read_file(ReadFileRequest(path=str(path)))
                return response.content
        except Exception as e:
            raise ToolError(
                tool_name=self.name,
                command=command,
                error_reason=f"Ran into {e} while trying to read {path}"
            )

    async def write_file(self, command, path: Path, file: str, newline: str):
        file = self.convert_json_to_str(file)
        try:
            if self.runtime == None:
                async with aiofiles.open(path, mode='w', newline=newline) as f:
                    await f.write(file)
            else:
                await self.runtime.write_file(WriteFileRequest(content=file, path=path))
        except Exception as e:
            raise ToolError(
                tool_name=self.name,
                command=command,
                error_reason=f"Ran into {e} while trying to write to {path}"
            )

    async def insert(self, path: Path, insert_line: int, new_str: str, newline: str):
        file_content = await self.read_file("insert", path)
        splitted_input_text = file_content.split(newline)
        new_text = new_str.split(newline)
        if insert_line > len(splitted_input_text) or insert_line <= 0:
            raise ToolError(
                tool_name=self.name,
                command='insert',
                error_reason=f"Insert line number (currently {insert_line}) is out of bound. Insert line number should be between {1} and {len(splitted_input_text)}."
            )
        insert_line -= 1
        updated_text = splitted_input_text[:insert_line] + new_text + splitted_input_text[insert_line:]
        updated_text = newline.join(updated_text)
        await self.write_file("insert", path, updated_text, newline)
        message = "Insert success."
        return message

    async def replace(self, path: Path, start_line: int, end_line: int, new_str: str, newline: str):
        file_content = await self.read_file("replace", path)
        splitted_input_text = file_content.split(newline)
        new_text = new_str.split(newline)
        if start_line <= 0:
            raise ToolError(
                tool_name=self.name,
                command="replace",
                error_reason=f"Start line number(currently {start_line}) should be equal or greater than 1."
            )
        if start_line > end_line:
            raise ToolError(
                tool_name=self.name,
                command='replace',
                error_reason=f"Start line number (currently {start_line}) should be equal or smaller than end line number (currently {end_line}). "
            )
        if end_line > len(splitted_input_text):
            raise ToolError(
                tool_name=self.name,
                command='replace',
                error_reason=f"End line number (currently {end_line}) is out of bound. Maximum line number is {len(splitted_input_text)}."
            )
        start_line -= 1
        updated_text = splitted_input_text[:start_line] + new_text + splitted_input_text[end_line:]
        updated_text = newline.join(updated_text)
        await self.write_file("replace", path, updated_text, newline)
        message = "Replace success."
        return message

    async def view(self, path, start_line: int, end_line: int, newline: str):
        file_content = await self.read_file("view", path)
        splitted_input_text = file_content.split(newline)
        if start_line <= 0:
            raise ToolError(
                tool_name=self.name,
                command="view",
                error_reason=f"Start line number(currently {start_line}) should be equal or greater than 1."
            )
        if start_line > end_line:
            raise ToolError(
                tool_name=self.name,
                command='view',
                error_reason=f"Start line number(currently {start_line}) can't be bigger end line({end_line}). "
            )
        if end_line > len(splitted_input_text):
            raise ToolError(
                tool_name=self.name,
                command='view',
                error_reason=f"End line number (currently {end_line}) is out of bound. Maximum line number is {len(splitted_input_text)}."
            )
        message_content = ""
        for idx, line_text in enumerate(splitted_input_text[start_line-1:end_line]):
            message_content += f"{idx + start_line}:{line_text}"
            message_content += newline
        message = f"[Editor] Filename: {path}, Line {start_line}:{end_line}"
        message += f"\n{message_content}"
        return message
    
    async def create(self, path, new_str: str, newline: str):
        await self.write_file("create", path, new_str, newline)
        message = "Create new file success."
        return message
