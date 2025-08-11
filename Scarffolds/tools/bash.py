from Scarffolds.base import AbstractTool, ToolError
from typing import Literal
from swerex.runtime.abstract import *

class Shell(AbstractTool):
    name: Literal["shell"] = "shell"

    def __init__(self, runtime, **kwargs):
        self.runtime = runtime

    def convert_json_to_str(self, new_str):
        new_str = new_str.replace("\\\\", "\\")
        return new_str

    async def call_action(self, is_interactive, expect, command, timeout):
        try:
            command = self.convert_json_to_str(command)
            response = await self.runtime.run_in_session(BashAction(
                command=command,
                is_interactive_command=is_interactive,
                check="ignore",
                timeout=timeout,
                expect=expect
            ))
        except Exception as e:
            raise ToolError(
                tool_name=self.name,
                command=command,
                error_reason=f"Ran into {e} when performing command `{command}` with arguments is_interactive={is_interactive}, expect={expect}."
            )
        return response
    
    async def __call__(
            self, 
            **kwargs
    ):
        is_interactive = kwargs.get("is_interactive", False)
        expect = kwargs.get("expect", [])
        command = kwargs.get("command", "")
        timeout = kwargs.get("timeout", 5)

        if not isinstance(expect, list) and not isinstance(expect, str):
            raise ToolError(
                tool_name=self.name,
                command=command,
                error_reason=f"argument `expect` should be string, but got {type(expect)}"
            )

        if len(expect) > 0:
            expect = [expect]
        else:
            expect = []

        response = await self.call_action(is_interactive, expect, command, timeout)
        if response.exit_code == None or response.exit_code == 0:
            return response.output
        else:
            message = f"{response.failure_reason}\n{response.output}"
            raise ToolError(
                tool_name=self.name,
                command=command,
                error_reason=message
            )