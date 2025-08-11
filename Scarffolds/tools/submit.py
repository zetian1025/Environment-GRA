from Scarffolds.base import AbstractTool, ToolError
from swerex.runtime.abstract import BashAction
from typing import Literal
import os


class Submit(AbstractTool):
    name: Literal["submit"] = "submit"

    def __init__(self, env, **kwargs):
        self.env = env

    async def __call__(self, **kwargs):
        if self.env.registered_repo == None:
            repo_path = "/testbed"
        else:
            repo_path = "/" + os.path.basename(self.env.registered_repo.path)
        try:
            response = await self.env.deployment.runtime.run_in_session(
                BashAction(
                    command=" && ".join([
                        f"cd {repo_path}",
                        '''if [ -s "/root/test.patch" ]; then
                        git apply -R < "/root/test.patch"
                        fi''',
                        "git add -A",
                        "git diff --cached > /root/model.patch",
                        "cat /root/model.patch"
                    ]),
                    session="submit"
                )
            )
        except Exception as e:
            raise ToolError(
                tool_name=self.name,
                command="submit",
                error_reason=f"Ran into {e} when performing command `submit`"
            )
        if response.exit_code == None or response.exit_code == 0:
            return response.output
        else:
            message = f"{response.failure_reason}\n{response.output}"
            raise ToolError(
                tool_name=self.name,
                command="submit",
                error_reason=message
            )



