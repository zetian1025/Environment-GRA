import asyncio
from typing import Self, Union, Any
import shlex

import sys

from pydantic import BaseModel, Field

from swerex.deployment.abstract import AbstractDeployment
from swerex.deployment.config import DeploymentConfig, DockerDeploymentConfig, get_deployment
from swerex.runtime.abstract import CreateBashSessionRequest, CloseSessionRequest, BashAction
from Scarffolds.manager import ToolManager, ToolManagerConfig, ActionCallbackResponse, ActionParsingResponse

from Environment.repo import Repo

class EnvironmentConfig(BaseModel):
    deployment: DeploymentConfig = Field(
        default_factory=lambda: DockerDeploymentConfig(image="swe:latest")
    )
    tool_manager: ToolManagerConfig = Field(default_factory=lambda: ToolManagerConfig(strict=True, parsing_function="xml"))
    tools: list[str] | None = None

class Environment:
    def __init__(
        self,
        deployment: AbstractDeployment,
        tool_manager: ToolManager,
        tools: list[str],
        meta: Any=None
    ):
        super().__init__()
        self.deployment = deployment
        self.tool_manager = tool_manager
        if isinstance(tools, list):
            for tool_config in tools:
                self.tool_manager.register(tool_config)
        
        self.registered_repo = None
        self.meta = meta

    @classmethod
    def from_config(cls, config: EnvironmentConfig) -> Self:
        config = config.model_copy(deep=True)
        return cls(
            deployment=get_deployment(config.deployment),
            tool_manager=ToolManager.from_config(config.tool_manager),
            tools=config.tools,
        )
    
    def set_env_variables(self, env_variables: dict):
        if not env_variables:
            return
        _env_setters = [f"export {k}={shlex.quote(str(v))}" for k, v in env_variables.items()]
        command = " && ".join(_env_setters)
        asyncio.run(self.deployment.runtime.run_in_session(
            BashAction(command=command, check="raise")
        ))
    
    def _init_environment(self, session):
        asyncio.run(self.deployment.runtime.create_session(
            CreateBashSessionRequest(
                session=session,
                startup_timeout=60
            )
        ))
        self.set_env_variables({"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"})

    def mount_repository(self, repo: Repo):
        if repo is not None:
            repo.copy(self.deployment)
            self.registered_repo = repo
        else:
            raise ValueError("Repository cannot be None.")

    def reset_repository(self, session: str = "default"):
        startup_commands = [
            "export HOME=/root",
            "git config --global --add safe.directory /testbed",
            "git status",
            "git clean -fdq",
        ]
        asyncio.run(self.deployment.runtime.run_in_session(BashAction(
            command=" && ".join(startup_commands),
            session=session,
            check="ignore",
            error_msg="Failed to clean repository.",
            timeout=120
        )))

    def start(self) -> None:
        import time
        start = time.time()
        print("start func: {}".format(time.time()-start))
        asyncio.run(self.deployment.start())
        print("deployment: {}".format(time.time()-start))
        self._init_environment(session="default")
        self._init_environment(session="submit")
        print("submit: {}".format(time.time()-start))
        self.reset_repository(session="default")
        self.reset_repository(session="submit")
        print("init_repo: {}".format(time.time()-start))


    def close(self) -> None:
        asyncio.run(self.deployment.runtime.close_session(CloseSessionRequest(session="default")))
        asyncio.run(self.deployment.runtime.close_session(CloseSessionRequest(session="submit")))
        asyncio.run(self.deployment.stop())

    def env_variables(self) -> dict:
        return {
            "runtime": self.deployment.runtime,
            "env": self
        }

    async def interaction(self, input: str) -> tuple[ActionParsingResponse, Union[ActionCallbackResponse, None]]:
        processed_response = self.tool_manager.response_postprocess(input)
        if processed_response.exit_status == False:
            return processed_response, None
        response = await self.tool_manager.function_calling(
            action=processed_response.action,
            **self.env_variables()
        )
        return processed_response, response