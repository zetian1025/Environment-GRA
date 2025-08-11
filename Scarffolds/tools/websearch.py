import httpx  # 使用 httpx 替代 requests
import json
from typing import Literal
from Scarffolds.base import AbstractTool, ToolError
from Scarffolds.constants import *

class WebSearch(AbstractTool):
    name: Literal["WebSearch"] = "WebSearch"

    def __init__(self, **kwargs):
        self.url_cn = ""
        self.authorization_cn = ""
        self.url_us = ""
        self.authorization_us = ""
    
    def prepare_request(self, query, domain):
        if domain == "cn":
            headers = {
                "Authorization": f"Bearer {self.authorization_cn}",
                "Content-Type": "application/json"
            }
        elif domain == "us":
            headers = {
                "Authorization": f"Bearer {self.authorization_us}",
                "Content-Type": "application/json"
            }
        else:
            raise ToolError(
                tool_name=self.name,
                command="",
                error_reason="argument {{domain}} should be cn or us."
            )
        payload = json.dumps({
            "query": query,
            "summary": True,
            "freshness": "noLimit",
            "count": WEBSEARCH_WEB_NUM * 2
        })
        return headers, payload

    def postprocess(self, response):
        webpages = response['data']['webPages']['value']
        raw_content = []
        for content in webpages:
            if len(raw_content) >= WEBSEARCH_WEB_NUM:
                break
            if len(content["summary"]) < WEBSEARCH_LENGTH_MINIMUM:
                continue
            raw_content.append(content)
        filtered_context = ""
        for idx, content in enumerate(raw_content):
            url = content["url"]
            context = content["summary"][:WEBSEARCH_LENGTH_MAXIMUM]
            filtered_context += f"[{idx + 1}] {url}"
            filtered_context += "\n"
            filtered_context += f"{context}"
            filtered_context += "\n\n"
        return filtered_context

    async def __call__(self, **kwargs):
        if "query" not in kwargs.keys() or "domain" not in kwargs.keys():
            raise ToolError(
                tool_name=self.name,
                command="",
                error_reason="argument {{query}} and {{domain}} are required."
            )
        query = kwargs.get("query")
        domain = kwargs.get("domain")
        headers, payload = self.prepare_request(query, domain)
        try:
            async with httpx.AsyncClient() as client:  # 使用 httpx 的异步客户端
                if domain == 'cn':
                    response = await client.post(self.url_cn, headers=headers, data=payload)
                elif domain == 'us':
                    response = await client.post(self.url_us, headers=headers, data=payload)
                else:
                    raise ToolError(
                        tool_name=self.name,
                        command="",
                        error_reason="argument {{domain}} should be cn or us."
                    )
        except Exception as e:
            raise ToolError(
                tool_name=self.name,
                command="",
                error_reason=f"Ran into {e} while trying to perform web search with query {query}"
            )
        if response.status_code != 200:
            raise ToolError(
                tool_name=self.name,
                command="",
                error_reason=f"response code {response.status_code}, which is not 200."
            )
        return self.postprocess(response.json())

# 测试代码
async def main():
    tool = WebSearch()
    response = await tool(query="openrlhf unable to install ray dashboard", domain="cn")
    print(response.message)

if __name__ == '__main__':
    import asyncio
    asyncio.run(main())