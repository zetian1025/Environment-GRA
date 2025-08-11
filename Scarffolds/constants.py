WEBSEARCH_LENGTH_MAXIMUM=1000
WEBSEARCH_LENGTH_MINIMUM=200
WEBSEARCH_WEB_NUM=5

JSON_RESPONSE_KEY={"thought": "think", "action": "action"}
JSON_TOOL_KEY={"name": "name", "arguments": "arguments"}

XML_RESPONSE_PATTERN = r"^<think>\n([\s\S]*?)\n<\/think>\n<tool_call>\n([\s\S]*?)\n<\/tool_call>$"