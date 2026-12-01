import json
import os
import re
from typing import Any, Dict

import httpx


class IntentTool:
    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        message = payload.get("message", "").strip()
        if not message:
            return {"intent": "unknown", "action": None, "slots": {}}

        llm_response = self._invoke_llm(message)
        if llm_response:
            return llm_response

        return {"intent": "unknown", "action": None, "slots": {}}

    def _invoke_llm(self, message: str) -> Dict[str, Any]:
        endpoint = os.getenv("LLM_API_URL")
        if not endpoint:
            return {}

        api_key = os.getenv("LLM_API_KEY")
        model = os.getenv("LLM_API_MODEL", "gpt-3.5-turbo")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        prompt = (
            "你是一个银行信贷对话的意图解析器。"
            "请分析用户输入，并以 JSON 格式返回以下结构："
            "{\n  \"intent\": \"submit_application|query_status|query_result|cancel_application|provide_supporting_documents|resubmit_application|unknown\",\n"
            "  \"action\": \"submit_application|query_status|query_result|cancel_application|collect_documents|resubmit_application|none\",\n"
            "  \"slots\": {\"customer_id\": \"...\", \"customer_name\": \"...\", \"loan_amount\": ..., \"loan_purpose\": \"...\", \"product_type\": \"...\", \"credit_info\": {\"score\": ...}}\n}"
            "只返回 JSON，不要添加额外说明。"
        )
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": "你是意图解析器，提取用户意图和槽位。"},
                {"role": "user", "content": prompt + "\n用户输入：" + message},
            ],
            "temperature": 0.0,
            "max_tokens": 250,
        }

        try:
            response = httpx.post(endpoint, json=body, headers=headers, timeout=20.0)
            response.raise_for_status()
            data = response.json()
            content = self._extract_text(data)
            if not content:
                return {}
            parsed = self._parse_json(content)
            if self._validate_intent(parsed):
                return parsed
        except Exception:
            return {}
        return {}

    def _extract_text(self, data: Dict[str, Any]) -> str:
        if isinstance(data, dict) and "choices" in data:
            choices = data["choices"]
            if choices and isinstance(choices, list):
                first = choices[0]
                if isinstance(first, dict):
                    message = first.get("message") or first.get("text")
                    if isinstance(message, dict):
                        return message.get("content", "")
                    if isinstance(message, str):
                        return message
        if isinstance(data, dict) and "content" in data:
            return data["content"]
        return ""

    def _parse_json(self, text: str) -> Dict[str, Any]:
        if not text:
            return {}
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}

    def _validate_intent(self, parsed: Dict[str, Any]) -> bool:
        return bool(
            parsed
            and "intent" in parsed
            and "action" in parsed
            and isinstance(parsed.get("slots", {}), dict)
        )
