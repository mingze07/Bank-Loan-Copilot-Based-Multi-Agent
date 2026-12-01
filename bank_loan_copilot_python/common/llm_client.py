import importlib
import json
import os
from typing import Any, Dict, List, Optional

import httpx
from bank_loan_copilot_python.common.audit import write_audit_event

openai: Any = None
try:
    openai = importlib.import_module("openai")
except ImportError:  # pragma: no cover
    openai = None


class LLMClient:
    def __init__(
        self,
        provider: Optional[str] = None,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.provider = (provider or os.getenv("LLM_API_PROVIDER", "openai")).lower()
        self.api_url = api_url or os.getenv("LLM_API_URL")
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.model = model or os.getenv("LLM_API_MODEL", "gpt-3.5-turbo")
        self.embedding_model = os.getenv("LLM_EMBEDDING_MODEL", "text-embedding-3-small")
        self.embedding_provider = os.getenv("LLM_EMBEDDING_PROVIDER", "simple").lower()
        self.openai_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
        self.azure_api_base = os.getenv("AZURE_OPENAI_API_BASE")
        self.azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2023-05-15")
        self.azure_deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
        self.qwen_api_base = os.getenv("QWEN_API_BASE", "https://openai.api.qwen.ai/v1")

        self._openai_client = None
        if self.provider in {"openai", "azure"} and openai and self.api_key:
            self._initialize_openai_client()

    def _initialize_openai_client(self) -> None:
        """兼容 OpenAI/Azure Python SDK v1/v2 的初始化方式。"""
        api_base = self.azure_api_base if self.provider == "azure" else self.openai_base
        if hasattr(openai, "OpenAI"):
            kwargs: Dict[str, Any] = {"api_key": self.api_key}
            if api_base:
                kwargs["base_url"] = api_base
            if self.provider == "azure":
                if hasattr(openai, "AzureOpenAI"):
                    azure_kwargs = {
                        "api_key": self.api_key,
                        "api_version": self.azure_api_version,
                    }
                    if self.azure_api_base:
                        azure_kwargs["azure_endpoint"] = self.azure_api_base
                    self._openai_client = openai.AzureOpenAI(**azure_kwargs)
                    return
                kwargs["api_type"] = "azure"
                kwargs["api_version"] = self.azure_api_version
            try:
                self._openai_client = openai.OpenAI(**kwargs)
            except TypeError:
                if "base_url" in kwargs:
                    kwargs["api_base"] = kwargs.pop("base_url")
                self._openai_client = openai.OpenAI(**kwargs)
        else:
            openai.api_key = self.api_key
            if api_base:
                setattr(openai, "api_base", api_base)
            if self.provider == "azure":
                setattr(openai, "api_type", "azure")
                setattr(openai, "api_version", self.azure_api_version)
            self._openai_client = openai

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        try:
            if self.provider in {"openai", "azure"} and self._openai_client and self.api_key:
                result = self._openai_chat_completion(messages, temperature, max_tokens)
            elif self.provider == "qwen":
                result = self._qwen_http_chat_completion(messages, temperature, max_tokens)
            elif self.api_url:
                result = self._http_chat_completion(messages, temperature, max_tokens)
            else:
                raise RuntimeError("No configured LLM provider for chat completion")
            write_audit_event({"event": "llm_call", "operation": "chat", "provider": self.provider, "model": self.model, "status": "success"})
            return result
        except Exception:
            write_audit_event({"event": "llm_call", "operation": "chat", "provider": self.provider, "model": self.model, "status": "failed"})
            raise

    def embed_text(self, texts: List[str]) -> List[List[float]]:
        try:
            if self.embedding_provider == "simple":
                result = [self._simple_embedding(text) for text in texts]
                backend = "simple"
            elif self.provider in {"openai", "azure"} and self._openai_client and self.api_key:
                result = self._openai_embed_text(texts)
                backend = self.provider
            elif self.provider == "qwen":
                result = self._qwen_http_embed_text(texts)
                backend = self.provider
            elif self.api_url:
                result = self._http_embed_text(texts)
                backend = "http"
            else:
                result = [self._simple_embedding(text) for text in texts]
                backend = "simple"
            write_audit_event({"event": "llm_call", "operation": "embedding", "provider": backend, "model": self.model, "status": "success", "items": len(texts)})
            return result
        except Exception:
            write_audit_event({"event": "llm_call", "operation": "embedding", "provider": self.provider, "model": self.model, "status": "failed", "items": len(texts)})
            write_audit_event({"event": "llm_call", "operation": "embedding", "provider": "simple", "model": "fallback", "status": "success", "items": len(texts)})
            return [self._simple_embedding(text) for text in texts]

    def _simple_embedding(self, text: str, dim: int = 128) -> List[float]:
        vector = [0.0] * dim
        for index, char in enumerate(text[:dim]):
            vector[index] = (ord(char) % 97) / 97.0
        return vector

    def _http_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = self._build_headers()
        response = httpx.post(self.api_url, json=body, headers=headers, timeout=30.0)
        response.raise_for_status()
        return self._extract_chat_text(response.json())

    def _http_embed_text(self, texts: List[str]) -> List[List[float]]:
        body = {"model": self.model, "input": texts}
        headers = self._build_headers()
        response = httpx.post(self.api_url, json=body, headers=headers, timeout=30.0)
        response.raise_for_status()
        return self._extract_embedding_vectors(response.json())

    def _qwen_http_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        url = self.api_url or f"{self.qwen_api_base}/chat/completions"
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = self._build_headers(qwen=True)
        response = httpx.post(url, json=body, headers=headers, timeout=30.0)
        response.raise_for_status()
        return self._extract_chat_text(response.json())

    def _qwen_http_embed_text(self, texts: List[str]) -> List[List[float]]:
        url = self.api_url or f"{self.qwen_api_base}/embeddings"
        body = {"model": self.model, "input": texts}
        headers = self._build_headers(qwen=True)
        response = httpx.post(url, json=body, headers=headers, timeout=30.0)
        response.raise_for_status()
        return self._extract_embedding_vectors(response.json())

    def _build_headers(self, qwen: bool = False) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            if self.provider == "azure":
                headers["api-key"] = self.api_key
            elif qwen:
                headers["Authorization"] = f"Bearer {self.api_key}"
            else:
                headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _openai_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        if self.provider == "azure":
            deployment = self.azure_deployment_name or self.model
            if hasattr(self._openai_client, "chat") and hasattr(self._openai_client.chat, "completions"):
                response = self._openai_client.chat.completions.create(
                    model=deployment,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            elif hasattr(self._openai_client, "chat") and hasattr(self._openai_client.chat, "create"):
                response = self._openai_client.chat.create(
                    model=deployment,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            else:
                response = self._openai_client.ChatCompletion.create(
                    deployment_id=deployment,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
        else:
            if hasattr(self._openai_client, "chat") and hasattr(self._openai_client.chat, "completions"):
                response = self._openai_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            elif hasattr(self._openai_client, "chat") and hasattr(self._openai_client.chat, "create"):
                response = self._openai_client.chat.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            else:
                response = self._openai_client.ChatCompletion.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
        return self._extract_chat_text(response)

    def _openai_embed_text(self, texts: List[str]) -> List[List[float]]:
        model_name = self.azure_deployment_name or self.embedding_model if self.provider == "azure" else self.embedding_model
        if hasattr(self._openai_client, "embeddings"):
            response = self._openai_client.embeddings.create(model=model_name, input=texts)
        elif hasattr(self._openai_client, "Embedding"):
            response = self._openai_client.Embedding.create(model=model_name, input=texts)
        else:
            response = self._openai_client.Embedding.create(model=model_name, input=texts)
        return self._extract_embedding_vectors(response)

    def _normalize_payload(self, payload: Any) -> Any:
        if hasattr(payload, "model_dump"):
            return payload.model_dump()
        if hasattr(payload, "dict"):
            return payload.dict()
        return payload

    def _extract_chat_text(self, payload: Dict[str, Any]) -> str:
        payload = self._normalize_payload(payload)
        if not payload:
            return ""
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            message = first.get("message") or first.get("text")
            if isinstance(message, dict):
                return message.get("content", "") or ""
            if isinstance(message, str):
                return message
        if isinstance(payload.get("content"), str):
            return payload["content"]
        return json.dumps(payload)

    def _extract_embedding_vectors(self, payload: Dict[str, Any]) -> List[List[float]]:
        payload = self._normalize_payload(payload)
        if not payload:
            return []
        data = payload.get("data")
        if not isinstance(data, list):
            return []
        vectors = []
        for item in data:
            if isinstance(item, dict) and item.get("embedding"):
                vectors.append(item["embedding"])
        return vectors

    def can_chat(self) -> bool:
        return bool(
            (self.provider in {"openai", "azure"} and self._openai_client and self.api_key)
            or self.provider == "qwen"
            or self.api_url
        )

    def can_embed(self) -> bool:
        return bool(
            (self.provider in {"openai", "azure"} and self._openai_client and self.api_key)
            or self.provider == "qwen"
            or self.api_url
        )
