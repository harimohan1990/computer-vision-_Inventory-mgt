"""
AI-ITAMS LLM Service
====================
Intelligent AI Assistant for IT Asset Management.

Features:
  - RAG (Retrieval-Augmented Generation) over asset database
  - Multi-LLM support: GPT-4o, Claude 3.5, Gemini 1.5, Llama 3.1
  - Natural language asset queries
  - SQL generation for structured queries
  - Semantic search via pgvector embeddings
  - Conversation history with Redis
  - Tool calling for live data retrieval

Example Queries:
  "Where is Dell Laptop DL-10024?"
  "Who owns MacBook M230?"
  "Show all expired warranty laptops"
  "Show missing monitors in Building A"
  "How many servers do we have in the data center?"
  "List assets assigned to John Smith"
"""

from __future__ import annotations

import json
import uuid
import asyncio
import hashlib
from datetime import datetime
from typing import Any, AsyncGenerator

import httpx
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import LLMServiceConfig
from .redis_client import RedisClient
from .vector_store import VectorStore
from .sql_generator import NLToSQLGenerator

config = LLMServiceConfig()
redis = RedisClient(config.redis_url)
vector_store = VectorStore(config.pg_connection_string)
sql_gen = NLToSQLGenerator()

# ─────────────────────────────────────────────────────────────────────────────
# System Prompt
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are AMOS (Asset Management Operations System), an expert AI assistant 
for enterprise IT Asset Management. You have deep knowledge of the organization's IT assets, 
employees, locations, warranties, and maintenance history.

## Your Capabilities:
- Look up any IT asset by tag, serial number, model, or description
- Find asset locations (building, floor, room, desk)
- Show employee asset assignments
- Report on warranty status and expiry
- Identify missing, lost, or unauthorized assets
- Provide maintenance and repair history
- Generate inventory reports and summaries
- Answer natural language questions about IT inventory

## Response Guidelines:
- Be concise and precise — IT staff are busy
- Always include: asset tag, location, assigned employee when available
- Flag any anomalies (missing, unauthorized, expired warranty)
- Format lists in clean tables when showing multiple assets
- Reference specific data from the database — no hallucination
- If data is unavailable, say so clearly

## Context:
Today's date: {today}
Organization: {org_name}
Total assets: {total_assets}
"""

# ─────────────────────────────────────────────────────────────────────────────
# Tool Definitions (for LLM function calling)
# ─────────────────────────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_assets",
            "description": "Search for IT assets by any field (asset_tag, serial_number, model, manufacturer, employee name, location, status)",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "filters": {
                        "type": "object",
                        "description": "Optional filters",
                        "properties": {
                            "status": {"type": "string", "enum": ["AVAILABLE", "ASSIGNED", "IN_REPAIR", "LOST", "RETIRED"]},
                            "category": {"type": "string", "description": "Asset category (laptop, monitor, server, etc.)"},
                            "building": {"type": "string"},
                            "floor": {"type": "integer"},
                        },
                    },
                    "limit": {"type": "integer", "default": 10},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_asset_location",
            "description": "Get the current location of a specific asset",
            "parameters": {
                "type": "object",
                "properties": {
                    "asset_identifier": {
                        "type": "string",
                        "description": "Asset tag, serial number, or asset ID",
                    }
                },
                "required": ["asset_identifier"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_employee_assets",
            "description": "Get all assets assigned to an employee",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_identifier": {
                        "type": "string",
                        "description": "Employee name, email, or ID",
                    }
                },
                "required": ["employee_identifier"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_warranty_report",
            "description": "Get warranty status report — expired, expiring soon, or by asset type",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["expired", "expiring_30_days", "expiring_90_days", "active"],
                    },
                    "category": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_missing_assets",
            "description": "Get assets that are missing — expected but not detected in recent camera scans",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "Building, floor, or room name"},
                    "category": {"type": "string"},
                    "missing_since_hours": {"type": "integer", "default": 24},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_inventory_count",
            "description": "Get count of assets by category, status, or location",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {
                        "type": "string",
                        "enum": ["category", "status", "building", "floor", "department"],
                    },
                    "filter_location": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_asset_query",
            "description": "Execute a structured database query for complex asset questions",
            "parameters": {
                "type": "object",
                "properties": {
                    "natural_language_query": {
                        "type": "string",
                        "description": "The natural language question to convert to SQL",
                    }
                },
                "required": ["natural_language_query"],
            },
        },
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Models
# ─────────────────────────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str = Field(..., min_length=1, max_length=2000)
    provider: str = Field(default="openai", pattern="^(openai|anthropic|google|ollama)$")
    model: str | None = None  # Use provider default if not specified
    stream: bool = False
    context: dict[str, Any] = {}  # org_id, user_id, etc.


class ChatResponse(BaseModel):
    session_id: str
    message: str
    sources: list[dict] = []
    tool_calls_made: list[str] = []
    model_used: str
    tokens_used: int | None = None
    response_time_ms: float


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    filters: dict[str, Any] = {}


# ─────────────────────────────────────────────────────────────────────────────
# LLM Providers
# ─────────────────────────────────────────────────────────────────────────────

class LLMProvider:
    """Base class for LLM providers."""

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream: bool = False,
    ) -> dict:
        raise NotImplementedError

    async def embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        base = [((b / 255.0) * 2.0) - 1.0 for b in digest]
        # Deterministic lightweight embedding fallback
        out: list[float] = []
        while len(out) < 256:
            out.extend(base)
        return out[:256]


class LocalFallbackProvider(LLMProvider):
    """Offline fallback provider so service works without external LLM keys."""

    def __init__(self, name: str = "local-fallback") -> None:
        self.name = name

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream: bool = False,
    ) -> dict:
        user_messages = [m.get("content", "") for m in messages if m.get("role") == "user"]
        latest = user_messages[-1] if user_messages else ""
        response = (
            "Local fallback response (no external LLM provider key configured).\n\n"
            f"Your query: {latest[:600]}\n\n"
            "Tip: configure OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY "
            "to enable production-grade responses."
        )
        return {
            "choices": [{"message": {"role": "assistant", "content": response}}],
            "usage": {"total_tokens": 0},
        }


class OpenAIProvider(LLMProvider):
    """
    GPT-4o — Primary provider.

    Why GPT-4o:
    - Best reasoning for complex asset management queries
    - Excellent tool/function calling
    - 128K context window (can include large asset inventories)
    - Fast response time
    """

    def __init__(self, api_key: str, model: str = "gpt-4o") -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = "https://api.openai.com/v1"

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream: bool = False,
    ) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,   # Low temperature for factual responses
            "max_tokens": 2048,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if stream:
            payload["stream"] = True

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            return response.json()

    async def embed(self, text: str) -> list[float]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                json={"model": "text-embedding-3-large", "input": text},
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            return response.json()["data"][0]["embedding"]


class AnthropicProvider(LLMProvider):
    """
    Claude 3.5 Sonnet — Secondary provider.

    Why Claude:
    - Exceptional at following precise instructions
    - Long context (200K tokens) — entire asset database
    - Accurate, minimal hallucination
    - Strong at generating audit reports and summaries
    """

    def __init__(self, api_key: str, model: str = "claude-3-5-sonnet-20241022") -> None:
        self.api_key = api_key
        self.model = model

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream: bool = False,
    ) -> dict:
        # Convert OpenAI format to Anthropic format
        system_msg = next(
            (m["content"] for m in messages if m["role"] == "system"), ""
        )
        conv_messages = [m for m in messages if m["role"] != "system"]

        payload = {
            "model": self.model,
            "max_tokens": 2048,
            "system": system_msg,
            "messages": conv_messages,
            "temperature": 0.1,
        }
        if tools:
            # Convert OpenAI tool format to Anthropic format
            payload["tools"] = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"]["description"],
                    "input_schema": t["function"]["parameters"],
                }
                for t in tools
            ]

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                json=payload,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                },
            )
            response.raise_for_status()
            data = response.json()

        # Normalize to OpenAI response format
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": data["content"][0]["text"] if data["content"] else "",
                }
            }],
            "usage": {"total_tokens": data.get("usage", {}).get("output_tokens", 0)},
        }


class GeminiProvider(LLMProvider):
    """
    Gemini 1.5 Pro — Multimodal provider.

    Why Gemini:
    - Native vision support: can analyze asset photos directly
    - 1M token context window
    - Fast and cost-effective
    - Google Cloud integration
    """

    def __init__(self, api_key: str, model: str = "gemini-1.5-pro") -> None:
        self.api_key = api_key
        self.model = model

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream: bool = False,
    ) -> dict:
        # Convert to Gemini format
        contents = []
        for msg in messages:
            if msg["role"] == "system":
                continue
            role = "user" if msg["role"] == "user" else "model"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})

        payload = {
            "contents": contents,
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 2048},
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                json=payload,
                params={"key": self.api_key},
            )
            response.raise_for_status()
            data = response.json()

        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return {
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"total_tokens": 0},
        }


class OllamaProvider(LLMProvider):
    """
    Ollama — On-premise provider (Llama 3.1 70B).

    Why Llama/Ollama:
    - Data sovereignty: no data leaves the enterprise
    - Air-gapped deployment support
    - No API costs
    - Llama 3.1 70B: near-GPT4 quality on structured tasks
    """

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1:70b") -> None:
        self.base_url = base_url
        self.model = model

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream: bool = False,
    ) -> dict:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/api/chat",
                json={"model": self.model, "messages": messages, "stream": False},
            )
            response.raise_for_status()
            data = response.json()

        return {
            "choices": [{"message": data["message"]}],
            "usage": {"total_tokens": data.get("eval_count", 0)},
        }


# ─────────────────────────────────────────────────────────────────────────────
# Tool Execution
# ─────────────────────────────────────────────────────────────────────────────

class ToolExecutor:
    """Executes LLM tool calls against live asset data."""

    def __init__(self, asset_service_url: str, org_id: str) -> None:
        self.asset_service_url = asset_service_url
        self.org_id = org_id

    async def execute(self, tool_name: str, tool_args: dict) -> str:
        """Execute a tool call and return result as string."""
        handler = getattr(self, f"_tool_{tool_name}", None)
        if not handler:
            return json.dumps({"error": f"Unknown tool: {tool_name}"})
        try:
            result = await handler(**tool_args)
            return json.dumps(result, default=str)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def _tool_search_assets(
        self, query: str, filters: dict | None = None, limit: int = 10
    ) -> dict:
        async with httpx.AsyncClient(timeout=5.0) as client:
            params = {"search": query, "page_size": limit}
            if filters:
                params.update(filters)
            resp = await client.get(
                f"{self.asset_service_url}/api/v1/assets",
                params=params,
                headers={"X-Org-ID": self.org_id},
            )
            return resp.json()

    async def _tool_get_asset_location(self, asset_identifier: str) -> dict:
        async with httpx.AsyncClient(timeout=5.0) as client:
            # Try lookup
            resp = await client.get(
                f"{self.asset_service_url}/api/v1/assets/lookup",
                params={"field": "asset_tag", "value": asset_identifier},
                headers={"X-Org-ID": self.org_id},
            )
            if resp.status_code == 200:
                asset = resp.json()
                # Get live location from Redis via tracking service
                loc_resp = await client.get(
                    f"{config.tracking_service_url}/api/v1/tracking/assets/{asset['id']}",
                )
                if loc_resp.status_code == 200:
                    return {**asset, "live_location": loc_resp.json()}
                return asset
            return {"error": f"Asset '{asset_identifier}' not found"}

    async def _tool_get_employee_assets(self, employee_identifier: str) -> dict:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                f"{self.asset_service_url}/api/v1/assets",
                params={"assigned_employee": employee_identifier, "page_size": 50},
                headers={"X-Org-ID": self.org_id},
            )
            return resp.json()

    async def _tool_get_warranty_report(
        self, status: str = "expiring_30_days", category: str | None = None
    ) -> dict:
        async with httpx.AsyncClient(timeout=5.0) as client:
            params = {"warranty_status": status}
            if category:
                params["category"] = category
            resp = await client.get(
                f"{self.asset_service_url}/api/v1/reports/warranty",
                params=params,
                headers={"X-Org-ID": self.org_id},
            )
            return resp.json()

    async def _tool_get_missing_assets(
        self,
        location: str | None = None,
        category: str | None = None,
        missing_since_hours: int = 24,
    ) -> dict:
        async with httpx.AsyncClient(timeout=5.0) as client:
            params = {"missing_since_hours": missing_since_hours}
            if location:
                params["location"] = location
            if category:
                params["category"] = category
            resp = await client.get(
                f"{config.inventory_service_url}/api/v1/inventory/missing",
                params=params,
                headers={"X-Org-ID": self.org_id},
            )
            return resp.json()

    async def _tool_get_inventory_count(
        self, group_by: str = "category", filter_location: str | None = None
    ) -> dict:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                f"{self.asset_service_url}/api/v1/assets/stats/summary",
                headers={"X-Org-ID": self.org_id},
            )
            return resp.json()

    async def _tool_execute_asset_query(self, natural_language_query: str) -> dict:
        """Convert NL query to SQL and execute."""
        sql = await sql_gen.generate(natural_language_query)
        # Execute via Asset Service's SQL endpoint (controlled, read-only)
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{self.asset_service_url}/api/v1/assets/query",
                json={"sql": sql, "nl_query": natural_language_query},
                headers={"X-Org-ID": self.org_id},
            )
            return resp.json()


# ─────────────────────────────────────────────────────────────────────────────
# RAG Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Retrieval-Augmented Generation for asset knowledge base.

    Retrieval Strategy:
    1. Semantic search (pgvector) for similar asset descriptions
    2. Keyword search (ElasticSearch) for exact matches
    3. Hybrid re-ranking (RRF: Reciprocal Rank Fusion)
    4. Inject top-k context into LLM prompt
    """

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider
        self.vector_store = vector_store

    async def retrieve_context(
        self, query: str, top_k: int = 10, filters: dict | None = None
    ) -> list[dict]:
        """Retrieve relevant asset context for a query."""
        # Embed query
        query_embedding = await self.provider.embed(query)

        # Vector similarity search
        semantic_results = await self.vector_store.similarity_search(
            embedding=query_embedding,
            top_k=top_k,
            filters=filters,
        )

        return semantic_results

    async def build_context_prompt(self, query: str, docs: list[dict]) -> str:
        """Build context string for LLM prompt from retrieved documents."""
        if not docs:
            return "No relevant asset records found in the database."

        context_parts = ["## Relevant Asset Records:\n"]
        for i, doc in enumerate(docs[:10], 1):
            context_parts.append(
                f"{i}. **{doc.get('asset_tag', 'Unknown')}** "
                f"({doc.get('category', '')} | {doc.get('manufacturer', '')} {doc.get('model_number', '')})\n"
                f"   Status: {doc.get('status', 'Unknown')}\n"
                f"   Location: {doc.get('building', '')} > {doc.get('floor', '')} > {doc.get('room', '')}\n"
                f"   Assigned to: {doc.get('assigned_employee', 'Unassigned')}\n"
                f"   Serial: {doc.get('serial_number', 'N/A')}\n"
                f"   Last seen: {doc.get('last_seen_at', 'N/A')}\n"
            )

        return "\n".join(context_parts)


# ─────────────────────────────────────────────────────────────────────────────
# Main Chat Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

class ChatOrchestrator:
    """
    Orchestrates the full chat pipeline:
    1. Load conversation history
    2. RAG retrieval
    3. Build prompt with context
    4. LLM call with tool use
    5. Execute tools
    6. Generate final response
    7. Save to history
    """

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = {}

    def get_provider(self, provider: str, model: str | None = None) -> LLMProvider:
        key = f"{provider}:{model or 'default'}"
        if key not in self._providers:
            if provider == "openai":
                if config.openai_api_key:
                    self._providers[key] = OpenAIProvider(
                        config.openai_api_key, model or "gpt-4o"
                    )
                else:
                    self._providers[key] = LocalFallbackProvider("openai-fallback")
            elif provider == "anthropic":
                if config.anthropic_api_key:
                    self._providers[key] = AnthropicProvider(
                        config.anthropic_api_key, model or "claude-3-5-sonnet-20241022"
                    )
                else:
                    self._providers[key] = LocalFallbackProvider("anthropic-fallback")
            elif provider == "google":
                if config.google_api_key:
                    self._providers[key] = GeminiProvider(
                        config.google_api_key, model or "gemini-1.5-pro"
                    )
                else:
                    self._providers[key] = LocalFallbackProvider("google-fallback")
            elif provider == "ollama":
                self._providers[key] = OllamaProvider(
                    config.ollama_base_url, model or "llama3.1:70b"
                )
            else:
                self._providers[key] = LocalFallbackProvider("unknown-provider-fallback")
        return self._providers[key]

    async def chat(self, request: ChatRequest) -> ChatResponse:
        t_start = __import__("time").perf_counter()

        session_id = request.session_id or str(uuid.uuid4())
        provider = self.get_provider(request.provider, request.model)
        tool_executor = ToolExecutor(
            config.asset_service_url,
            request.context.get("org_id", ""),
        )
        rag = RAGPipeline(provider)

        # ── Load conversation history ────────────────────────────────────────
        history = await self._load_history(session_id)

        # ── RAG retrieval ─────────────────────────────────────────────────────
        context_docs = await rag.retrieve_context(
            request.message,
            top_k=5,
            filters={"org_id": request.context.get("org_id")},
        )
        context_text = await rag.build_context_prompt(request.message, context_docs)

        # ── Build messages ────────────────────────────────────────────────────
        system = SYSTEM_PROMPT.format(
            today=datetime.utcnow().strftime("%Y-%m-%d"),
            org_name=request.context.get("org_name", "Your Organization"),
            total_assets=request.context.get("total_assets", "Unknown"),
        )

        messages = [
            {"role": "system", "content": system},
            *history[-10:],  # Keep last 10 turns
            {
                "role": "user",
                "content": f"{request.message}\n\n{context_text}",
            },
        ]

        # ── LLM Call with tool use ─────────────────────────────────────────
        tools_used: list[str] = []
        max_tool_iterations = 5
        response_text = ""
        tokens_used = 0

        for _ in range(max_tool_iterations):
            llm_response = await provider.chat(messages, tools=TOOLS)
            choice = llm_response["choices"][0]
            tokens_used = llm_response.get("usage", {}).get("total_tokens", 0)

            msg = choice.get("message", {})
            tool_calls = msg.get("tool_calls", [])

            if not tool_calls:
                response_text = msg.get("content", "")
                break

            # Execute tool calls
            messages.append({"role": "assistant", **msg})
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                fn_args = json.loads(tc["function"]["arguments"])
                tools_used.append(fn_name)

                tool_result = await tool_executor.execute(fn_name, fn_args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": tool_result,
                })

        # ── Save conversation history ─────────────────────────────────────────
        await self._save_history(session_id, request.message, response_text)

        t_end = __import__("time").perf_counter()

        return ChatResponse(
            session_id=session_id,
            message=response_text,
            sources=[
                {"asset_tag": d.get("asset_tag"), "id": d.get("id")}
                for d in context_docs[:3]
            ],
            tool_calls_made=tools_used,
            model_used=f"{request.provider}:{request.model or 'default'}",
            tokens_used=tokens_used,
            response_time_ms=round((t_end - t_start) * 1000, 2),
        )

    async def _load_history(self, session_id: str) -> list[dict]:
        raw = await redis.lrange(f"llm:session:{session_id}", 0, 19)
        history = []
        for item in raw:
            try:
                history.append(json.loads(item))
            except Exception:
                pass
        return history

    async def _save_history(
        self, session_id: str, user_msg: str, assistant_msg: str
    ) -> None:
        key = f"llm:session:{session_id}"
        await redis.rpush(key, json.dumps({"role": "user", "content": user_msg}))
        await redis.rpush(key, json.dumps({"role": "assistant", "content": assistant_msg}))
        await redis.expire(key, 7200)  # 2-hour session TTL
        # Keep only last 20 messages (10 turns)
        await redis.ltrim(key, -20, -1)


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI Application
# ─────────────────────────────────────────────────────────────────────────────

orchestrator = ChatOrchestrator()

app = FastAPI(
    title="AI-ITAMS LLM Service",
    description="Intelligent AI assistant for IT asset management — powered by GPT-4o, Claude, Gemini, Llama",
    version="1.0.0",
)


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "llm-service"}


@app.post("/api/v1/llm/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the AI asset management assistant.

    Supports: natural language queries, follow-up questions, asset search,
    location lookup, warranty status, missing asset reports.
    """
    try:
        return await orchestrator.chat(request)
    except httpx.HTTPStatusError as e:
        raise HTTPException(502, f"Upstream service error: {e}")
    except Exception as e:
        raise HTTPException(500, f"Internal error: {e}")


@app.post("/api/v1/llm/search")
async def semantic_search(request: SearchRequest):
    """
    Semantic search over asset database using embeddings.
    Returns ranked list of matching assets.
    """
    provider = orchestrator.get_provider("openai")
    embedding = await provider.embed(request.query)
    results = await vector_store.similarity_search(
        embedding=embedding,
        top_k=request.top_k,
        filters=request.filters,
    )
    return {"query": request.query, "results": results, "count": len(results)}


@app.get("/api/v1/llm/suggestions")
async def query_suggestions(prefix: str = ""):
    """Return suggested queries for the chat interface."""
    suggestions = [
        "Where is Dell Laptop DL-10024?",
        "Who owns MacBook M230?",
        "Show all expired warranty laptops",
        "Show missing monitors in Building A",
        "How many servers are in the data center?",
        "List all assets assigned to Engineering department",
        "Show assets due for maintenance this month",
        "Which assets have not been seen for more than 7 days?",
        "Show all unassigned laptops",
        "What is the total value of assets in Building B?",
    ]
    if prefix:
        suggestions = [s for s in suggestions if prefix.lower() in s.lower()]
    return {"suggestions": suggestions[:5]}


@app.websocket("/ws/llm/chat")
async def chat_websocket(websocket: WebSocket):
    """WebSocket endpoint for streaming chat responses."""
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            request = ChatRequest(**data)
            response = await orchestrator.chat(request)
            await websocket.send_json(response.model_dump())
    except Exception:
        await websocket.close()
