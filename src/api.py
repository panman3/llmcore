import asyncio
import json
import logging
import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Dict, List, Optional, Union

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# App definition
app = FastAPI(
    title="llmcore",
    description="Minimal LLM proxy with small-model prefix and large-model completion",
)


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 0.7
    stream: bool = True  # Always streaming for voice assistant
    stop: Optional[Union[str, List[str]]] = None
    # Custom parameter to disable quick response for comparison
    disable_quick_response: Optional[bool] = False


class Choice(BaseModel):
    index: int
    message: Message
    finish_reason: Optional[str] = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage


@dataclass
class LatencyStats:
    first_response_times: List[float] = field(default_factory=list)
    total_response_times: List[float] = field(default_factory=list)
    quick_response_times: List[float] = field(default_factory=list)
    large_model_times: List[float] = field(default_factory=list)
    request_count: int = 0

    def add_request(
        self,
        first_response_time: float,
        total_time: float,
        quick_time: float = None,
        large_time: float = None,
    ):
        self.first_response_times.append(first_response_time)
        self.total_response_times.append(total_time)
        if quick_time is not None:
            self.quick_response_times.append(quick_time)
        if large_time is not None:
            self.large_model_times.append(large_time)
        self.request_count += 1

    def get_stats(self):
        def safe_stats(data):
            if not data:
                return {"avg": 0, "min": 0, "max": 0, "p50": 0, "p95": 0}
            return {
                "avg": statistics.mean(data),
                "min": min(data),
                "max": max(data),
                "p50": statistics.median(data),
                "p95": sorted(data)[int(len(data) * 0.95)] if len(data) > 1 else data[0],
            }

        return {
            "total_requests": self.request_count,
            "first_response_latency": safe_stats(self.first_response_times),
            "total_response_latency": safe_stats(self.total_response_times),
            "quick_response_latency": safe_stats(self.quick_response_times),
            "large_model_latency": safe_stats(self.large_model_times),
        }


class LLMCore:
    def __init__(self):
        # Statistics tracking
        self.stats = LatencyStats()
        # For comparison without quick response
        self.direct_mode_stats = LatencyStats()
        # Configuration for different model types
        self.small_model_config = {
            "api_key": os.getenv("SMALL_MODEL_API_KEY", "your-small-model-api-key"),
            "base_url": os.getenv("SMALL_MODEL_BASE_URL", "https://api.siliconflow.cn/v1"),
            "model": os.getenv("SMALL_MODEL_NAME", "Qwen/Qwen2-1.5B-Instruct"),
        }

        self.large_model_config = {
            "api_key": os.getenv("LARGE_MODEL_API_KEY", "your-large-model-api-key"),
            "base_url": os.getenv("LARGE_MODEL_BASE_URL", "https://api.siliconflow.cn/v1"),
            "model": os.getenv("LARGE_MODEL_NAME", "deepseek-ai/DeepSeek-V2.5"),
        }

        # Initialize clients
        self.small_client = AsyncOpenAI(
            api_key=self.small_model_config["api_key"],
            base_url=self.small_model_config["base_url"],
        )

        self.large_client = AsyncOpenAI(
            api_key=self.large_model_config["api_key"],
            base_url=self.large_model_config["base_url"],
        )

        # Predefined quick responses for AI voice assistant scenarios
        self.quick_responses = {
            "greeting": ["Hi!", "Hello!", "Hey there!", "Hi, I'm here."],
            "question": ["Let me check.", "I'll look it up.", "One moment.", "Good question."],
            "request": ["Sure.", "On it.", "Got it.", "Absolutely."],
            "thinking": ["Thinking...", "One sec.", "Give me a moment.", "Let me see."],
        }

    def _categorize_request(self, messages: List[Message]) -> str:
        """Categorize the request for AI voice assistant context"""
        last_message = messages[-1].content.lower()

        # Greeting patterns
        if any(word in last_message for word in ["hello", "hi", "hey"]):
            return "greeting"
        # Question patterns
        elif any(word in last_message for word in ["why", "how", "what", "?", "when", "where"]):
            return "question"
        # Request patterns
        elif any(word in last_message for word in ["help", "please", "can you", "could you"]):
            return "request"
        else:
            return "thinking"

    async def _get_quick_response(self, messages: List[Message]) -> tuple[str, float]:
        """Generate quick response using small model or predefined responses"""
        start_time = time.time()
        try:
            # Try to get a contextual quick response from small model for voice assistant
            quick_prompt = [
                {
                    "role": "system",
                    "content": (
                        "You are a voice assistant. Reply with a short acknowledgment "
                        "in 1-3 words. Keep it natural and friendly."
                    ),
                },
                {"role": "user", "content": messages[-1].content},
            ]

            response = await self.small_client.chat.completions.create(
                model=self.small_model_config["model"],
                messages=quick_prompt,
                max_tokens=10,
                temperature=0.3,
                extra_body={"enable_thinking": False},
            )

            quick_text = response.choices[0].message.content.strip()

            # Fallback to predefined responses if small model response is too long or inappropriate
            if len(quick_text) > 6 or not self._is_appropriate_quick_response(quick_text):
                category = self._categorize_request(messages)
                import random

                quick_text = random.choice(self.quick_responses[category])

            elapsed_time = time.time() - start_time
            return quick_text, elapsed_time

        except Exception as e:
            logger.warning(f"Small model failed, using fallback: {e}")
            # Fallback to predefined quick responses
            category = self._categorize_request(messages)
            import random

            elapsed_time = time.time() - start_time
            return random.choice(self.quick_responses[category]), elapsed_time

    def _is_appropriate_quick_response(self, text: str) -> bool:
        """Check if the quick response is appropriate for voice assistant"""
        # Should be short and conversational
        if len(text) > 6:
            return False
        # Avoid multi-sentence or overly complex replies
        if any(char in text for char in [".", "!", "?"] if text.count(char) > 1):
            return False
        return True

    async def _get_full_response(self, messages: List[Message], prefix: str = None, **kwargs) -> tuple[str, float]:
        """Generate full response for AI voice assistant with optional prefix"""
        start_time = time.time()
        try:
            # Enhance messages with voice assistant context
            enhanced_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a concise voice assistant. Respond clearly and "
                        "keep responses brief and conversational."
                    ),
                }
            ] + [msg.dict() for msg in messages]

            extra_body = {"enable_thinking": False}
            if prefix:
                extra_body["prefix"] = prefix

            response = await self.large_client.chat.completions.create(
                model=self.large_model_config["model"],
                messages=enhanced_messages,
                extra_body=extra_body if extra_body else None,
                max_tokens=kwargs.get("max_tokens", 150),  # Shorter for voice
                temperature=kwargs.get("temperature", 0.7),
                stop=kwargs.get("stop"),
            )

            elapsed_time = time.time() - start_time
            return response.choices[0].message.content, elapsed_time

        except Exception as e:
            logger.error(f"Large model failed: {e}")
            raise HTTPException(status_code=500, detail="Large model unavailable")

    async def _stream_response(
        self,
        messages: List[Message],
        disable_quick: bool = False,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Stream response for AI voice assistant with optional quick prefix"""
        request_start_time = time.time()
        first_chunk_sent = False
        quick_response = ""
        quick_time = 0

        if not disable_quick:
            # Step 1: Get quick voice assistant response
            quick_response, quick_time = await self._get_quick_response(messages)

            # Stream the quick response first
            chunk_data = {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": kwargs.get("model", "voice-assistant"),
                "choices": [{"index": 0, "delta": {"content": quick_response}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk_data)}\n\n"
            first_chunk_sent = True

        # Step 2: Get full response with voice assistant context
        large_model_start = time.time()
        try:
            # Enhance messages for voice assistant context
            enhanced_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a concise voice assistant. Respond clearly and "
                        "keep responses brief and conversational."
                    ),
                }
            ] + [msg.dict() for msg in messages]

            extra_body = {}
            if quick_response and not disable_quick:
                extra_body["prefix"] = quick_response

            response = await self.large_client.chat.completions.create(
                model=self.large_model_config["model"],
                messages=enhanced_messages,
                extra_body=extra_body if extra_body else None,
                max_tokens=kwargs.get("max_tokens", 150),  # Shorter for voice
                temperature=kwargs.get("temperature", 0.7),
                stop=kwargs.get("stop"),
                stream=True,
            )

            async for chunk in response:
                if chunk.choices[0].delta.content:
                    if not first_chunk_sent:
                        # Record first response time for direct mode
                        first_response_time = time.time() - request_start_time

                    chunk_data = {
                        "id": f"chatcmpl-{int(time.time())}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": kwargs.get("model", "voice-assistant"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": chunk.choices[0].delta.content},
                                "finish_reason": chunk.choices[0].finish_reason,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk_data)}\n\n"
                    first_chunk_sent = True

                if chunk.choices[0].finish_reason:
                    # Record statistics
                    total_time = time.time() - request_start_time
                    large_model_time = time.time() - large_model_start

                    if disable_quick:
                        first_response_time = time.time() - request_start_time
                        self.direct_mode_stats.add_request(
                            first_response_time,
                            total_time,
                            large_time=large_model_time,
                        )
                    else:
                        first_response_time = quick_time
                        self.stats.add_request(
                            first_response_time,
                            total_time,
                            quick_time,
                            large_model_time,
                        )
                    break

        except Exception as e:
            logger.error(f"Streaming failed: {e}")
            # Send error chunk
            error_chunk = {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": kwargs.get("model", "voice-assistant"),
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": " [error: streaming failed]"},
                        "finish_reason": "stop",
                    }
                ],
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"

        # End of stream
        yield "data: [DONE]\n\n"

    async def chat_completion(self, request: ChatCompletionRequest) -> StreamingResponse:
        """Voice assistant chat completion endpoint (streaming only)"""
        disable_quick = getattr(request, "disable_quick_response", False)

        return StreamingResponse(
            self._stream_response(
                request.messages,
                disable_quick=disable_quick,
                model=request.model,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                stop=request.stop,
            ),
            media_type="text/plain",
        )


# Initialize the LLMCore instance
llmcore = LLMCore()


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint"""
    try:
        return await llmcore.chat_completion(request)
    except Exception as e:
        logger.error(f"Chat completion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    return {"message": "llmcore API", "mode": "streaming_only"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/metrics")
async def get_metrics():
    """Get latency statistics and performance metrics"""
    return {
        "quick_response_mode": llmcore.stats.get_stats(),
        "direct_mode": llmcore.direct_mode_stats.get_stats(),
        "comparison": {
            "quick_mode_requests": llmcore.stats.request_count,
            "direct_mode_requests": llmcore.direct_mode_stats.request_count,
            "avg_first_response_improvement": (
                llmcore.direct_mode_stats.get_stats()["first_response_latency"]["avg"]
                - llmcore.stats.get_stats()["first_response_latency"]["avg"]
                if llmcore.stats.request_count > 0 and llmcore.direct_mode_stats.request_count > 0
                else 0
            ),
        },
    }


@app.post("/metrics/reset")
async def reset_metrics():
    """Reset all statistics"""
    llmcore.stats = LatencyStats()
    llmcore.direct_mode_stats = LatencyStats()
    return {"message": "Metrics reset successfully"}


if __name__ == "__main__":
    # Get server configuration from environment
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    log_level = os.getenv("LOG_LEVEL", "info").lower()

    uvicorn.run(app, host=host, port=port, log_level=log_level)
