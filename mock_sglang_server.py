"""sglang API サーバー風のモックサーバー (OpenAI 互換)

エンドポイント:
  GET  /v1/models                 - モデル一覧
  POST /v1/chat/completions       - チャット補完 (ストリーミング対応)
  POST /v1/completions            - テキスト補完 (簡易版)

使い方:
    pip install -r requirements.txt
    python mock_sglang_server.py --host 0.0.0.0 --port 8000
"""

import argparse
import asyncio
import json
import time
import uuid
from collections import defaultdict, deque
from typing import AsyncGenerator, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

# ---------------------------------------------------------------------------
# アプリ & モック設定
# ---------------------------------------------------------------------------
app = FastAPI(title="Mock SGLang API Server", version="0.1.0")

MOCK_MODELS = [
    {"id": "mock-model-7b", "object": "model", "owned_by": "mock"},
    {"id": "mock-model-72b", "object": "model", "owned_by": "mock"},
]
MOCK_MODEL_IDS = {model["id"] for model in MOCK_MODELS}

DEFAULT_MODEL = "mock-model-7b"

# ストリーミング送信の間隔（秒）。コマンドライン引数 --stream-delay で上書き可能。
STREAM_DELAY = 0.02

# 並行リクエストあたりの遅延倍率。
# 例: 0.5 のとき、並行リクエストが 1 件で 1.5 倍、2 件で 2.0 倍……と遅延が大きくなる。
CONCURRENT_DELAY_FACTOR = 0.5

# 現在ストリーミング中のリクエスト数（並行数のカウンタ）。
ACTIVE_REQUESTS = 0
ACTIVE_REQUESTS_LOCK = asyncio.Lock()


def _effective_stream_delay() -> float:
    """現在の並行リクエスト数に応じた実効遅延を返す"""
    return STREAM_DELAY * (1.0 + ACTIVE_REQUESTS * CONCURRENT_DELAY_FACTOR)


async def _enter_request() -> None:
    global ACTIVE_REQUESTS
    async with ACTIVE_REQUESTS_LOCK:
        ACTIVE_REQUESTS += 1


async def _leave_request() -> None:
    global ACTIVE_REQUESTS
    async with ACTIVE_REQUESTS_LOCK:
        ACTIVE_REQUESTS = max(0, ACTIVE_REQUESTS - 1)


# モック内の簡易キャッシュ設定
# 過去 CACHE_HISTORY_SIZE 件のリクエストを保持し、先頭 CACHE_HIT_PREFIX_CHARS 文字が
# 一致すればキャッシュヒットとみなす。
CACHE_HISTORY_SIZE = 100
CACHE_HIT_PREFIX_CHARS = 16

# model -> 過去プロンプトの履歴（最大 CACHE_HISTORY_SIZE 件）
_cache_history: Dict[str, deque] = defaultdict(
    lambda: deque(maxlen=CACHE_HISTORY_SIZE)
)
# model -> カウンタ
_cache_metrics: Dict[str, Dict[str, int]] = defaultdict(
    lambda: {"requests": 0, "hits": 0}
)


# ---------------------------------------------------------------------------
# リクエスト/レスポンスモデル
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: str
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = DEFAULT_MODEL
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False
    stop: Optional[List[str]] = None


class CompletionRequest(BaseModel):
    model: str = DEFAULT_MODEL
    prompt: str
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False


# ---------------------------------------------------------------------------
# ユーティリティ
# ---------------------------------------------------------------------------
def _now() -> int:
    return int(time.time())


def _make_chat_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def _make_completion_id() -> str:
    return f"cmpl-{uuid.uuid4().hex[:24]}"


def _build_fake_reply(user_text: str, model: str) -> str:
    """ユーザー入力に基づいたダミー応答を生成"""
    if not user_text.strip():
        return "（空の入力が送信されました。何かお尋ねください。）"
    return (
        f"[モック応答] モデル {model} より:\n"
        f"あなたのメッセージ「{user_text}」を受け取りました。\n"
        f"これは sglang 風モックサーバーからのダミー応答です。"
    )


def _record_cache_request(model: str, prompt: str) -> bool:
    """過去リクエストとの先頭部分一致でヒットを判定し、履歴とカウンタを更新する"""
    history = _cache_history[model]
    prefix = prompt[:CACHE_HIT_PREFIX_CHARS]
    hit = bool(prefix) and any(
        past[:CACHE_HIT_PREFIX_CHARS] == prefix for past in history
    )

    metrics = _cache_metrics[model]
    metrics["requests"] += 1
    if hit:
        metrics["hits"] += 1
    history.append(prompt)
    return hit


# ---------------------------------------------------------------------------
# エンドポイント
# ---------------------------------------------------------------------------
@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": MOCK_MODELS,
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if req.model not in MOCK_MODEL_IDS:
        raise HTTPException(status_code=404, detail=f"Model {req.model} not found")

    last_user_msg = next(
        (msg.content for msg in reversed(req.messages) if msg.role == "user"), ""
    )
    reply_text = _build_fake_reply(last_user_msg, req.model)
    _record_cache_request(req.model, last_user_msg)

    # 並行リクエスト数をインクリメント。ストリーミング終了時にジェネレータ側でデクリメントする。
    await _enter_request()
    if req.stream:
        return EventSourceResponse(_stream_chat_chunks(reply_text, req.model))

    await _leave_request()
    return _build_chat_completion_response(reply_text, req.model)


@app.post("/v1/completions")
async def completions(req: CompletionRequest):
    if req.model not in MOCK_MODEL_IDS:
        raise HTTPException(status_code=404, detail=f"Model {req.model} not found")

    reply_text = _build_fake_reply(req.prompt, req.model)
    _record_cache_request(req.model, req.prompt)

    await _enter_request()
    if req.stream:
        return EventSourceResponse(_stream_completion_chunks(reply_text, req.model))

    await _leave_request()
    prompt_tokens = len(req.prompt.split())
    completion_tokens = len(reply_text.split())
    return {
        "id": _make_completion_id(),
        "object": "text_completion",
        "created": _now(),
        "model": req.model,
        "choices": [
            {"index": 0, "text": reply_text, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _add_metric(lines, name, help_text, metric_type, samples):
    lines.extend((f"# HELP {name} {help_text}", f"# TYPE {name} {metric_type}"))
    lines.extend(f'{name}{{model="{model}"}} {value}' for model, value in samples)


@app.get("/metrics")
async def metrics():
    """モック内の簡易キャッシュ統計を Prometheus 形式で返す"""
    lines = []
    models = sorted(_cache_metrics)
    _add_metric(
        lines,
        "mock_requests_total",
        "Total requests received per model.",
        "counter",
        [(model, _cache_metrics[model]["requests"]) for model in models],
    )
    _add_metric(
        lines,
        "mock_cache_hits_total",
        "Requests that partially matched a past request.",
        "counter",
        [(model, _cache_metrics[model]["hits"]) for model in models],
    )
    _add_metric(
        lines,
        "mock_cache_hit_ratio",
        "Cache hit ratio (hits / requests).",
        "gauge",
        [
            (
                model,
                f"{_cache_metrics[model]['hits'] / _cache_metrics[model]['requests']:.6f}"
                if _cache_metrics[model]["requests"]
                else "0.000000",
            )
            for model in models
        ],
    )
    _add_metric(
        lines,
        "mock_cache_history_size",
        "Retained past requests per model.",
        "gauge",
        [(model, len(_cache_history[model])) for model in sorted(_cache_history)],
    )

    return Response(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4",
    )


# ---------------------------------------------------------------------------
# ストリーミングジェネレータ
# ---------------------------------------------------------------------------
async def _stream_chat_chunks(text: str, model: str) -> AsyncGenerator[str, None]:
    chat_id = _make_chat_id()
    created = _now()

    try:
        # 最初のチャンクで role を送出
        first_chunk = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
        yield json.dumps(first_chunk, ensure_ascii=False)

        # テキストを適当な塊（ここでは 1 文字ずつ）で分割して送出
        for ch in text:
            chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": ch},
                        "finish_reason": None,
                    }
                ],
            }
            yield json.dumps(chunk, ensure_ascii=False)
            await asyncio.sleep(_effective_stream_delay())  # 並行数に応じた遅延

        # 終了チャンク
        final_chunk = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        }
        yield json.dumps(final_chunk, ensure_ascii=False)
        yield "[DONE]"
    finally:
        await _leave_request()


async def _stream_completion_chunks(text: str, model: str) -> AsyncGenerator[str, None]:
    completion_id = _make_completion_id()
    created = _now()

    try:
        for ch in text:
            chunk = {
                "id": completion_id,
                "object": "text_completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "text": ch,
                        "finish_reason": None,
                    }
                ],
            }
            yield json.dumps(chunk, ensure_ascii=False)
            await asyncio.sleep(_effective_stream_delay())

        final_chunk = {
            "id": completion_id,
            "object": "text_completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "text": "",
                    "finish_reason": "stop",
                }
            ],
        }
        yield json.dumps(final_chunk, ensure_ascii=False)
        yield "[DONE]"
    finally:
        await _leave_request()


# ---------------------------------------------------------------------------
# レスポンスビルダ
# ---------------------------------------------------------------------------
def _build_chat_completion_response(text: str, model: str) -> dict:
    return {
        "id": _make_chat_id(),
        "object": "chat.completion",
        "created": _now(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(text.split()),
            "completion_tokens": len(text.split()),
            "total_tokens": len(text.split()) * 2,
        },
    }


# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------
def main():
    global STREAM_DELAY, CONCURRENT_DELAY_FACTOR, CACHE_HISTORY_SIZE, CACHE_HIT_PREFIX_CHARS
    parser = argparse.ArgumentParser(description="Mock SGLang API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument("--reload", action="store_true", help="Enable auto reload")
    parser.add_argument(
        "--stream-delay",
        type=float,
        default=0.02,
        help="ストリーミング送信の1文字あたりの遅延秒数（デフォルト: 0.02）",
    )
    parser.add_argument(
        "--concurrent-delay-factor",
        type=float,
        default=0.5,
        help="並行リクエストあたりの遅延倍率（デフォルト: 0.5。0 で無効化）",
    )
    parser.add_argument(
        "--cache-history-size",
        type=int,
        default=CACHE_HISTORY_SIZE,
        help=f"保持する過去リクエスト数（デフォルト: {CACHE_HISTORY_SIZE}）",
    )
    parser.add_argument(
        "--cache-hit-prefix-chars",
        type=int,
        default=CACHE_HIT_PREFIX_CHARS,
        help=f"ヒット判定に使う先頭文字数（デフォルト: {CACHE_HIT_PREFIX_CHARS}）",
    )
    args = parser.parse_args()

    if args.cache_history_size < 1:
        parser.error("--cache-history-size は 1 以上を指定してください")
    if args.cache_hit_prefix_chars < 1:
        parser.error("--cache-hit-prefix-chars は 1 以上を指定してください")

    STREAM_DELAY = args.stream_delay
    CONCURRENT_DELAY_FACTOR = args.concurrent_delay_factor
    CACHE_HISTORY_SIZE = args.cache_history_size
    CACHE_HIT_PREFIX_CHARS = args.cache_hit_prefix_chars

    import uvicorn

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
