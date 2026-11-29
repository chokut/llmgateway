"""sglang モックサーバー用 ゲートウェイ/リバースプロキシ

モデル名に応じてリクエストを対応するモックサーバーにリレーする。
モックサーバーは /v1/register で自身を動的登録し、ゲートウェイは
登録から TTL（既定 15 秒）以上経過したエントリを自動削除する。

キャッシュ考慮ルーティング:
  同じモデルで複数インスタンスが登録されている場合、プロンプトの
  プレフィックス（Radix Tree）を用いて KV キャッシュヒット率が高い
  インスタンスを優先的に選択し、負荷分散と組み合わせてルーティングする。

使い方:
    pip install -r requirements-gateway.txt
    python gateway_server.py --host 0.0.0.0 --port 8000
"""

import argparse
import asyncio
import ipaddress
import json
import logging
import os
import random
import secrets
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Dict, List, Optional
from urllib.parse import urlparse

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger("gateway_server")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


async def _cleanup_registry_loop():
    while True:
        await asyncio.sleep(5.0)
        now = time.monotonic()
        async with REGISTRY_LOCK:
            for model in list(REGISTRY):
                expired = [
                    url
                    for url, info in REGISTRY[model].items()
                    if not _is_fresh(info, now)
                ]
                for url in expired:
                    del REGISTRY[model][url]
                    logger.info(
                        "unregistered expired model=%s url=%s", model, url
                    )
                if not REGISTRY[model]:
                    del REGISTRY[model]


@asynccontextmanager
async def lifespan(_app):
    """起動時に HTTP クライアントとクリーンアップタスクを準備する"""
    global _client, _cleanup_task
    _client = httpx.AsyncClient(timeout=httpx.Timeout(60.0))
    _cleanup_task = asyncio.create_task(_cleanup_registry_loop())
    try:
        yield
    finally:
        if _cleanup_task is not None:
            _cleanup_task.cancel()
            try:
                await _cleanup_task
            except asyncio.CancelledError:
                pass
            _cleanup_task = None
        if _client is not None:
            await _client.aclose()
            _client = None


app = FastAPI(title="Mock SGLang Gateway", version="0.3.1", lifespan=lifespan)

# ---------------------------------------------------------------------------
# 動的登録レジストリ
#   model_id -> {
#       url: {"registered_at": float, "ttl": int, "active_requests": int}
#   }
# ---------------------------------------------------------------------------
REGISTRY: Dict[str, Dict[str, dict]] = {}
REGISTRY_LOCK = asyncio.Lock()


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return value if value >= minimum else default


def _env_bool(name: str, default: bool = True) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


REGISTRY_TTL_DEFAULT = _env_int("GATEWAY_REGISTRY_TTL", 15)  # 秒

# キャッシュ考慮ルーティングの重み
CACHE_WEIGHT = 0.7
LOAD_WEIGHT = 0.3
CACHE_TTL_SEC = 300.0
CACHE_MAX_ENTRIES = 10000
MAX_QUEUE_THRESHOLD = 16  # アクティブ要求がこの数以上のモックは候補から除外
CHUNK_SIZE = 16  # プロンプトをチャンク分割するサイズ（簡易トークナイザ代替）
CACHE_MAX_PROMPT_CHARS = 8192  # キャッシュ追跡するプロンプト長の上限

# フォールバック対象とする一時的なバックエンドエラーの HTTP ステータスコード
RETRYABLE_STATUS_CODES = {502, 503, 504}

# キャッシュ考慮ルーティングの有効/無効（コマンドライン引数 / 環境変数で切り替え可能）
ENABLE_CACHE_AWARE_ROUTING: bool = _env_bool(
    "GATEWAY_ENABLE_CACHE_AWARE_ROUTING", True
)

# 認証・登録 URL 制限（コマンドライン引数 / 環境変数で設定）
API_TOKEN: Optional[str] = os.environ.get("GATEWAY_API_TOKEN")
ALLOWED_REGISTER_HOSTS: set[str] = {
    host.strip().lower()
    for host in os.environ.get("GATEWAY_ALLOWED_REGISTER_HOSTS", "").split(",")
    if host.strip()
}
BLOCKED_HOSTNAMES = {"metadata.google.internal", "metadata.azure.com"}

# 入力・登録数の上限（メモリ枯渇とロック占有の防止）
MAX_REQUEST_BODY_BYTES = 1_000_000
MAX_MODEL_NAME_LEN = 128
MAX_URL_LEN = 2048
MAX_REGISTERED_MODELS = 100
MAX_URLS_PER_MODEL = 32

# 転送しないホップバイホップ / 不要ヘッダー
HOP_BY_HOP_HEADERS = {
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "accept-encoding",
}

_cleanup_task: Optional[asyncio.Task] = None
_client: Optional[httpx.AsyncClient] = None


def _is_fresh(info: dict, now: float) -> bool:
    """登録エントリが TTL 内で有効かどうか"""
    return now - info["registered_at"] <= info["ttl"]


def _active_urls(model: str, now: float) -> List[str]:
    """指定モデルの有効な URL 一覧（登録順）"""
    return [
        url
        for url, info in REGISTRY.get(model, {}).items()
        if _is_fresh(info, now)
    ]


def _all_active_urls(now: float) -> List[str]:
    """登録済みインスタンスの有効な URL 一覧（登録順）"""
    return [
        url
        for urls in REGISTRY.values()
        for url, info in urls.items()
        if _is_fresh(info, now)
    ]


def _is_active_url(target: str, now: float) -> bool:
    """target が現在有効な登録 URL と一致するか"""
    normalized = _normalize_url(target)
    return any(
        url == normalized
        for urls in REGISTRY.values()
        for url, info in urls.items()
        if _is_fresh(info, now)
    )


def _normalize_url(url: str) -> str:
    """登録・プロキシ用の URL を正規化する（末尾スラッシュを除去）"""
    return url.rstrip("/")


def _validate_registration_fields(model: str, url: str) -> None:
    """登録・解除リクエスト共通の基本フィールド長・空文字チェック"""
    if not isinstance(model, str) or not model.strip():
        raise HTTPException(
            status_code=400, detail="model must be a non-empty string"
        )
    if len(model) > MAX_MODEL_NAME_LEN:
        raise HTTPException(status_code=400, detail="model name is too long")
    if not isinstance(url, str) or not url.strip():
        raise HTTPException(
            status_code=400, detail="url must be a non-empty string"
        )
    if len(url) > MAX_URL_LEN:
        raise HTTPException(status_code=400, detail="url is too long")


def _validate_register_url(url: str) -> str:
    """登録 URL のスキーム・ホストを検証し、正規化して返す"""
    normalized = _normalize_url(url)
    try:
        parsed = urlparse(normalized)
    except ValueError:
        raise HTTPException(status_code=400, detail="url is invalid")
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(
            status_code=400, detail="url must start with http:// or https://"
        )
    if not parsed.hostname:
        raise HTTPException(status_code=400, detail="url must include a host")
    if parsed.username or parsed.password:
        raise HTTPException(
            status_code=400, detail="url must not include credentials"
        )

    host = parsed.hostname.lower()
    if host in BLOCKED_HOSTNAMES:
        raise HTTPException(status_code=400, detail="url host is not allowed")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and (
        address.is_link_local or address.is_multicast or address.is_unspecified
    ):
        raise HTTPException(
            status_code=400, detail="url host is not allowed"
        )
    if ALLOWED_REGISTER_HOSTS and host not in ALLOWED_REGISTER_HOSTS:
        raise HTTPException(
            status_code=400, detail="url host is not in the allowlist"
        )
    return normalized


async def _require_auth(authorization: Optional[str] = Header(None)) -> None:
    """API_TOKEN が設定されている場合のみ Bearer 認証を要求する"""
    if not API_TOKEN:
        return
    expected = f"Bearer {API_TOKEN}"
    if not authorization or not secrets.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


# ---------------------------------------------------------------------------
# キャッシュトラッカー（Radix Tree 風）
# ---------------------------------------------------------------------------
class _CacheNode:
    """キャッシュ木のノード（空ノードは prune される）"""

    __slots__ = ("children", "cached_urls", "parent", "chunk")

    def __init__(
        self, parent: Optional["_CacheNode"] = None, chunk: Optional[str] = None
    ):
        self.children: Dict[str, "_CacheNode"] = {}
        self.cached_urls: "OrderedDict[str, float]" = OrderedDict()
        self.parent = parent
        self.chunk = chunk


class PrefixCacheTracker:
    """プロンプトプレフィックスごとのキャッシュ保持サーバーを追跡

    実装は LRU 付きのプレフィックス木。新規エントリは O(1) で退避され、
    空になったノードは親から切り離されるため、木が無限に成長しない。
    """

    def __init__(
        self,
        cache_ttl_sec: float = CACHE_TTL_SEC,
        chunk_size: int = CHUNK_SIZE,
        max_entries: int = CACHE_MAX_ENTRIES,
    ):
        self.root = _CacheNode()
        self.cache_ttl_sec = cache_ttl_sec
        self.chunk_size = max(1, chunk_size)
        self.max_entries = max(1, max_entries)
        self._total_entries = 0
        self._nodes: Dict[int, _CacheNode] = {id(self.root): self.root}
        # (node id, url) -> None。古い順に popitem(last=False) で退避する。
        self._lru: "OrderedDict[tuple[int, str], None]" = OrderedDict()

    def _tokenize(self, text: str) -> List[str]:
        text = text[:CACHE_MAX_PROMPT_CHARS]
        return [
            text[i : i + self.chunk_size]
            for i in range(0, len(text), self.chunk_size)
        ]

    def _prune(self, node: _CacheNode) -> None:
        """空になったノードを根まで遡って削除する（反復処理）"""
        while (
            node is not self.root
            and node.parent is not None
            and not node.children
            and not node.cached_urls
        ):
            parent = node.parent
            if node.chunk is not None:
                parent.children.pop(node.chunk, None)
            self._nodes.pop(id(node), None)
            node = parent

    def _evict_oldest(self) -> None:
        """LRU 先頭のエントリを1つ削除する（O(1)）"""
        if not self._lru:
            return
        key, _ = self._lru.popitem(last=False)
        node = self._nodes.get(key[0])
        if node is None:
            return
        if node.cached_urls.pop(key[1], None) is not None:
            self._total_entries -= 1
            self._prune(node)

    def match_prefix(
        self, prompt: str, active_urls: List[str]
    ) -> Dict[str, float]:
        """各 URL について、プロンプト先頭からのキャッシュ一致率 (0.0〜1.0) を返す"""
        chunks = self._tokenize(prompt)
        if not chunks:
            return {url: 0.0 for url in active_urls}

        now = time.monotonic()
        matched_counts = {url: 0 for url in active_urls}
        node = self.root

        for chunk in chunks:
            node = node.children.get(chunk)
            if node is None:
                break
            for url in active_urls:
                last_used = node.cached_urls.get(url)
                if (
                    last_used is not None
                    and (now - last_used) <= self.cache_ttl_sec
                ):
                    matched_counts[url] += 1

        total_chunks = len(chunks)
        return {
            url: count / total_chunks for url, count in matched_counts.items()
        }

    def insert(self, prompt: str, url: str) -> None:
        """リクエストを割り当てた URL のキャッシュ履歴を更新"""
        chunks = self._tokenize(prompt)
        if not chunks:
            return
        now = time.monotonic()
        node = self.root

        for chunk in chunks:
            child = node.children.get(chunk)
            if child is None:
                child = _CacheNode(parent=node, chunk=chunk)
                node.children[chunk] = child
                self._nodes[id(child)] = child
            node = child

            key = (id(node), url)
            if url in node.cached_urls:
                node.cached_urls[url] = now
                node.cached_urls.move_to_end(url)
                self._lru[key] = None
                self._lru.move_to_end(key)
                continue

            while self._total_entries >= self.max_entries:
                self._evict_oldest()
            node.cached_urls[url] = now
            self._lru[key] = None
            self._total_entries += 1


# モデルごとに独立したキャッシュトラッカー（同一 URL を複数モデルで
# 共有しても、モデル A のキャッシュをモデル B のヒットと誤認しない）
cache_trackers: Dict[str, PrefixCacheTracker] = {}


def _get_cache_tracker(model: str) -> PrefixCacheTracker:
    tracker = cache_trackers.get(model)
    if tracker is None:
        tracker = PrefixCacheTracker(max_entries=CACHE_MAX_ENTRIES)
        cache_trackers[model] = tracker
    return tracker


class RegistrationRequest(BaseModel):
    model: str
    url: str


@app.post("/v1/register", dependencies=[Depends(_require_auth)])
async def register(req: RegistrationRequest):
    """モックサーバーが自身を登録・更新する（同モデルで複数 URL 登録可能）"""
    _validate_registration_fields(req.model, req.url)
    model = req.model
    url = _validate_register_url(req.url)
    now = time.monotonic()

    async with REGISTRY_LOCK:
        entries = REGISTRY.get(model)
        if entries is None:
            if len(REGISTRY) >= MAX_REGISTERED_MODELS:
                raise HTTPException(
                    status_code=429, detail="too many registered models"
                )
            entries = REGISTRY[model] = {}

        existing = entries.get(url)
        if existing is not None and _is_fresh(existing, now):
            # ハートビートによる再登録では instance_id / カウンタを維持する
            instance_id = existing.get("instance_id") or secrets.token_hex(8)
            active_requests = existing.get("active_requests", 0)
            total_requests = existing.get("total_requests", 0)
        else:
            # unregister 後の再登録や TTL 切れは新しい世代として扱う
            if url not in entries and len(entries) >= MAX_URLS_PER_MODEL:
                raise HTTPException(
                    status_code=429, detail="too many urls for model"
                )
            instance_id = secrets.token_hex(8)
            active_requests = 0
            total_requests = 0

        entries[url] = {
            "registered_at": now,
            "ttl": REGISTRY_TTL_DEFAULT,
            "active_requests": active_requests,
            "total_requests": total_requests,
            "instance_id": instance_id,
        }
    logger.info(
        "registered model=%s url=%s ttl=%d", model, url, REGISTRY_TTL_DEFAULT
    )
    return {"status": "registered", "model": model, "url": url}


@app.post("/v1/unregister", dependencies=[Depends(_require_auth)])
async def unregister(req: RegistrationRequest):
    """モックサーバーが終了時に自身を登録解除する（冪等）"""
    _validate_registration_fields(req.model, req.url)
    url = _normalize_url(req.url)
    removed = False
    async with REGISTRY_LOCK:
        if req.model in REGISTRY:
            if url in REGISTRY[req.model]:
                del REGISTRY[req.model][url]
                removed = True
                logger.info(
                    "unregistered model=%s url=%s", req.model, url
                )
            if not REGISTRY[req.model]:
                del REGISTRY[req.model]
    return {
        "status": "unregistered" if removed else "not_found",
        "model": req.model,
        "url": url,
    }


@app.get("/v1/models", dependencies=[Depends(_require_auth)])
async def list_models():
    """有効期限内に登録されているモデル一覧を返す"""
    async with REGISTRY_LOCK:
        now = time.monotonic()
        data = [
            {"id": model, "object": "model", "owned_by": "gateway"}
            for model in REGISTRY
            if _active_urls(model, now)
        ]
    return {"object": "list", "data": data}


@app.get("/v1/instances", dependencies=[Depends(_require_auth)])
async def list_instances():
    """登録済みインスタンスの詳細一覧を返す（デバッグ・監視用）"""
    async with REGISTRY_LOCK:
        now = time.monotonic()
        result = {}
        for model in REGISTRY:
            instances = []
            for url in _active_urls(model, now):
                info = REGISTRY[model][url]
                instances.append(
                    {
                        "url": url,
                        "registered_at": info["registered_at"],
                        "ttl": info["ttl"],
                        "active_requests": info.get("active_requests", 0),
                        "total_requests": info.get("total_requests", 0),
                    }
                )
            if instances:
                result[model] = instances
    return result


@app.get("/metrics", dependencies=[Depends(_require_auth)])
async def metrics(request: Request):
    """モックの /metrics をリレーする（?url= で対象を指定可能）"""
    target = request.query_params.get("url")
    now = time.monotonic()
    async with REGISTRY_LOCK:
        if target:
            target = _normalize_url(target)
            # 任意 URL の中継（SSRF）を防ぐため、有効な登録 URL のみ許可する
            if not _is_active_url(target, now):
                raise HTTPException(
                    status_code=403,
                    detail="url is not a registered active backend",
                )
            targets = [target]
        else:
            # 自動選択時は有効な候補を順に試し、死んだ URL をスキップする
            targets = _all_active_urls(now)

    if not targets:
        raise HTTPException(
            status_code=404,
            detail="No backend available for /metrics",
        )

    last_error: Optional[Exception] = None
    for target in targets:
        if not target.startswith(("http://", "https://")):
            raise HTTPException(
                status_code=400,
                detail="url must start with http:// or https://",
            )
        try:
            resp = await _client.get(f"{target}/metrics")
        except httpx.HTTPError as e:
            last_error = e
            continue

        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "text/plain"),
        )

    raise HTTPException(
        status_code=502,
        detail=f"metrics backend failed: {last_error}",
    )


async def _pick_backend_candidates(model: str, prompt: str) -> List[str]:
    """スコア順にソートした候補URLリストを返す（カウントは変更しない）"""
    now = time.monotonic()
    async with REGISTRY_LOCK:
        active_urls = _active_urls(model, now)
        if not active_urls:
            return []
        # ロック内で高コストなキャッシュ操作をしないため、必要最小限をコピーする
        valid = {url: REGISTRY[model][url] for url in active_urls}

    if ENABLE_CACHE_AWARE_ROUTING:
        # キャッシュ木の走査はロック外で実行する
        hit_ratios = _get_cache_tracker(model).match_prefix(prompt, active_urls)
    else:
        hit_ratios = {}

    # どのモックにもキャッシュヒットがない場合、処理中リクエストが 0 の
    # モックがあればそれを優先して割り当てる。候補順は固定だと先頭に
    # 集中するため、アイドル候補はシャッフルして負荷を分散する。
    if not any(hit_ratios.values()):
        idle_urls = [
            url for url in active_urls if valid[url]["active_requests"] == 0
        ]
        if idle_urls:
            random.shuffle(idle_urls)
            return idle_urls

    scored: List[tuple[float, str]] = []
    for url, info in valid.items():
        active = info["active_requests"]

        # 高負荷のモックは候補から除外（負荷保護）
        if active >= MAX_QUEUE_THRESHOLD:
            continue

        # 固定容量（MAX_QUEUE_THRESHOLD）で正規化し、負荷が上がるほど
        # ペナルティが大きくなるようにする。
        score = (
            CACHE_WEIGHT * hit_ratios.get(url, 0.0)
            - LOAD_WEIGHT * active / MAX_QUEUE_THRESHOLD
        )
        scored.append((score, url))

    if scored:
        scored.sort(key=lambda item: item[0], reverse=True)
        return [url for _, url in scored]

    # 全モックが高負荷の場合は、最も負荷の低い順にフォールバック
    return sorted(valid, key=lambda url: valid[url]["active_requests"])


async def _acquire_backend(model: str, url: str) -> Optional[str]:
    """指定URLをリクエスト用に確保し、instance_id（世代）を返す"""
    now = time.monotonic()
    async with REGISTRY_LOCK:
        info = REGISTRY.get(model, {}).get(url)
        if info is None or not _is_fresh(info, now):
            return None
        generation = info.get("instance_id")
        if not generation:
            generation = info["instance_id"] = secrets.token_hex(8)
        info["active_requests"] += 1
        info["total_requests"] += 1
    return generation


def _record_cache_hit(model: str, url: str, prompt: str) -> None:
    """リクエスト処理が確定したバックエンドに対してのみキャッシュ履歴を更新する"""
    if ENABLE_CACHE_AWARE_ROUTING and prompt:
        _get_cache_tracker(model).insert(prompt, url)


def _extract_prompt_from_body(body: dict) -> str:
    """リクエストボディからプロンプトテキストを抽出（キャッシュマッチング用）

    Mock サーバーのキャッシュ履歴は「最後の user メッセージ」で記録されるため、
    Gateway 側も同じキーを使う。
    """
    messages = body.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if (
                isinstance(msg, dict)
                and msg.get("role") == "user"
                and isinstance(msg.get("content"), str)
            ):
                return msg["content"]
        return ""
    prompt = body.get("prompt", "")
    return prompt if isinstance(prompt, str) else ""


async def _complete_backend_request(
    model: str, url: str, generation: Optional[str]
):
    """取得時と同じ世代のエントリだけ active_requests をデクリメントする"""
    async with REGISTRY_LOCK:
        info = REGISTRY.get(model, {}).get(url)
        if (
            info
            and generation is not None
            and info.get("instance_id") == generation
            and info["active_requests"] > 0
        ):
            info["active_requests"] -= 1


async def _proxy(path: str, request: Request):
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_REQUEST_BODY_BYTES:
                raise HTTPException(
                    status_code=413, detail="Request body is too large"
                )
        except ValueError:
            raise HTTPException(
                status_code=400, detail="Invalid Content-Length"
            )

    raw_body = await request.body()
    if len(raw_body) > MAX_REQUEST_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Request body is too large")
    try:
        body = json.loads(raw_body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(
            status_code=400, detail="Request body must be valid JSON"
        )
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object"
        )

    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise HTTPException(
            status_code=400, detail="'model' field must be a non-empty string"
        )

    prompt = _extract_prompt_from_body(body)

    # 候補URLリストをスコア順に取得
    candidates = await _pick_backend_candidates(model, prompt)

    if not candidates:
        raise HTTPException(
            status_code=404, detail=f"No backend found for model: {model}"
        )

    # ホップバイホップヘッダーや不要なヘッダーは転送しない
    headers = {
        key: value
        for key, value in request.headers.items()
        if key not in HOP_BY_HOP_HEADERS
    }

    last_error: Optional[Exception] = None
    total_candidates = len(candidates)

    for idx, backend in enumerate(candidates):
        is_last_candidate = idx == total_candidates - 1
        url = f"{_normalize_url(backend)}{path}"

        # このURLを確保（カウントアップのみ。キャッシュ更新は応答確定後に実施）
        generation = await _acquire_backend(model, backend)
        if generation is None:
            last_error = RuntimeError(f"backend became unavailable: {backend}")
            continue

        released = False
        streaming = False
        stream_ctx = None
        entered = False

        async def _release(bk=backend, gen=generation):
            nonlocal released
            if not released:
                await _complete_backend_request(model, bk, gen)
                released = True

        try:
            # リクエストの stream フラグではなく、実際のレスポンスの
            # Content-Type を見てストリーミングかどうかを判定する。
            stream_ctx = _client.stream(
                "POST", url, json=body, headers=headers
            )
            resp = await stream_ctx.__aenter__()
            entered = True

            # 502/503/504 の場合は他候補へフォールバックする
            if (
                resp.status_code in RETRYABLE_STATUS_CODES
                and not is_last_candidate
            ):
                last_error = RuntimeError(
                    f"backend {backend} returned HTTP {resp.status_code}"
                )
                logger.warning(
                    "backend %s returned HTTP %d, trying next candidate...",
                    backend,
                    resp.status_code,
                )
                continue

            # 処理するバックエンドが確定した時点でキャッシュ履歴を更新
            if resp.status_code < 500:
                _record_cache_hit(model, backend, prompt)

            resp_headers = {"X-Gateway-Backend": backend}
            content_type = resp.headers.get("content-type", "").lower()

            if "text/event-stream" in content_type:

                async def _stream(
                    ctx=stream_ctx, r=resp, bk=backend, gen=generation
                ):
                    try:
                        async for chunk in r.aiter_bytes():
                            yield chunk
                    except asyncio.CancelledError:
                        raise
                    except Exception as stream_err:
                        logger.error(
                            "stream interrupted from backend %s: %s",
                            bk,
                            stream_err,
                        )
                        err_payload = json.dumps(
                            {
                                "error": {
                                    "message": "Upstream stream interrupted",
                                    "type": "upstream_error",
                                }
                            }
                        )
                        yield f"data: {err_payload}\n\ndata: [DONE]\n\n".encode(
                            "utf-8"
                        )
                    finally:
                        try:
                            await ctx.__aexit__(None, None, None)
                        finally:
                            await _release(bk, gen)

                response = StreamingResponse(
                    _stream(),
                    status_code=resp.status_code,
                    media_type="text/event-stream",
                    headers=resp_headers,
                )
                streaming = True
                return response

            # 非ストリーミング（JSON など）は本文を読み切ってから返す
            content = await resp.aread()
            await _release()

            try:
                data = json.loads(content)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return Response(
                    content=content,
                    status_code=resp.status_code,
                    headers=resp_headers,
                    media_type=resp.headers.get(
                        "content-type", "application/octet-stream"
                    ),
                )
            return JSONResponse(
                content=data,
                status_code=resp.status_code,
                headers=resp_headers,
            )
        except Exception as e:
            last_error = e
            logger.warning(
                "backend %s failed: %s, trying next...", backend, e
            )
            continue
        finally:
            # ストリーミングは _stream() 側でコンテキストを閉じる。
            # それ以外は例外・キャンセル時も含めて必ずここで解放する。
            if not streaming:
                if entered and stream_ctx is not None:
                    try:
                        await stream_ctx.__aexit__(None, None, None)
                    except Exception:
                        pass
                await _release()

    # すべての候補が失敗した場合
    raise HTTPException(
        status_code=502,
        detail=f"All backends failed for model {model}. Last error: {last_error}",
    )


@app.post("/v1/chat/completions", dependencies=[Depends(_require_auth)])
async def chat_completions(request: Request):
    return await _proxy("/v1/chat/completions", request)


@app.post("/v1/completions", dependencies=[Depends(_require_auth)])
async def completions(request: Request):
    return await _proxy("/v1/completions", request)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer")
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def main():
    parser = argparse.ArgumentParser(description="Mock SGLang Gateway")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument(
        "--enable-cache-aware-routing",
        action="store_true",
        default=True,
        help="Enable cache-aware routing (default: True)",
    )
    parser.add_argument(
        "--disable-cache-aware-routing",
        action="store_false",
        dest="enable_cache_aware_routing",
        help="Disable cache-aware routing",
    )
    parser.add_argument(
        "--registry-ttl",
        type=_positive_int,
        default=REGISTRY_TTL_DEFAULT,
        help=f"Registration TTL in seconds (default: {REGISTRY_TTL_DEFAULT})",
    )
    parser.add_argument(
        "--api-token",
        default=os.environ.get("GATEWAY_API_TOKEN"),
        help="Bearer token required for API endpoints (env: GATEWAY_API_TOKEN)",
    )
    parser.add_argument(
        "--allowed-register-host",
        action="append",
        default=None,
        help="Restrict registration to this host (repeatable)",
    )
    args = parser.parse_args()
    allowed_hosts = (
        args.allowed_register_host
        if args.allowed_register_host is not None
        else sorted(ALLOWED_REGISTER_HOSTS)
    )

    # uvicorn は "gateway_server:app" を別モジュールとして import するため、
    # 設定は import 先のモジュールへ反映する（__main__ 側の global では反映されない）。
    import gateway_server as _gateway_module

    _gateway_module.ENABLE_CACHE_AWARE_ROUTING = (
        args.enable_cache_aware_routing
    )
    _gateway_module.REGISTRY_TTL_DEFAULT = args.registry_ttl
    _gateway_module.API_TOKEN = args.api_token
    _gateway_module.ALLOWED_REGISTER_HOSTS = {
        host.lower() for host in allowed_hosts
    }

    # --reload は別プロセスでモジュールを再 import するため、
    # 環境変数経由でも設定を渡す。
    os.environ["GATEWAY_ENABLE_CACHE_AWARE_ROUTING"] = (
        "1" if args.enable_cache_aware_routing else "0"
    )
    os.environ["GATEWAY_REGISTRY_TTL"] = str(args.registry_ttl)
    os.environ["GATEWAY_API_TOKEN"] = args.api_token or ""
    os.environ["GATEWAY_ALLOWED_REGISTER_HOSTS"] = ",".join(
        sorted(_gateway_module.ALLOWED_REGISTER_HOSTS)
    )

    if not args.api_token:
        logger.warning(
            "--api-token is not set; "
            "registration and proxy endpoints are unauthenticated"
        )

    import uvicorn

    uvicorn.run(
        "gateway_server:app", host=args.host, port=args.port, reload=args.reload
    )


if __name__ == "__main__":
    main()