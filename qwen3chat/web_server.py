"""Local web server for the Qwen Studio browser interface."""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import mimetypes
import re
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from chat import StreamingThinkingParser
from model_runtime import (
    GenerationCancelled,
    GenerationOptions,
    ModelDescriptor,
    ModelManager,
    RuntimeError_,
    discover_models,
)


WEB_DIRECTORY = Path(__file__).with_name("web")
MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_MESSAGE_CHARACTERS = 32_000


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def _decode_data_url(value: str) -> tuple[bytes, str]:
    if not isinstance(value, str):
        raise RuntimeError_("图片数据格式无效。")
    match = re.match(
        r"^data:(image/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/=\r\n]+)$",
        value,
        flags=re.IGNORECASE,
    )
    if match is None:
        raise RuntimeError_("仅支持 PNG、JPEG、WebP 和 GIF 图片。")
    mime, encoded = match.groups()
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RuntimeError_("图片 Base64 数据损坏。") from exc
    if len(raw) > MAX_IMAGE_BYTES:
        raise RuntimeError_("单张图片不能超过 10 MB。")
    return raw, mime


def decode_images(items: Sequence[object]) -> list[object]:
    if len(items) > MAX_IMAGES:
        raise RuntimeError_(f"每次最多发送 {MAX_IMAGES} 张图片。")
    if not items:
        return []
    try:
        from PIL import Image, ImageOps
    except Exception as exc:
        raise RuntimeError_(
            "读取图片需要 Pillow。请执行 python -m pip install -r requirements.txt"
        ) from exc
    decoded: list[object] = []
    for item in items:
        if isinstance(item, Mapping):
            data_url = item.get("data_url")
        else:
            data_url = item
        raw, _mime = _decode_data_url(data_url)  # type: ignore[arg-type]
        try:
            with Image.open(io.BytesIO(raw)) as source:
                if source.width * source.height > 30_000_000:
                    raise RuntimeError_("图片分辨率过大，最多支持 3000 万像素。")
                source.seek(0)
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
                decoded.append(image)
        except RuntimeError_:
            raise
        except Exception as exc:
            raise RuntimeError_(f"无法读取图片：{exc}") from exc
    return decoded


def validate_chat_payload(
    payload: object,
) -> tuple[str, list[dict[str, str]], list[object], GenerationOptions]:
    if not isinstance(payload, Mapping):
        raise RuntimeError_("请求正文必须是 JSON 对象。")
    request_id = str(payload.get("request_id") or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", request_id):
        raise RuntimeError_("request_id 格式无效。")

    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise RuntimeError_("messages 不能为空。")
    if len(raw_messages) > 80:
        raise RuntimeError_("会话过长，请新建对话。")
    messages: list[dict[str, str]] = []
    for raw in raw_messages:
        if not isinstance(raw, Mapping):
            raise RuntimeError_("消息格式无效。")
        role = raw.get("role")
        content = raw.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            raise RuntimeError_("消息只允许包含 user / assistant 角色与文本。")
        if len(content) > MAX_MESSAGE_CHARACTERS:
            raise RuntimeError_(f"单条消息不能超过 {MAX_MESSAGE_CHARACTERS:,} 个字符。")
        messages.append({"role": role, "content": content})
    if messages[-1]["role"] != "user":
        raise RuntimeError_("最后一条消息必须来自用户。")

    raw_options = payload.get("options")
    if not isinstance(raw_options, Mapping):
        raw_options = {}
    system_prompt = raw_options.get("system_prompt")
    if system_prompt is None:
        system_prompt = ""
    if not isinstance(system_prompt, str) or len(system_prompt) > 20_000:
        raise RuntimeError_("系统提示词格式无效或超过 20,000 字符。")
    if system_prompt.strip():
        messages.insert(
            0, {"role": "system", "content": system_prompt.strip()}
        )

    try:
        max_tokens = int(raw_options.get("max_tokens", 2048))
    except (TypeError, ValueError) as exc:
        raise RuntimeError_("最大输出必须是整数。") from exc
    if not 1 <= max_tokens <= 16_384:
        raise RuntimeError_("最大输出必须位于 1 到 16,384 之间。")

    temperature_value = raw_options.get("temperature")
    if temperature_value in (None, "", "auto"):
        temperature = None
    else:
        try:
            temperature = float(temperature_value)
        except (TypeError, ValueError) as exc:
            raise RuntimeError_("temperature 必须是数字或 auto。") from exc
        if not 0 <= temperature <= 2:
            raise RuntimeError_("temperature 必须位于 0 到 2 之间。")

    top_p_value = raw_options.get("top_p")
    if top_p_value in (None, "", "auto"):
        top_p = None
    else:
        try:
            top_p = float(top_p_value)
        except (TypeError, ValueError) as exc:
            raise RuntimeError_("top_p 必须是数字。") from exc
        if not 0.05 <= top_p <= 1:
            raise RuntimeError_("top_p 必须位于 0.05 到 1 之间。")

    raw_images = payload.get("images", [])
    if raw_images is None:
        raw_images = []
    if not isinstance(raw_images, list):
        raise RuntimeError_("images 必须是数组。")
    images = decode_images(raw_images)
    options = GenerationOptions(
        enable_thinking=bool(raw_options.get("enable_thinking", False)),
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=20,
    )
    return request_id, messages, images, options


class ChatHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        manager: ModelManager,
        *,
        web_directory: Path = WEB_DIRECTORY,
    ) -> None:
        self.manager = manager
        self.web_directory = web_directory.resolve()
        super().__init__(server_address, ChatRequestHandler)


class ChatRequestHandler(BaseHTTPRequestHandler):
    server: ChatHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        message = format % args
        if "/api/status" not in message:
            sys.stderr.write(f"[web] {self.address_string()} {message}\n")

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _send_json(self, status: int, value: object) -> None:
        self._send_bytes(
            status,
            _json_bytes(value),
            "application/json; charset=utf-8",
        )

    def _send_error_json(
        self, status: int, message: str, *, code: str = "request_error"
    ) -> None:
        self._send_json(status, {"error": {"code": code, "message": message}})

    def _read_json(self) -> object:
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length or "0")
        except ValueError as exc:
            raise RuntimeError_("Content-Length 无效。") from exc
        if length <= 0:
            raise RuntimeError_("请求正文不能为空。")
        if length > MAX_REQUEST_BYTES:
            raise RuntimeError_("请求过大，图片总大小不能超过 32 MB。")
        body = self.rfile.read(length)
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError_("请求正文不是有效的 UTF-8 JSON。") from exc

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/status":
            self._send_json(HTTPStatus.OK, self.server.manager.status())
            return
        if path == "/api/health":
            self._send_json(
                HTTPStatus.OK, {"ok": True, "state": self.server.manager.status()["state"]}
            )
            return
        self._serve_static(path)

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve_static(urlparse(self.path).path)

    def _serve_static(self, path: str) -> None:
        relative = "index.html" if path in {"", "/"} else path.lstrip("/")
        candidate = (self.server.web_directory / relative).resolve()
        try:
            candidate.relative_to(self.server.web_directory)
        except ValueError:
            self._send_error_json(HTTPStatus.NOT_FOUND, "页面不存在。", code="not_found")
            return
        if not candidate.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "页面不存在。", code="not_found")
            return
        mime = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        if candidate.suffix in {".js", ".css", ".html", ".svg"}:
            mime = {
                ".js": "text/javascript",
                ".css": "text/css",
                ".html": "text/html",
                ".svg": "image/svg+xml",
            }[candidate.suffix]
        if mime.startswith("text/") or mime in {
            "application/javascript",
            "image/svg+xml",
        }:
            mime += "; charset=utf-8"
        self._send_bytes(
            HTTPStatus.OK,
            candidate.read_bytes(),
            mime,
            cache_control="no-cache",
        )

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/api/models/select":
                self._handle_select_model()
            elif path == "/api/chat":
                self._handle_chat()
            elif path == "/api/cancel":
                self._handle_cancel()
            else:
                self._send_error_json(
                    HTTPStatus.NOT_FOUND, "接口不存在。", code="not_found"
                )
        except RuntimeError_ as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self.log_error("Unhandled request error: %r", exc)
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "服务器处理请求时发生意外错误。",
                code="internal_error",
            )

    def _handle_select_model(self) -> None:
        payload = self._read_json()
        if not isinstance(payload, Mapping):
            raise RuntimeError_("请求正文必须是 JSON 对象。")
        model_id = payload.get("model_id")
        if not isinstance(model_id, str):
            raise RuntimeError_("缺少 model_id。")
        self.server.manager.select(model_id)
        self._send_json(
            HTTPStatus.ACCEPTED,
            {"ok": True, "status": self.server.manager.status()},
        )

    def _handle_cancel(self) -> None:
        payload = self._read_json()
        if not isinstance(payload, Mapping):
            raise RuntimeError_("请求正文必须是 JSON 对象。")
        request_id = str(payload.get("request_id") or "")
        cancelled = self.server.manager.cancel(request_id)
        self._send_json(HTTPStatus.OK, {"ok": True, "cancelled": cancelled})

    def _handle_chat(self) -> None:
        payload = self._read_json()
        request_id, messages, images, options = validate_chat_payload(payload)
        runtime = self.server.manager.status().get("runtime") or {}
        if images and not runtime.get("multimodal", False):
            raise RuntimeError_("当前模型仅支持文本，不能发送图片。")

        requested_model = (
            payload.get("model_id") if isinstance(payload, Mapping) else None
        )
        status = self.server.manager.status()
        if (
            isinstance(requested_model, str)
            and requested_model != status.get("selected_id")
        ):
            self.server.manager.select(requested_model)

        context = self.server.manager.acquire_backend()
        try:
            backend = context.__enter__()
        except RuntimeError_ as exc:
            self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, str(exc), code="model_error")
            return

        cancel_event = self.server.manager.register_job(request_id)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(event: Mapping[str, object]) -> None:
            encoded = _json_bytes(event) + b"\n"
            try:
                self.wfile.write(f"{len(encoded):X}\r\n".encode("ascii"))
                self.wfile.write(encoded)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                cancel_event.set()

        def finish_chunks() -> None:
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        parser_box: list[StreamingThinkingParser | None] = [None]
        started_box: list[object] = [None]

        def on_started(started: object) -> None:
            started_box[0] = started
            prefill = bool(getattr(started, "thinking_prefilled", False))
            parser_box[0] = StreamingThinkingParser(
                start_in_thinking=prefill
            )
            emit(
                {
                    "type": "start",
                    "request_id": request_id,
                    "model_id": backend.descriptor.id,
                    "prompt_tokens": getattr(started, "prompt_tokens", 0),
                    "dropped_messages": getattr(started, "dropped_messages", 0),
                }
            )

        def on_delta(chunk: str) -> None:
            parser = parser_box[0]
            if parser is None:
                parser = StreamingThinkingParser()
                parser_box[0] = parser
            for kind, text in parser.feed(chunk):
                emit(
                    {
                        "type": "delta" if kind == "answer" else "thinking",
                        "text": text,
                    }
                )

        try:
            result = backend.generate(
                messages,
                images,
                options,
                cancel_event,
                on_delta=on_delta,
                on_started=on_started,
            )
            parser = parser_box[0]
            if parser is not None:
                for kind, text in parser.finish():
                    emit(
                        {
                            "type": "delta" if kind == "answer" else "thinking",
                            "text": text,
                        }
                    )
            emit(
                {
                    "type": "done",
                    "request_id": request_id,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "dropped_messages": result.dropped_messages,
                    "elapsed_seconds": round(result.elapsed_seconds, 3),
                    "tokens_per_second": round(result.tokens_per_second, 2),
                }
            )
        except GenerationCancelled:
            emit({"type": "cancelled", "request_id": request_id})
        except Exception as exc:
            emit(
                {
                    "type": "error",
                    "request_id": request_id,
                    "message": str(exc) or type(exc).__name__,
                }
            )
        finally:
            self.server.manager.remove_job(request_id, cancel_event)
            finish_chunks()
            context.__exit__(None, None, None)


def resolve_initial_model(
    models: Sequence[ModelDescriptor], requested: str
) -> ModelDescriptor | None:
    if not models:
        return None
    if not requested or requested.lower() == "auto":
        return models[0]
    lowered = requested.lower()
    for model in models:
        if lowered in {
            model.id.lower(),
            model.name.lower(),
            str(model.path).lower(),
        }:
            return model
    try:
        requested_path = Path(requested).expanduser().resolve()
    except OSError:
        requested_path = None
    if requested_path is not None:
        for model in models:
            if model.path == requested_path:
                return model
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="启动 Qwen Studio 本地 Web UI，兼容 Qwen3 与 Qwen3.5。"
    )
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=7860, help="监听端口，默认 7860")
    parser.add_argument(
        "--model",
        default="auto",
        help="模型 ID、名称或路径；auto 会优先选择最新的 Qwen3.5",
    )
    parser.add_argument(
        "--model-root",
        action="append",
        default=[],
        help="额外的模型搜索目录，可重复传入",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
    )
    parser.add_argument(
        "--quantization",
        choices=["auto", "4bit", "none"],
        default="auto",
        help="auto 会在显存放不下权重时自动启用 4-bit NF4",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=16384,
        help="输入与输出合计上下文，默认 16384",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--open", action="store_true", help="就绪后自动打开浏览器")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 1 <= args.port <= 65535:
        print("错误：--port 必须在 1 到 65535 之间。", file=sys.stderr)
        return 2
    models = discover_models(args.model_root or None)
    initial = resolve_initial_model(models, args.model)
    if initial is None:
        if not models:
            print(
                "错误：没有发现完整模型。请检查 D:\\modelscope_models，"
                "或通过 --model-root 传入模型目录。",
                file=sys.stderr,
            )
        else:
            names = "、".join(model.id for model in models)
            print(f"错误：找不到模型 {args.model}。可选模型：{names}", file=sys.stderr)
        return 2

    manager = ModelManager(
        models,
        initial_model_id=initial.id,
        device=args.device,
        dtype=args.dtype,
        quantization=args.quantization,
        max_model_len=args.max_model_len,
        seed=args.seed,
        log=lambda text: print(f"[模型] {text}", flush=True),
    )
    try:
        server = ChatHTTPServer((args.host, args.port), manager)
    except OSError as exc:
        print(f"错误：无法监听 {args.host}:{args.port}：{exc}", file=sys.stderr)
        return 2
    actual_host, actual_port = server.server_address[:2]
    display_host = "127.0.0.1" if actual_host in {"0.0.0.0", "::"} else actual_host
    url = f"http://{display_host}:{actual_port}"
    print(f"Qwen Studio 已启动：{url}", flush=True)
    print("按 Ctrl+C 停止服务。", flush=True)
    manager.start()
    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n正在停止服务……", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
