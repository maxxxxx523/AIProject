"""Send an exported Qwen Studio chat JSON file to the local web API."""

from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib import error, request


DEFAULT_INPUT = "test.json"
DEFAULT_BASE_URL = "http://127.0.0.1:7860"
DEFAULT_MAX_TOKENS = 512
MAX_MAX_TOKENS = 16_384


class SendChatError(RuntimeError):
    """An expected, user-facing error."""


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须大于 0")
    return number


def valid_temperature(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 2:
        raise argparse.ArgumentTypeError("必须位于 0 到 2 之间")
    return number


def valid_top_p(value: str) -> float:
    number = float(value)
    if not 0.05 <= number <= 1:
        raise argparse.ArgumentTypeError("必须位于 0.05 到 1 之间")
    return number


def reconfigure_output() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def load_export(path: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise SendChatError(f"找不到输入文件：{path}") from exc
    except OSError as exc:
        raise SendChatError(f"无法读取输入文件 {path}：{exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SendChatError(f"输入文件不是有效的 UTF-8 JSON：{exc}") from exc

    if isinstance(raw, list):
        metadata: dict[str, Any] = {}
        raw_messages: object = raw
    elif isinstance(raw, Mapping):
        metadata = dict(raw)
        raw_messages = raw.get("messages")
    else:
        raise SendChatError("输入 JSON 必须是对象或消息数组。")

    if not isinstance(raw_messages, list) or not raw_messages:
        raise SendChatError("输入 JSON 的 messages 不能为空。")

    messages: list[dict[str, str]] = []
    for index, item in enumerate(raw_messages, start=1):
        if not isinstance(item, Mapping):
            raise SendChatError(f"第 {index} 条消息格式无效。")
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            raise SendChatError(
                f"第 {index} 条消息只允许包含 user / assistant 角色与字符串 content。"
            )
        messages.append({"role": role, "content": content})

    if messages[-1]["role"] != "user":
        raise SendChatError(
            "最后一条消息必须是 user；如果导出会话以回答结尾，"
            "请先在 JSON 末尾添加一条新的用户消息。"
        )

    return metadata, messages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="读取导出的会话 JSON，并发送给本地 Qwen Studio 模型。"
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=DEFAULT_INPUT,
        help=f"会话 JSON 文件（默认：{DEFAULT_INPUT}）",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Qwen Studio 服务地址（默认：{DEFAULT_BASE_URL}）",
    )
    parser.add_argument(
        "--model",
        help="模型 ID；省略时使用服务端当前选中的模型",
    )
    parser.add_argument(
        "--max-tokens",
        type=positive_int,
        default=DEFAULT_MAX_TOKENS,
        help=f"最大输出 tokens（默认：{DEFAULT_MAX_TOKENS}）",
    )
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument(
        "--thinking",
        dest="enable_thinking",
        action="store_true",
        help="开启思考模式",
    )
    thinking.add_argument(
        "--no-thinking",
        dest="enable_thinking",
        action="store_false",
        help="关闭思考模式（默认）",
    )
    parser.set_defaults(enable_thinking=False)
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help="在标准错误输出中显示思考内容",
    )
    parser.add_argument(
        "--temperature",
        type=valid_temperature,
        help="采样温度，范围 0 到 2；省略时使用模型自动值",
    )
    parser.add_argument(
        "--top-p",
        type=valid_top_p,
        help="Top-P，范围 0.05 到 1；省略时使用模型自动值",
    )
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument(
        "--system-prompt",
        help="设置本次请求的系统提示词",
    )
    prompt_group.add_argument(
        "--use-title",
        action="store_true",
        help="把导出文件中的 title 作为系统提示词",
    )
    parser.add_argument(
        "--request-id",
        help="自定义 request_id；默认自动生成",
    )
    parser.add_argument(
        "--timeout",
        type=positive_float,
        default=120.0,
        help="网络读取超时秒数（默认：120）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印将发送的请求 JSON，不调用模型",
    )
    return parser


def build_payload(
    args: argparse.Namespace,
    metadata: Mapping[str, Any],
    messages: Sequence[dict[str, str]],
) -> dict[str, Any]:
    request_id = args.request_id or uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", request_id):
        raise SendChatError(
            "--request-id 只能包含字母、数字、下划线、点、冒号和连字符，且不超过 100 个字符。"
        )
    if args.max_tokens > MAX_MAX_TOKENS:
        raise SendChatError(f"--max-tokens 不能超过 {MAX_MAX_TOKENS}。")

    options: dict[str, Any] = {
        "enable_thinking": args.enable_thinking,
        "max_tokens": args.max_tokens,
    }
    if args.temperature is not None:
        options["temperature"] = args.temperature
    if args.top_p is not None:
        options["top_p"] = args.top_p

    system_prompt = args.system_prompt
    if args.use_title:
        title = metadata.get("title")
        if not isinstance(title, str) or not title.strip():
            raise SendChatError("--use-title 要求输入 JSON 包含非空字符串 title。")
        system_prompt = title.strip()
    if system_prompt is not None:
        options["system_prompt"] = system_prompt

    payload: dict[str, Any] = {
        "request_id": request_id,
        "messages": list(messages),
        "images": [],
        "options": options,
    }
    if args.model:
        payload["model_id"] = args.model
    return payload


def _extract_http_error(exc: error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        if isinstance(parsed, Mapping):
            details = parsed.get("error")
            if isinstance(details, Mapping) and details.get("message"):
                return str(details["message"])
            if parsed.get("message"):
                return str(parsed["message"])
        return raw.strip() or f"HTTP {exc.code}"
    except (OSError, json.JSONDecodeError):
        return f"HTTP {exc.code} {exc.reason}"


def stream_chat(
    payload: Mapping[str, Any],
    base_url: str,
    timeout: float,
    show_thinking: bool,
) -> None:
    url = base_url.rstrip("/") + "/api/chat"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    http_request = request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/x-ndjson",
        },
        method="POST",
    )

    try:
        response = request.urlopen(http_request, timeout=timeout)
    except error.HTTPError as exc:
        raise SendChatError(_extract_http_error(exc)) from exc
    except error.URLError as exc:
        raise SendChatError(
            f"无法连接 {url}：{exc.reason}。请先启动 web_server.py。"
        ) from exc

    thinking_open = False
    answer_started = False
    completed = False
    summary = ""

    def close_thinking() -> None:
        nonlocal thinking_open
        if thinking_open:
            print("\n[/思考]", file=sys.stderr, flush=True)
            thinking_open = False

    try:
        with response:
            for raw_line in response:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SendChatError(f"服务端返回了无法解析的 NDJSON：{exc}") from exc
                if not isinstance(event, Mapping):
                    continue

                event_type = event.get("type")
                if event_type == "start":
                    dropped = int(event.get("dropped_messages") or 0)
                    if dropped:
                        print(
                            f"提示：上下文过长，服务端省略了最早的 {dropped} 条消息。",
                            file=sys.stderr,
                            flush=True,
                        )
                    continue

                if event_type == "thinking":
                    if show_thinking and event.get("text"):
                        if not thinking_open:
                            print("[思考]", file=sys.stderr, flush=True)
                            thinking_open = True
                        print(event["text"], end="", file=sys.stderr, flush=True)
                    continue

                if event_type == "delta":
                    close_thinking()
                    text = event.get("text")
                    if text:
                        print(text, end="", flush=True)
                        answer_started = True
                    continue

                if event_type == "done":
                    close_thinking()
                    completed = True
                    completion_tokens = event.get("completion_tokens", 0)
                    elapsed = float(event.get("elapsed_seconds") or 0)
                    rate = float(event.get("tokens_per_second") or 0)
                    summary = (
                        f"[完成] {completion_tokens} completion tokens · "
                        f"{elapsed:.2f}s · {rate:.1f} tok/s"
                    )
                    continue

                if event_type == "cancelled":
                    raise SendChatError("生成已被取消。")
                if event_type == "error":
                    raise SendChatError(str(event.get("message") or "模型生成失败。"))
    except (socket.timeout, TimeoutError) as exc:
        raise SendChatError(f"等待模型响应超过 {timeout:g} 秒。") from exc
    except error.URLError as exc:
        raise SendChatError(f"读取模型响应失败：{exc.reason}") from exc
    finally:
        close_thinking()

    if answer_started:
        print()
    if summary:
        print(summary, file=sys.stderr, flush=True)
    if not completed:
        raise SendChatError("服务端流式响应提前结束，没有收到 done 事件。")


def main(argv: Sequence[str] | None = None) -> int:
    reconfigure_output()
    args = build_parser().parse_args(argv)
    try:
        metadata, messages = load_export(Path(args.file))
        payload = build_payload(args, metadata, messages)
        if args.dry_run:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        stream_chat(
            payload=payload,
            base_url=args.base_url,
            timeout=args.timeout,
            show_thinking=args.show_thinking,
        )
        return 0
    except SendChatError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断请求。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
