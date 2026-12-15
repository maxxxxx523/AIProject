"""Qwen3 terminal chat UI powered by Hugging Face Transformers."""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence


DEFAULT_MODEL_PATH = r"D:\modelscope_models\Qwen3-0.6B"
DEFAULT_SYSTEM_PROMPT = (
    "你是一个可靠、简洁的中文助手。回答应准确清晰；"
    "不确定时明确说明，不要编造事实。"
)


class ChatUiError(RuntimeError):
    """An expected, user-facing application error."""


class GenerationCancelled(Exception):
    """The user interrupted an active generation."""


@dataclass
class ChatSettings:
    enable_thinking: bool = False
    show_thinking: bool = False
    temperature: float | None = None
    max_tokens: int = 512

    def effective_temperature(self) -> float:
        if self.temperature is not None:
            return self.temperature
        return 0.6 if self.enable_thinking else 0.7

    def effective_top_p(self) -> float:
        return 0.95 if self.enable_thinking else 0.8


@dataclass(frozen=True)
class GenerationResult:
    completion_tokens: int
    elapsed_seconds: float


@dataclass(frozen=True)
class PromptPack:
    messages: list[dict[str, str]]
    prompt: str
    prompt_tokens: int
    dropped_messages: int


class TerminalStyle:
    """Small ANSI palette that degrades cleanly when color is disabled."""

    codes = {
        "bold": "1",
        "dim": "2",
        "red": "31",
        "green": "32",
        "yellow": "33",
        "cyan": "36",
    }

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def paint(self, name: str, text: str) -> str:
        if not self.enabled or name not in self.codes:
            return text
        return f"\x1b[{self.codes[name]}m{text}\x1b[0m"

    def info(self, text: str) -> None:
        print(self.paint("cyan", text), flush=True)

    def warn(self, text: str) -> None:
        print(self.paint("yellow", f"提示：{text}"), file=sys.stderr, flush=True)

    def error(self, text: str) -> None:
        print(self.paint("red", f"错误：{text}"), file=sys.stderr, flush=True)


def enable_windows_ansi() -> None:
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except (AttributeError, OSError):
        pass


def should_use_color(mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never" or os.environ.get("NO_COLOR") is not None:
        return False
    return sys.stdout.isatty()


def windows_path_to_wsl(path: str) -> str:
    """Keep the script portable when someone runs it on Linux or WSL."""
    match = re.match(r"^([A-Za-z]):[\\/]+(.*)$", path)
    if not match:
        return path
    drive, rest = match.groups()
    return f"/mnt/{drive.lower()}/{rest.replace(chr(92), '/')}"


def normalize_model_path(raw_path: str) -> Path:
    path = os.path.expandvars(os.path.expanduser(raw_path))
    if os.name != "nt":
        path = windows_path_to_wsl(path)
    return Path(path).resolve()


def is_model_directory(path: Path) -> bool:
    return (
        (path / "config.json").is_file()
        and (path / "tokenizer_config.json").is_file()
        and any(path.glob("*.safetensors"))
    )


def resolve_model_directory(raw_path: str) -> Path:
    """Accept either a direct model directory or a ModelScope cache root."""
    path = normalize_model_path(raw_path)
    if not path.exists():
        raise ChatUiError(f"模型路径不存在：{path}")
    if not path.is_dir():
        raise ChatUiError(f"模型路径不是目录：{path}")
    if is_model_directory(path):
        return path

    candidates = [
        candidate.parent
        for candidate in path.rglob("config.json")
        if is_model_directory(candidate.parent)
    ]
    if not candidates:
        raise ChatUiError(
            f"在 {path} 下没有找到完整的模型快照。"
            "目录中应包含 config.json、tokenizer_config.json 和 *.safetensors。"
        )
    return max(candidates, key=lambda item: item.stat().st_mtime)


def apply_chat_template(
    tokenizer: object,
    messages: Sequence[dict[str, str]],
    enable_thinking: bool,
) -> str:
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        return tokenizer.apply_chat_template(
            list(messages),
            enable_thinking=enable_thinking,
            **kwargs,
        )
    except TypeError as exc:
        if "enable_thinking" not in str(exc):
            raise
        return tokenizer.apply_chat_template(list(messages), **kwargs)


def prepare_prompt(
    history: Sequence[dict[str, str]],
    system_prompt: str,
    tokenizer: object,
    max_model_len: int,
    max_tokens: int,
    enable_thinking: bool,
) -> PromptPack:
    """Render a prompt, dropping the oldest complete turns until it fits."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(dict(message) for message in history)

    dropped_messages = 0
    history_start = 1 if system_prompt else 0
    while True:
        prompt = apply_chat_template(tokenizer, messages, enable_thinking)
        prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        if prompt_tokens + max_tokens <= max_model_len:
            return PromptPack(
                messages=messages,
                prompt=prompt,
                prompt_tokens=prompt_tokens,
                dropped_messages=dropped_messages,
            )

        remaining_history = len(messages) - history_start
        if remaining_history <= 1:
            raise ChatUiError(
                f"当前输入过长：提示词 {prompt_tokens} tokens，加上预留的 "
                f"{max_tokens} tokens 后超过 max_model_len={max_model_len}。"
                "请缩短输入、减少 /tokens，或增大 --max-model-len。"
            )

        remove_count = min(2, remaining_history - 1)
        del messages[history_start : history_start + remove_count]
        dropped_messages += remove_count


def partial_tag_suffix(text: str, tag: str) -> int:
    """Length of the longest text suffix that could start ``tag``."""
    for size in range(min(len(text), len(tag) - 1), 0, -1):
        if tag.startswith(text[-size:]):
            return size
    return 0


class StreamingThinkingParser:
    """Separate Qwen3 thinking deltas from answer deltas across chunk borders."""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self, *, start_in_thinking: bool = False) -> None:
        self._raw_chunks: list[str] = []
        self.pending = ""
        self.state = "thinking" if start_in_thinking else "start"
        self.answer_started = False

    @property
    def raw_text(self) -> str:
        return "".join(self._raw_chunks)

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        if not chunk:
            return []
        self._raw_chunks.append(chunk)
        self.pending += chunk
        return self._process(final=False)

    def finish(self) -> list[tuple[str, str]]:
        return self._process(final=True)

    def _process(self, final: bool) -> list[tuple[str, str]]:
        events: list[tuple[str, str]] = []
        while True:
            if self.state == "start":
                stripped = self.pending.lstrip()
                if stripped.startswith(self.OPEN_TAG):
                    self.pending = stripped[len(self.OPEN_TAG) :]
                    self.state = "thinking"
                    continue
                if not final and self.OPEN_TAG.startswith(stripped):
                    break
                self.state = "answer"
                continue

            if self.state == "thinking":
                stripped = self.pending.lstrip("\r\n")
                if stripped.startswith(self.OPEN_TAG):
                    self.pending = stripped[len(self.OPEN_TAG) :]
                    continue
                if (
                    not final
                    and stripped
                    and self.OPEN_TAG.startswith(stripped)
                ):
                    break
                if self.pending != stripped:
                    self.pending = stripped
                close_at = self.pending.find(self.CLOSE_TAG)
                if close_at >= 0:
                    thinking = self.pending[:close_at]
                    if thinking:
                        events.append(("thinking", thinking))
                    self.pending = self.pending[close_at + len(self.CLOSE_TAG) :]
                    self.state = "answer"
                    continue
                if final:
                    if self.pending:
                        events.append(("thinking", self.pending))
                        self.pending = ""
                    break

                keep = partial_tag_suffix(self.pending, self.CLOSE_TAG)
                emit_until = len(self.pending) - keep
                if emit_until > 0:
                    events.append(("thinking", self.pending[:emit_until]))
                    self.pending = self.pending[emit_until:]
                break

            if self.state == "answer":
                if self.pending:
                    if not self.answer_started:
                        self.pending = self.pending.lstrip("\r\n")
                        if not self.pending and not final:
                            break
                        if self.pending:
                            self.answer_started = True
                    if self.pending:
                        events.append(("answer", self.pending))
                        self.pending = ""
                break

        return events


class StreamResponsePrinter:
    """Render parser events to a terminal without duplicating color resets."""

    def __init__(self, show_thinking: bool, ui: TerminalStyle) -> None:
        self.show_thinking = show_thinking
        self.ui = ui
        self.thinking_seen = False
        self.thinking_visible = False
        self.answer_printed = False
        self.printed_anything = False
        self.last_character = ""

    def _write(self, text: str) -> None:
        if not text:
            return
        print(text, end="", flush=True)
        self.printed_anything = True
        self.last_character = text[-1]

    def _newline_if_needed(self) -> None:
        if self.printed_anything and self.last_character != "\n":
            print()
            self.last_character = "\n"

    def _close_thinking(self) -> None:
        if not self.thinking_visible:
            return
        self._newline_if_needed()
        self._write(self.ui.paint("yellow", "[/思考]\n"))
        self.thinking_visible = False

    def handle(self, events: Sequence[tuple[str, str]]) -> None:
        for kind, text in events:
            if not text:
                continue
            if kind == "thinking":
                self.thinking_seen = True
                if not self.show_thinking:
                    continue
                if not self.thinking_visible:
                    self._newline_if_needed()
                    self._write(self.ui.paint("yellow", "[思考]\n"))
                    self.thinking_visible = True
                self._write(self.ui.paint("dim", text))
                continue

            if kind == "answer":
                self._close_thinking()
                self._write(text)
                self.answer_printed = True

    def finish(self) -> None:
        self._close_thinking()
        self._newline_if_needed()
        if self.answer_printed:
            return
        if self.thinking_seen:
            message = "（模型只生成了思考内容，没有最终回答）"
        else:
            message = "（模型返回了空文本）"
        self._write(self.ui.paint("dim", message + "\n"))


class TransformersBackend:
    def __init__(
        self,
        model_dir: Path,
        device_name: str,
        dtype_name: str,
        max_model_len: int,
        seed: int,
        ui: TerminalStyle,
    ) -> None:
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                StoppingCriteria,
                StoppingCriteriaList,
                TextIteratorStreamer,
            )
        except Exception as exc:
            raise ChatUiError(
                "无法导入 PyTorch/Transformers。请执行 "
                "`python -m pip install -r requirements.txt`。"
            ) from exc

        if device_name == "cuda" and not torch.cuda.is_available():
            raise ChatUiError("指定了 --device cuda，但 PyTorch 检测不到 CUDA GPU。")
        if device_name == "auto":
            actual_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            actual_device = device_name
        self.device = torch.device(actual_device)

        if dtype_name == "auto":
            if actual_device == "cuda":
                actual_dtype = (
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                )
            else:
                actual_dtype = torch.float32
        else:
            actual_dtype = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }[dtype_name]
        if actual_device == "cpu" and actual_dtype in {
            torch.bfloat16,
            torch.float16,
        }:
            ui.warn("CPU 推理不支持稳定使用半精度，已切换为 float32。")
            actual_dtype = torch.float32

        self.torch = torch
        self.dtype = actual_dtype
        self.StoppingCriteria = StoppingCriteria
        self.StoppingCriteriaList = StoppingCriteriaList
        self.TextIteratorStreamer = TextIteratorStreamer
        torch.manual_seed(seed)
        if actual_device == "cuda":
            torch.cuda.manual_seed_all(seed)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir),
                local_files_only=True,
                use_fast=True,
            )
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                local_files_only=True,
                dtype=actual_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True,
            )
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            raise ChatUiError(
                f"加载模型失败（{type(exc).__name__}: {exc}）。"
                "请检查模型快照、显卡驱动和显存。"
            ) from exc

        model_limit = int(
            getattr(self.model.config, "max_position_embeddings", max_model_len)
        )
        if max_model_len > model_limit:
            raise ChatUiError(
                f"--max-model-len={max_model_len} 超过模型上限 {model_limit}。"
            )

        device_label = actual_device
        if actual_device == "cuda":
            device_label = f"CUDA · {torch.cuda.get_device_name(0)}"
        ui.info(
            f"模型已加载到 {device_label}，精度为 {str(actual_dtype).replace('torch.', '')}。"
        )

    def generate(
        self,
        prompt: str,
        temperature: float,
        top_p: float,
        top_k: int,
        max_tokens: int,
        on_delta: Callable[[str], None],
        cancel_event: threading.Event,
    ) -> GenerationResult:
        torch = self.torch
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )
        inputs = {
            name: tensor.to(self.device)
            for name, tensor in encoded.items()
        }
        prompt_length = int(inputs["input_ids"].shape[1])
        streamer = self.TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        outer_cancel_event = cancel_event
        StoppingCriteria = self.StoppingCriteria

        class EventStoppingCriteria(StoppingCriteria):
            def __call__(
                self,
                input_ids: object,
                scores: object,
                **kwargs: object,
            ) -> bool:
                del input_ids, scores, kwargs
                return outer_cancel_event.is_set()

        eos_token_id = getattr(
            self.model.generation_config,
            "eos_token_id",
            self.tokenizer.eos_token_id,
        )
        generation_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": max_tokens,
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": eos_token_id,
            "stopping_criteria": self.StoppingCriteriaList(
                [EventStoppingCriteria()]
            ),
            "use_cache": True,
        }

        outputs: list[object] = []
        errors: list[BaseException] = []

        def run_generation() -> None:
            try:
                with torch.inference_mode():
                    outputs.append(self.model.generate(**generation_kwargs))
            except BaseException as exc:
                errors.append(exc)
                streamer.end()

        thread = threading.Thread(
            target=run_generation,
            name="qwen3-generation",
            daemon=True,
        )
        started_at = time.perf_counter()
        thread.start()
        try:
            for chunk in streamer:
                on_delta(chunk)
        except KeyboardInterrupt as exc:
            cancel_event.set()
            for _ in streamer:
                pass
            thread.join()
            raise GenerationCancelled from exc
        finally:
            if thread.is_alive():
                cancel_event.set()
            thread.join()

        if errors:
            error = errors[0]
            raise ChatUiError(
                f"生成失败（{type(error).__name__}: {error}）。"
                "如果显存不足，请降低上下文或关闭其他 GPU 程序。"
            )
        if not outputs:
            raise ChatUiError("Transformers 没有返回生成结果。")

        elapsed = time.perf_counter() - started_at
        generated = outputs[0]
        completion_token_ids = generated[0, prompt_length:].tolist()
        return GenerationResult(
            completion_tokens=len(completion_token_ids),
            elapsed_seconds=elapsed,
        )


def parse_on_off(value: str, command: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"on", "true", "1", "开"}:
        return True
    if normalized in {"off", "false", "0", "关"}:
        return False
    raise ChatUiError(f"用法：/{command} on|off")


class ChatApp:
    def __init__(
        self,
        backend: TransformersBackend,
        model_dir: Path,
        system_prompt: str,
        max_model_len: int,
        settings: ChatSettings,
        ui: TerminalStyle,
    ) -> None:
        self.backend = backend
        self.model_dir = model_dir
        self.system_prompt = system_prompt
        self.max_model_len = max_model_len
        self.settings = settings
        self.ui = ui
        self.history: list[dict[str, str]] = []

    def _temperature_label(self) -> str:
        if self.settings.temperature is None:
            return f"自动 {self.settings.effective_temperature():.2f}"
        return f"{self.settings.temperature:.2f}"

    def print_welcome(self) -> None:
        print(self.ui.paint("cyan", "Qwen3 本地对话 · Transformers"))
        print(f"模型：{self.model_dir}")
        print(
            "思考：{} | 显示思考：{} | 温度：{} | 最大输出：{} tokens".format(
                "开" if self.settings.enable_thinking else "关",
                "开" if self.settings.show_thinking else "关",
                self._temperature_label(),
                self.settings.max_tokens,
            )
        )
        print("输入 /help 查看命令，输入 /exit 退出。\n")

    def print_help(self) -> None:
        print(
            "\n".join(
                [
                    "/help                  显示命令",
                    "/clear 或 /new         清空多轮对话",
                    "/system                查看系统提示词",
                    "/system <文本>         设置系统提示词并清空对话",
                    "/system off            关闭系统提示词并清空对话",
                    "/think on|off          开启或关闭 Qwen3 思考模式",
                    "/showthink on|off      显示或隐藏 <think> 内容",
                    "/temp <数值>|auto      设置采样温度或恢复自动值",
                    "/tokens <数量>         设置每次最大生成 tokens",
                    "/status                查看当前配置",
                    "/exit 或 /quit         退出",
                    "以 // 开头可发送原始斜杠内容。",
                ]
            )
        )
        print()

    def print_status(self) -> None:
        print(
            "\n".join(
                [
                    f"模型快照：{self.model_dir}",
                    f"推理设备：{self.backend.device}",
                    f"模型精度：{self.backend.dtype}",
                    f"上下文轮数：{len(self.history) // 2}",
                    f"max_model_len：{self.max_model_len}",
                    f"思考模式：{'开' if self.settings.enable_thinking else '关'}",
                    f"显示思考：{'开' if self.settings.show_thinking else '关'}",
                    f"采样温度：{self._temperature_label()}",
                    f"top_p：{self.settings.effective_top_p():.2f}",
                    "top_k：20",
                    f"最大输出：{self.settings.max_tokens} tokens",
                ]
            )
        )
        print()

    def handle_command(self, raw_command: str) -> bool:
        command_line = raw_command.strip()[1:]
        command, _, argument = command_line.partition(" ")
        command = command.lower()
        argument = argument.strip()

        if command in {"exit", "quit", "q"}:
            return False
        if command == "help":
            self.print_help()
        elif command in {"clear", "new"}:
            self.history.clear()
            self.ui.info("已清空多轮对话。")
        elif command == "system":
            if not argument:
                print(self.system_prompt or "（未设置系统提示词）")
            else:
                self.system_prompt = (
                    "" if argument.lower() in {"off", "none"} else argument
                )
                self.history.clear()
                self.ui.info("系统提示词已更新，对话已清空。")
        elif command == "think":
            self.settings.enable_thinking = parse_on_off(argument, command)
            self.ui.info(
                f"下一条回答将{'开启' if self.settings.enable_thinking else '关闭'}"
                " Qwen3 思考模式。"
            )
        elif command in {"showthink", "show_thinking"}:
            self.settings.show_thinking = parse_on_off(argument, "showthink")
            self.ui.info(
                f"思考内容现在将{'显示' if self.settings.show_thinking else '隐藏'}。"
            )
        elif command in {"temp", "temperature"}:
            if argument.lower() == "auto":
                self.settings.temperature = None
                self.ui.info(
                    f"采样温度已恢复为自动值：{self._temperature_label()}。"
                )
            else:
                try:
                    temperature = float(argument)
                except ValueError as exc:
                    raise ChatUiError("用法：/temp <大于 0 的数值>|auto") from exc
                if temperature <= 0:
                    raise ChatUiError("采样温度必须大于 0。")
                self.settings.temperature = temperature
                self.ui.info(f"采样温度已设置为 {temperature:.2f}。")
        elif command == "tokens":
            try:
                max_tokens = int(argument)
            except ValueError as exc:
                raise ChatUiError("用法：/tokens <正整数>") from exc
            if not 1 <= max_tokens < self.max_model_len:
                raise ChatUiError(
                    f"最大输出必须位于 1 到 {self.max_model_len - 1} 之间。"
                )
            self.settings.max_tokens = max_tokens
            self.ui.info(f"最大输出已设置为 {max_tokens} tokens。")
        elif command == "status":
            self.print_status()
        else:
            raise ChatUiError(f"未知命令：/{command}。输入 /help 查看帮助。")
        return True

    def answer(self, user_input: str) -> None:
        self.history.append({"role": "user", "content": user_input})
        parser = StreamingThinkingParser()
        printer = StreamResponsePrinter(self.settings.show_thinking, self.ui)
        cancel_event = threading.Event()

        def on_delta(chunk: str) -> None:
            printer.handle(parser.feed(chunk))

        try:
            prompt_pack = prepare_prompt(
                history=self.history,
                system_prompt=self.system_prompt,
                tokenizer=self.backend.tokenizer,
                max_model_len=self.max_model_len,
                max_tokens=self.settings.max_tokens,
                enable_thinking=self.settings.enable_thinking,
            )
            if prompt_pack.dropped_messages:
                self.ui.warn(
                    f"上下文过长，已自动移除最早的 {prompt_pack.dropped_messages} "
                    "条消息。"
                )

            print(self.ui.paint("green", "助手 >"))
            result = self.backend.generate(
                prompt=prompt_pack.prompt,
                temperature=self.settings.effective_temperature(),
                top_p=self.settings.effective_top_p(),
                top_k=20,
                max_tokens=self.settings.max_tokens,
                on_delta=on_delta,
                cancel_event=cancel_event,
            )
            printer.handle(parser.finish())
            printer.finish()
        except GenerationCancelled:
            printer.handle(parser.finish())
            printer.finish()
            self.history.pop()
            self.ui.warn("已取消本次生成。")
            return
        except ChatUiError as exc:
            printer.handle(parser.finish())
            printer.finish()
            self.history.pop()
            self.ui.error(str(exc))
            return
        except KeyboardInterrupt:
            cancel_event.set()
            printer.handle(parser.finish())
            printer.finish()
            self.history.pop()
            self.ui.warn("已取消本次生成。")
            return

        raw_text = parser.raw_text.strip()
        if raw_text:
            self.history.append({"role": "assistant", "content": raw_text})
        else:
            self.history.pop()

        seconds = max(result.elapsed_seconds, 1e-9)
        rate = result.completion_tokens / seconds
        print(
            self.ui.paint(
                "dim",
                f"[{result.completion_tokens} completion tokens · "
                f"{seconds:.2f}s · {rate:.1f} tok/s]",
            )
        )
        print()

    def run(self) -> None:
        self.print_welcome()
        while True:
            try:
                user_input = input(self.ui.paint("bold", "你 > ")).strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print("\n已退出。")
                break

            if not user_input:
                continue
            if user_input.startswith("//"):
                user_input = user_input[1:]
            elif user_input.startswith("/"):
                try:
                    if not self.handle_command(user_input):
                        break
                except ChatUiError as exc:
                    self.ui.error(str(exc))
                continue
            self.answer(user_input)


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="在 Windows/Linux 上使用 Hugging Face Transformers 运行本地 Qwen3。"
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("QWEN_MODEL_PATH", DEFAULT_MODEL_PATH),
        help=f"模型目录或 ModelScope 缓存根目录（默认：{DEFAULT_MODEL_PATH}）",
    )
    parser.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT, help="系统提示词")
    parser.add_argument(
        "--max-tokens",
        type=positive_int,
        default=512,
        help="每次回答最多生成多少 tokens（默认：512）",
    )
    parser.add_argument(
        "--temperature",
        type=positive_float,
        default=None,
        help="采样温度；默认思考模式 0.6，非思考模式 0.7",
    )
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument(
        "--thinking",
        dest="enable_thinking",
        action="store_true",
        help="开启 Qwen3 思考模式",
    )
    thinking.add_argument(
        "--no-thinking",
        dest="enable_thinking",
        action="store_false",
        help="关闭 Qwen3 思考模式（默认）",
    )
    parser.set_defaults(enable_thinking=False)
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help="显示 <think> 思考内容",
    )
    parser.add_argument(
        "--max-model-len",
        type=positive_int,
        default=4096,
        help="输入加输出的上下文上限（默认：4096）",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="推理设备（默认：有 CUDA 时使用 cuda）",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
        help="模型精度；CUDA 自动使用 bfloat16/float16，CPU 使用 float32",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认：42）")
    parser.add_argument(
        "--prompt",
        help="只生成一次回答后退出，不进入交互界面",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="终端颜色模式（默认：auto）",
    )
    parser.add_argument("--debug", action="store_true", help="显示完整异常堆栈")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    use_color = should_use_color(args.color)
    if use_color:
        enable_windows_ansi()
    ui = TerminalStyle(use_color)

    try:
        if args.max_tokens >= args.max_model_len:
            raise ChatUiError("--max-tokens 必须小于 --max-model-len。")

        model_dir = resolve_model_directory(args.model)
        ui.info(f"模型快照：{model_dir}")
        ui.info("正在加载 tokenizer 和模型权重，请稍候……")

        settings = ChatSettings(
            enable_thinking=args.enable_thinking,
            show_thinking=args.show_thinking,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        backend = TransformersBackend(
            model_dir=model_dir,
            device_name=args.device,
            dtype_name=args.dtype,
            max_model_len=args.max_model_len,
            seed=args.seed,
            ui=ui,
        )
        app = ChatApp(
            backend=backend,
            model_dir=model_dir,
            system_prompt=args.system,
            max_model_len=args.max_model_len,
            settings=settings,
            ui=ui,
        )
        if args.prompt is not None:
            prompt = args.prompt.strip()
            if not prompt:
                raise ChatUiError("--prompt 不能为空。")
            app.answer(prompt)
        else:
            app.run()
        return 0
    except ChatUiError as exc:
        ui.error(str(exc))
        if args.debug and exc.__cause__ is not None:
            import traceback

            traceback.print_exception(exc.__cause__)
        return 2
    except KeyboardInterrupt:
        print("\n已退出。")
        return 130
    except BrokenPipeError:
        return 0
    except Exception as exc:
        ui.error(f"{type(exc).__name__}: {exc}")
        if args.debug:
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
