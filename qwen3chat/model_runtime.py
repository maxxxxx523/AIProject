"""Local Transformers model discovery and inference for the web UI.

The runtime keeps all model-specific decisions in one place.  Qwen3 models use
the text-only causal-LM classes, while Qwen3.5 snapshots use the multimodal
processor and conditional-generation class shipped with Transformers.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence


DEFAULT_DISCOVERY_ROOTS = (
    Path(r"D:\modelscope_models"),
    Path.cwd() / "models",
)


class RuntimeError_(RuntimeError):
    """An expected runtime error whose text is safe to show to the user."""


class GenerationCancelled(Exception):
    """A generation was stopped at the user's request."""


@dataclass(frozen=True)
class ModelDescriptor:
    id: str
    name: str
    path: Path
    family: str
    architecture: str
    multimodal: bool
    context_length: int
    size_bytes: int
    native_dtype: str

    def public_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["path"] = str(self.path)
        return value


@dataclass(frozen=True)
class GenerationOptions:
    enable_thinking: bool
    max_tokens: int
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None


@dataclass(frozen=True)
class GenerationStart:
    prompt_tokens: int
    dropped_messages: int
    thinking_prefilled: bool


@dataclass(frozen=True)
class GenerationResult:
    prompt_tokens: int
    completion_tokens: int
    elapsed_seconds: float
    dropped_messages: int

    @property
    def tokens_per_second(self) -> float:
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.completion_tokens / self.elapsed_seconds


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _is_snapshot(path: Path) -> bool:
    has_tokenizer = any(
        (path / name).is_file()
        for name in ("tokenizer_config.json", "tokenizer.json")
    )
    return (
        (path / "config.json").is_file()
        and has_tokenizer
        and any(path.glob("*.safetensors"))
    )


def _model_name(path: Path) -> str:
    parts = path.parts
    repository_name = path.name
    for index, part in enumerate(parts):
        if part.lower() == "snapshots" and index >= 1:
            repository_name = parts[index - 1]
            break
    if "--" in repository_name:
        repository_name = repository_name.split("--")[-1]
    return repository_name.replace("_", "-").strip("-") or "Local model"


def _model_id(name: str, path: Path) -> str:
    slug = re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")
    if not slug:
        slug = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    return slug


def _model_size(path: Path) -> int:
    index = _read_json(path / "model.safetensors.index.json")
    metadata = index.get("metadata")
    if isinstance(metadata, dict):
        total = metadata.get("total_size")
        if isinstance(total, int) and total > 0:
            return total
    return sum(
        item.stat().st_size
        for item in path.glob("*.safetensors")
        if item.is_file()
    )


def describe_model(path: Path) -> ModelDescriptor | None:
    path = path.resolve()
    if not _is_snapshot(path):
        return None
    config = _read_json(path / "config.json")
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = config
    model_type = str(config.get("model_type") or "unknown")
    architecture_values = config.get("architectures")
    architecture = (
        str(architecture_values[0])
        if isinstance(architecture_values, list) and architecture_values
        else model_type
    )
    multimodal = isinstance(config.get("vision_config"), dict) or (
        "ConditionalGeneration" in architecture
    )
    context_value = text_config.get(
        "max_position_embeddings",
        config.get("max_position_embeddings", 4096),
    )
    try:
        context_length = max(256, int(context_value))
    except (TypeError, ValueError):
        context_length = 4096
    native_dtype = str(
        text_config.get("dtype")
        or config.get("torch_dtype")
        or "float32"
    ).replace("torch.", "")
    name = _model_name(path)
    return ModelDescriptor(
        id=_model_id(name, path),
        name=name,
        path=path,
        family=model_type.replace("_", "."),
        architecture=architecture,
        multimodal=multimodal,
        context_length=context_length,
        size_bytes=_model_size(path),
        native_dtype=native_dtype,
    )


def discover_models(
    roots: Sequence[str | os.PathLike[str]] | None = None,
) -> list[ModelDescriptor]:
    """Find complete snapshots below model roots without network access."""

    configured = list(roots) if roots is not None else []
    if not configured:
        env_roots = os.environ.get("QWEN_MODEL_ROOTS", "")
        configured.extend(
            item for item in env_roots.split(os.pathsep) if item.strip()
        )
        configured.extend(DEFAULT_DISCOVERY_ROOTS)

    found: dict[str, ModelDescriptor] = {}
    seen_paths: set[Path] = set()
    for raw_root in configured:
        root = Path(raw_root).expanduser()
        if not root.is_absolute():
            root = Path.cwd() / root
        try:
            root = root.resolve()
        except OSError:
            continue
        if not root.exists():
            continue
        config_paths = (
            [root / "config.json"]
            if root.is_file()
            else list(root.rglob("config.json"))
        )
        for config_path in config_paths:
            snapshot = config_path.parent.resolve()
            if snapshot in seen_paths:
                continue
            descriptor = describe_model(snapshot)
            if descriptor is None:
                continue
            seen_paths.add(snapshot)
            base_id = descriptor.id
            suffix = 2
            while descriptor.id in found:
                descriptor = ModelDescriptor(
                    **{
                        **descriptor.public_dict(),
                        "path": descriptor.path,
                        "id": f"{base_id}-{suffix}",
                    }
                )
                suffix += 1
            found[descriptor.id] = descriptor

    def sort_key(item: ModelDescriptor) -> tuple[int, str]:
        family_priority = 0 if item.family.startswith("qwen3.5") else 1
        return family_priority, item.name.lower()

    return sorted(found.values(), key=sort_key)


def choose_quantization(
    requested: str,
    device: str,
    model_bytes: int,
    gpu_total_bytes: int | None,
) -> str:
    """Resolve auto quantization without importing PyTorch."""

    normalized = requested.lower()
    if normalized not in {"auto", "none", "4bit"}:
        raise ValueError(f"unknown quantization mode: {requested}")
    if normalized != "auto":
        return normalized
    if device != "cuda" or not gpu_total_bytes:
        return "none"
    # Weights, CUDA context, compute buffers, and an 8K-token cache need room.
    usable = int(gpu_total_bytes * 0.78)
    return "4bit" if model_bytes > usable else "none"


def _format_bytes(value: int) -> str:
    if value >= 1024**3:
        return f"{value / 1024**3:.1f} GB"
    return f"{value / 1024**2:.0f} MB"


def _apply_chat_template(
    tokenizer: object,
    messages: Sequence[dict[str, Any]],
    enable_thinking: bool,
    *,
    tokenize: bool,
    **extra: Any,
) -> Any:
    kwargs = {
        "tokenize": tokenize,
        "add_generation_prompt": True,
        **extra,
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


class LocalModelBackend:
    """One loaded text or multimodal Transformers model."""

    def __init__(
        self,
        descriptor: ModelDescriptor,
        *,
        device: str = "auto",
        dtype: str = "auto",
        quantization: str = "auto",
        max_model_len: int = 16384,
        seed: int = 42,
        log: Callable[[str], None] = lambda text: None,
    ) -> None:
        try:
            import torch
            import transformers
            from transformers import (
                AutoModelForCausalLM,
                AutoModelForImageTextToText,
                AutoProcessor,
                AutoTokenizer,
                StoppingCriteria,
                StoppingCriteriaList,
                TextIteratorStreamer,
            )
        except Exception as exc:
            raise RuntimeError_(
                "无法导入 PyTorch / Transformers。请先安装 requirements.txt 中的依赖。"
            ) from exc

        if device not in {"auto", "cuda", "cpu"}:
            raise RuntimeError_(f"不支持的运行设备：{device}")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError_("已指定 CUDA，但当前 PyTorch 检测不到可用显卡。")
        actual_device = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )
        gpu_total = (
            int(torch.cuda.get_device_properties(0).total_memory)
            if actual_device == "cuda"
            else None
        )
        try:
            quantization_mode = choose_quantization(
                quantization, actual_device, descriptor.size_bytes, gpu_total
            )
        except ValueError as exc:
            raise RuntimeError_(str(exc)) from exc
        if actual_device == "cpu" and quantization_mode == "4bit":
            raise RuntimeError_("4-bit 量化仅支持 CUDA 设备；CPU 模式请使用 --quantization none。")
        if (
            actual_device == "cuda"
            and quantization_mode == "none"
            and gpu_total is not None
            and descriptor.size_bytes > int(gpu_total * 0.86)
        ):
            raise RuntimeError_(
                f"{descriptor.name} 的权重为 {_format_bytes(descriptor.size_bytes)}，"
                f"超过当前显存 {_format_bytes(gpu_total)}。请使用 --quantization 4bit "
                "或通过 --device cpu 运行。"
            )
        if actual_device == "cpu" and quantization_mode == "4bit":
            quantization_mode = "none"

        if max_model_len < 256:
            raise RuntimeError_("max_model_len 不能小于 256。")
        if max_model_len > descriptor.context_length:
            raise RuntimeError_(
                f"max_model_len={max_model_len} 超过模型原生上限 "
                f"{descriptor.context_length}。"
            )

        if dtype not in {"auto", "bfloat16", "float16", "float32"}:
            raise RuntimeError_(f"不支持的数据精度：{dtype}")
        if dtype == "auto":
            if actual_device == "cuda":
                actual_dtype = (
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                )
            else:
                actual_dtype = torch.float32
        else:
            actual_dtype = getattr(torch, dtype)
        if (
            actual_device == "cpu"
            and actual_dtype in {torch.float16, torch.bfloat16}
        ):
            log("CPU 模式已将半精度切换为 float32。")
            actual_dtype = torch.float32

        quantization_config = None
        if quantization_mode == "4bit":
            try:
                import accelerate  # noqa: F401
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig
            except Exception as exc:
                raise RuntimeError_(
                    "4-bit 量化需要 bitsandbytes 与 accelerate。请执行："
                    "python -m pip install -r requirements.txt"
                ) from exc
            compute_dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
            actual_dtype = compute_dtype
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )

        self.torch = torch
        self.transformers = transformers
        self.descriptor = descriptor
        self.device_name = actual_device
        self.dtype = actual_dtype
        self.quantization_mode = quantization_mode
        self.max_model_len = max_model_len
        self.multimodal = descriptor.multimodal
        self.StoppingCriteria = StoppingCriteria
        self.StoppingCriteriaList = StoppingCriteriaList
        self.TextIteratorStreamer = TextIteratorStreamer
        self._closed = False
        torch.manual_seed(seed)
        if actual_device == "cuda":
            torch.cuda.manual_seed_all(seed)

        log(
            f"正在加载 {descriptor.name}：{actual_device.upper()}，"
            f"{quantization_mode if quantization_mode != 'none' else str(actual_dtype).replace('torch.', '')}"
        )
        try:
            self.processor = None
            if descriptor.multimodal:
                self.processor = AutoProcessor.from_pretrained(
                    str(descriptor.path),
                    local_files_only=True,
                )
                self.tokenizer = self.processor.tokenizer
                model_class = AutoModelForImageTextToText
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(descriptor.path),
                    local_files_only=True,
                    use_fast=True,
                )
                model_class = AutoModelForCausalLM
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            load_kwargs: dict[str, Any] = {
                "local_files_only": True,
                "low_cpu_mem_usage": True,
                "use_safetensors": True,
                # Optional Hub kernels can trigger remote-code trust checks and
                # require additional downloads. The bundled PyTorch path works
                # for local inference and 4-bit quantization without them.
                "use_kernels": False,
            }
            if quantization_config is not None:
                load_kwargs["quantization_config"] = quantization_config
                load_kwargs["device_map"] = {"": 0}
            else:
                load_kwargs["dtype"] = actual_dtype
            self.model = model_class.from_pretrained(
                str(descriptor.path),
                **load_kwargs,
            )
            if quantization_config is None:
                target_device = torch.device(
                    "cuda:0" if actual_device == "cuda" else "cpu"
                )
                self.model.to(target_device)
            self.model.eval()
        except Exception as exc:
            self.close()
            raise RuntimeError_(
                f"加载 {descriptor.name} 失败（{type(exc).__name__}: {exc}）。"
                "请检查模型文件是否完整、显卡驱动和可用显存。"
            ) from exc

        first_parameter = next(self.model.parameters(), None)
        self.input_device = (
            first_parameter.device
            if first_parameter is not None
            else torch.device("cpu")
        )
        if actual_device == "cuda":
            device_label = f"CUDA · {torch.cuda.get_device_name(0)}"
        else:
            device_label = "CPU"
        self.device_label = device_label
        log(
            f"{descriptor.name} 已就绪：{device_label}，"
            f"{self.quantization_label()}，上下文 {max_model_len:,} tokens。"
        )

    def quantization_label(self) -> str:
        if self.quantization_mode == "4bit":
            return "4-bit NF4"
        return str(self.dtype).replace("torch.", "")

    def runtime_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.descriptor.id,
            "device": self.device_label,
            "dtype": str(self.dtype).replace("torch.", ""),
            "quantization": self.quantization_label(),
            "max_model_len": self.max_model_len,
            "multimodal": self.multimodal,
        }

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        for attribute in ("model", "processor", "tokenizer"):
            if hasattr(self, attribute):
                try:
                    delattr(self, attribute)
                except AttributeError:
                    pass
        gc.collect()
        torch = getattr(self, "torch", None)
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass

    def _messages_with_images(
        self,
        history: Sequence[Mapping[str, Any]],
        images: Sequence[object],
    ) -> list[dict[str, Any]]:
        messages = [
            {"role": str(message["role"]), "content": str(message["content"])}
            for message in history
        ]
        if images:
            if not self.multimodal:
                raise RuntimeError_("当前模型仅支持文本，不能接收图片。")
            user_index = next(
                (
                    index
                    for index in range(len(messages) - 1, -1, -1)
                    if messages[index]["role"] == "user"
                ),
                None,
            )
            if user_index is None:
                raise RuntimeError_("图片消息中缺少用户文本。")
            text = messages[user_index]["content"]
            messages[user_index]["content"] = [
                *({"type": "image", "image": image} for image in images),
                {"type": "text", "text": text},
            ]
        return messages

    def _prepare_batch(
        self,
        messages: list[dict[str, Any]],
        enable_thinking: bool,
    ) -> dict[str, Any]:
        if self.processor is not None:
            batch = _apply_chat_template(
                self.processor,
                messages,
                enable_thinking,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            if not isinstance(batch, Mapping):
                raise RuntimeError_("多模态处理器没有返回张量字典。")
            return dict(batch)

        prompt = _apply_chat_template(
            self.tokenizer,
            messages,
            enable_thinking,
            tokenize=False,
        )
        return dict(
            self.tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )
        )

    def _prepare_inputs(
        self,
        history: Sequence[Mapping[str, Any]],
        images: Sequence[object],
        enable_thinking: bool,
        max_tokens: int,
    ) -> tuple[dict[str, Any], int, int, bool]:
        messages = self._messages_with_images(history, images)
        system_count = 1 if messages and messages[0]["role"] == "system" else 0
        dropped = 0
        while True:
            batch = self._prepare_batch(messages, enable_thinking)
            input_ids = batch.get("input_ids")
            if input_ids is None or getattr(input_ids, "ndim", 0) != 2:
                raise RuntimeError_("输入处理器没有返回有效的 input_ids。")
            prompt_tokens = int(input_ids.shape[1])
            if prompt_tokens + max_tokens <= self.max_model_len:
                tail_ids = input_ids[0, -8:]
                tail_text = self.tokenizer.decode(
                    tail_ids,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                thinking_prefilled = (
                    enable_thinking and tail_text.rstrip().endswith("<think>")
                )
                return batch, prompt_tokens, dropped, thinking_prefilled
            remaining = len(messages) - system_count
            if remaining <= 1:
                raise RuntimeError_(
                    f"输入已有 {prompt_tokens} tokens，加上预留输出 {max_tokens} "
                    f"后超过当前上下文 {self.max_model_len}。请缩短输入或减少输出长度。"
                )
            remove_count = min(2, remaining - 1)
            del messages[system_count : system_count + remove_count]
            dropped += remove_count

    def generate(
        self,
        history: Sequence[Mapping[str, Any]],
        images: Sequence[object],
        options: GenerationOptions,
        cancel_event: threading.Event,
        on_delta: Callable[[str], None],
        on_started: Callable[[GenerationStart], None] | None = None,
    ) -> GenerationResult:
        if self._closed:
            raise RuntimeError_("模型已经卸载。")
        if options.max_tokens < 1 or options.max_tokens >= self.max_model_len:
            raise RuntimeError_(
                f"最大输出必须位于 1 到 {self.max_model_len - 1} 之间。"
            )
        batch, prompt_tokens, dropped, thinking_prefilled = self._prepare_inputs(
            history,
            images,
            options.enable_thinking,
            options.max_tokens,
        )
        if cancel_event.is_set():
            raise GenerationCancelled
        if on_started is not None:
            on_started(
                GenerationStart(
                    prompt_tokens=prompt_tokens,
                    dropped_messages=dropped,
                    thinking_prefilled=thinking_prefilled,
                )
            )

        inputs = {
            name: value.to(self.input_device)
            for name, value in batch.items()
            if hasattr(value, "to")
        }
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

        if self.descriptor.family.startswith("qwen3.5"):
            default_temperature = 1.0 if options.enable_thinking else 0.7
            default_top_p = 0.95 if options.enable_thinking else 0.8
            default_top_k = 20
        else:
            default_temperature = 0.6 if options.enable_thinking else 0.7
            default_top_p = 0.95 if options.enable_thinking else 0.8
            default_top_k = 20
        temperature = (
            default_temperature
            if options.temperature is None
            else options.temperature
        )
        top_p = default_top_p if options.top_p is None else options.top_p
        top_k = default_top_k if options.top_k is None else options.top_k
        eos_token_id = getattr(
            self.model.generation_config,
            "eos_token_id",
            self.tokenizer.eos_token_id,
        )
        generation_kwargs: dict[str, Any] = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": options.max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": eos_token_id,
            "stopping_criteria": self.StoppingCriteriaList(
                [EventStoppingCriteria()]
            ),
            "use_cache": True,
        }
        if temperature > 0:
            generation_kwargs.update(
                {
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                }
            )

        outputs: list[Any] = []
        errors: list[BaseException] = []
        torch = self.torch

        def run_generation() -> None:
            try:
                with torch.inference_mode():
                    outputs.append(self.model.generate(**generation_kwargs))
            except BaseException as exc:
                errors.append(exc)
                streamer.end()

        thread = threading.Thread(
            target=run_generation,
            name=f"{self.descriptor.id}-generation",
            daemon=True,
        )
        started_at = time.perf_counter()
        thread.start()
        stream_completed = False
        try:
            for chunk in streamer:
                if chunk:
                    on_delta(chunk)
            stream_completed = True
        finally:
            # A natural EOS can close the streamer just before the generation
            # thread exits. Only signal cancellation when consuming the stream
            # itself ended unexpectedly.
            if not stream_completed and thread.is_alive():
                cancel_event.set()
            thread.join()

        if cancel_event.is_set() and not errors:
            raise GenerationCancelled
        if errors:
            error = errors[0]
            raise RuntimeError_(
                f"生成失败（{type(error).__name__}: {error}）。"
                "如果显存不足，请减少输出长度或关闭其他占用显卡的程序。"
            ) from error
        if not outputs:
            raise RuntimeError_("模型没有返回生成结果。")
        elapsed = time.perf_counter() - started_at
        completion = int(outputs[0].shape[1] - prompt_tokens)
        return GenerationResult(
            prompt_tokens=prompt_tokens,
            completion_tokens=max(0, completion),
            elapsed_seconds=elapsed,
            dropped_messages=dropped,
        )


class ModelManager:
    """Own the active backend and serialize swapping and generation."""

    def __init__(
        self,
        models: Sequence[ModelDescriptor],
        *,
        initial_model_id: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        quantization: str = "auto",
        max_model_len: int = 16384,
        seed: int = 42,
        backend_factory: Callable[..., Any] = LocalModelBackend,
        log: Callable[[str], None] = lambda text: None,
    ) -> None:
        if not models:
            raise ValueError("ModelManager requires at least one model")
        self.models = {model.id: model for model in models}
        self.initial_model_id = initial_model_id or models[0].id
        if self.initial_model_id not in self.models:
            self.initial_model_id = models[0].id
        self.device = device
        self.dtype = dtype
        self.quantization = quantization
        self.max_model_len = max_model_len
        self.seed = seed
        self.backend_factory = backend_factory
        self.log = log
        self._condition = threading.Condition()
        self._operation_lock = threading.RLock()
        self._selected_id = self.initial_model_id
        self._backend: Any | None = None
        self._loading = False
        self._error: str | None = None
        self._revision = 0
        self._worker: threading.Thread | None = None
        self._closed = False
        self._jobs: dict[str, threading.Event] = {}
        self._jobs_lock = threading.Lock()

    def start(self) -> None:
        self.select(self.initial_model_id, force=True)

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                while not self._loading and not self._closed:
                    self._condition.wait()
                if self._closed:
                    self._worker = None
                    return
                target_id = self._selected_id
                revision = self._revision
                old_backend = self._backend
                self._backend = None
            with self._operation_lock:
                if old_backend is not None:
                    try:
                        old_backend.close()
                    except Exception:
                        pass
                loaded_backend = None
                error_text = None
                try:
                    descriptor = self.models[target_id]
                    loaded_backend = self.backend_factory(
                        descriptor,
                        device=self.device,
                        dtype=self.dtype,
                        quantization=self.quantization,
                        max_model_len=min(
                            self.max_model_len, descriptor.context_length
                        ),
                        seed=self.seed,
                        log=self.log,
                    )
                except Exception as exc:
                    error_text = str(exc) or type(exc).__name__
                    self.log(f"模型加载失败：{error_text}")
                with self._condition:
                    still_wanted = (
                        not self._closed
                        and self._selected_id == target_id
                        and self._revision == revision
                    )
                    if self._closed:
                        self._loading = False
                    elif still_wanted:
                        if loaded_backend is not None:
                            self._backend = loaded_backend
                            self._error = None
                        else:
                            self._error = error_text or "模型加载失败"
                        self._loading = False
                        self._condition.notify_all()
                    else:
                        self._loading = True
                    self._condition.notify_all()
                if not still_wanted and loaded_backend is not None:
                    try:
                        loaded_backend.close()
                    except Exception:
                        pass
            with self._condition:
                if self._closed or not self._loading:
                    self._worker = None
                    return

    def select(self, model_id: str, *, force: bool = False) -> None:
        if model_id not in self.models:
            raise RuntimeError_(f"找不到模型：{model_id}")
        with self._condition:
            if (
                not force
                and model_id == self._selected_id
                and (self._loading or self._backend is not None)
            ):
                return
            self._selected_id = model_id
            self._revision += 1
            self._loading = True
            self._error = None
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="model-loader",
                    daemon=True,
                )
                self._worker.start()
            self._condition.notify_all()

    @contextlib.contextmanager
    def acquire_backend(self) -> Iterator[Any]:
        while True:
            with self._condition:
                while self._loading:
                    self._condition.wait()
                if self._error:
                    raise RuntimeError_(self._error)
                backend = self._backend
                if backend is None:
                    raise RuntimeError_("没有可用模型。")
            self._operation_lock.acquire()
            with self._condition:
                if (
                    backend is self._backend
                    and not self._loading
                    and self._selected_id == backend.descriptor.id
                ):
                    break
            self._operation_lock.release()
        try:
            yield backend
        finally:
            self._operation_lock.release()

    def register_job(self, request_id: str) -> threading.Event:
        event = threading.Event()
        with self._jobs_lock:
            previous = self._jobs.get(request_id)
            if previous is not None:
                previous.set()
            self._jobs[request_id] = event
        return event

    def remove_job(self, request_id: str, event: threading.Event) -> None:
        with self._jobs_lock:
            if self._jobs.get(request_id) is event:
                del self._jobs[request_id]

    def cancel(self, request_id: str) -> bool:
        with self._jobs_lock:
            event = self._jobs.get(request_id)
            if event is None:
                return False
            event.set()
            return True

    def status(self) -> dict[str, Any]:
        with self._condition:
            active = None
            if self._backend is not None:
                try:
                    active = self._backend.runtime_dict()
                except Exception:
                    active = None
            if self._loading:
                state = "loading"
            elif self._error:
                state = "error"
            else:
                state = "ready"
            return {
                "state": state,
                "selected_id": self._selected_id,
                "active_id": (
                    self._backend.descriptor.id
                    if self._backend is not None
                    else None
                ),
                "error": self._error,
                "runtime": active,
                "models": [model.public_dict() for model in self.models.values()],
            }

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._revision += 1
            self._loading = False
            backend = self._backend
            self._backend = None
            self._condition.notify_all()
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass
        with self._jobs_lock:
            for event in self._jobs.values():
                event.set()
