from __future__ import annotations

import contextlib
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from chat import StreamingThinkingParser
from model_runtime import (
    GenerationOptions,
    GenerationResult,
    GenerationStart,
    LocalModelBackend,
    ModelDescriptor,
    ModelManager,
    choose_quantization,
    discover_models,
)
from web_server import ChatHTTPServer


def create_snapshot(root: Path, repository: str, config: dict) -> Path:
    snapshot = root / "models" / repository / "snapshots" / "master"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (snapshot / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (snapshot / "weights.safetensors").write_bytes(b"test")
    return snapshot


class FakeBackend:
    def __init__(
        self,
        descriptor: ModelDescriptor,
        **kwargs: object,
    ) -> None:
        del kwargs
        self.descriptor = descriptor
        self.closed = False

    def runtime_dict(self) -> dict[str, object]:
        return {
            "model_id": self.descriptor.id,
            "device": "CUDA · Test GPU",
            "dtype": "bfloat16",
            "quantization": "4-bit NF4",
            "max_model_len": 16384,
            "multimodal": self.descriptor.multimodal,
        }

    def close(self) -> None:
        self.closed = True

    def generate(
        self,
        history: object,
        images: object,
        options: object,
        cancel_event: threading.Event,
        on_delta: object,
        on_started: object = None,
    ) -> GenerationResult:
        del history, images, options, cancel_event
        assert callable(on_started)
        assert callable(on_delta)
        on_started(
            GenerationStart(
                prompt_tokens=12,
                dropped_messages=0,
                thinking_prefilled=True,
            )
        )
        on_delta("先检查问题。</think>\n\n这是 **最终回答**。")
        return GenerationResult(
            prompt_tokens=12,
            completion_tokens=8,
            elapsed_seconds=0.25,
            dropped_messages=0,
        )


class RuntimeDiscoveryTests(unittest.TestCase):
    def test_discovers_qwen3_5_multimodal_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            create_snapshot(
                root,
                "Qwen--Qwen3.5-9B",
                {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "vision_config": {"hidden_size": 1152},
                    "text_config": {
                        "max_position_embeddings": 262144,
                        "dtype": "bfloat16",
                    },
                },
            )
            models = discover_models([root])
            self.assertEqual(len(models), 1)
            model = models[0]
            self.assertEqual(model.name, "Qwen3.5-9B")
            self.assertEqual(model.id, "qwen3.5-9b")
            self.assertEqual(model.family, "qwen3.5")
            self.assertTrue(model.multimodal)
            self.assertEqual(model.context_length, 262144)
            self.assertEqual(model.size_bytes, 4)

    def test_auto_quantization_uses_weight_and_gpu_size(self) -> None:
        eight_gb = 8 * 1024**3
        nineteen_gb = 19 * 1024**3
        self.assertEqual(
            choose_quantization("auto", "cuda", nineteen_gb, eight_gb), "4bit"
        )
        self.assertEqual(
            choose_quantization("auto", "cuda", 2 * 1024**3, eight_gb), "none"
        )
        self.assertEqual(
            choose_quantization("auto", "cpu", nineteen_gb, eight_gb), "none"
        )
        self.assertEqual(
            choose_quantization("4bit", "cuda", 2 * 1024**3, eight_gb), "4bit"
        )


class NaturalStreamEndTests(unittest.TestCase):
    def test_natural_eos_before_generation_thread_exit_is_not_cancelled(
        self,
    ) -> None:
        class FakeStreamer:
            def __init__(self, *args: object, **kwargs: object) -> None:
                del args, kwargs

            def __iter__(self):
                yield "late "
                yield "answer"

        class FakeModel:
            generation_config = SimpleNamespace(eos_token_id=2)

            def generate(self, **kwargs: object) -> object:
                del kwargs
                time.sleep(0.05)
                return SimpleNamespace(shape=(1, 5))

        class DeferredEndBackend(LocalModelBackend):
            def __init__(self) -> None:
                self._closed = False
                self.descriptor = SimpleNamespace(id="fake", family="qwen3")
                self.torch = SimpleNamespace(
                    inference_mode=contextlib.nullcontext
                )
                self.input_device = object()
                self.TextIteratorStreamer = FakeStreamer
                self.StoppingCriteria = object
                self.StoppingCriteriaList = lambda values: values
                self.model = FakeModel()
                self.max_model_len = 4096
                self.tokenizer = SimpleNamespace(
                    pad_token_id=0,
                    eos_token_id=2,
                )

            def _prepare_inputs(
                self,
                history: object,
                images: object,
                enable_thinking: object,
                max_tokens: object,
            ) -> tuple[dict[str, object], int, int, bool]:
                del history, images, enable_thinking, max_tokens
                return {}, 3, 0, False

        chunks: list[str] = []
        result = DeferredEndBackend().generate(
            history=[],
            images=[],
            options=GenerationOptions(enable_thinking=False, max_tokens=16),
            cancel_event=threading.Event(),
            on_delta=chunks.append,
        )

        self.assertEqual(chunks, ["late ", "answer"])
        self.assertEqual(result.completion_tokens, 2)


class PrefilledThinkingTests(unittest.TestCase):
    def test_parser_handles_reasoning_prefilled_by_chat_template(self) -> None:
        parser = StreamingThinkingParser(start_in_thinking=True)
        events = parser.feed("先想第一步，再想")
        events.extend(parser.feed("第二步。</thi"))
        events.extend(parser.feed("nk>\n\n最终答案。"))
        events.extend(parser.finish())
        self.assertEqual(
            "".join(text for kind, text in events if kind == "thinking"),
            "先想第一步，再想第二步。",
        )
        self.assertEqual(
            "".join(text for kind, text in events if kind == "answer"),
            "最终答案。",
        )


class WebServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.descriptor = ModelDescriptor(
            id="qwen3.5-test",
            name="Qwen3.5 Test",
            path=Path("C:/fake/model"),
            family="qwen3.5",
            architecture="Qwen3_5ForConditionalGeneration",
            multimodal=True,
            context_length=262144,
            size_bytes=1024,
            native_dtype="bfloat16",
        )
        self.manager = ModelManager(
            [self.descriptor],
            initial_model_id=self.descriptor.id,
            backend_factory=FakeBackend,
        )
        self.manager.start()
        deadline = time.monotonic() + 3
        while self.manager.status()["state"] != "ready":
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        self.server = ChatHTTPServer(("127.0.0.1", 0), self.manager)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.manager.close()
        self.thread.join(timeout=2)

    def test_status_and_static_page(self) -> None:
        from urllib.request import urlopen

        with urlopen(f"{self.base_url}/api/status") as response:
            status = json.loads(response.read())
        self.assertEqual(status["state"], "ready")
        self.assertTrue(status["runtime"]["multimodal"])
        with urlopen(f"{self.base_url}/") as response:
            html = response.read().decode("utf-8")
        self.assertIn("Qwen Studio", html)
        self.assertIn("app.js", html)

    def test_chat_stream_separates_prefilled_thinking_and_answer(self) -> None:
        from urllib.request import Request, urlopen

        payload = {
            "request_id": "test-request",
            "model_id": self.descriptor.id,
            "messages": [{"role": "user", "content": "你好"}],
            "options": {
                "enable_thinking": True,
                "max_tokens": 128,
                "system_prompt": "",
            },
        }
        request = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            lines = response.read().decode("utf-8").splitlines()
        events = [json.loads(line) for line in lines if line]
        kinds = [event["type"] for event in events]
        self.assertEqual(kinds[0], "start")
        self.assertIn("thinking", kinds)
        self.assertIn("delta", kinds)
        self.assertEqual(kinds[-1], "done")
        thinking = "".join(
            event.get("text", "") for event in events if event["type"] == "thinking"
        )
        answer = "".join(
            event.get("text", "") for event in events if event["type"] == "delta"
        )
        self.assertEqual(thinking, "先检查问题。")
        self.assertIn("最终回答", answer)
        self.assertNotIn("</think>", answer)


if __name__ == "__main__":
    unittest.main()
