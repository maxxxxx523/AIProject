from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from chat import (
    PromptPack,
    StreamingThinkingParser,
    is_model_directory,
    prepare_prompt,
    resolve_model_directory,
    windows_path_to_wsl,
)


class FakeTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str:
        del tokenize, add_generation_prompt, enable_thinking
        return "\n".join(message["content"] for message in messages)

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


class ChatUtilityTests(unittest.TestCase):
    def test_windows_path_to_wsl(self) -> None:
        self.assertEqual(
            windows_path_to_wsl(r"D:\modelscope_models\Qwen3-0.6B"),
            "/mnt/d/modelscope_models/Qwen3-0.6B",
        )

    def test_resolve_modelscope_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            snapshot = root / "snapshots" / "master"
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            (snapshot / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (snapshot / "model.safetensors").write_bytes(b"weights")

            self.assertTrue(is_model_directory(snapshot))
            self.assertEqual(resolve_model_directory(str(root)), snapshot.resolve())

    def test_prepare_prompt_drops_oldest_turn(self) -> None:
        history = [
            {"role": "user", "content": "0123456789"},
            {"role": "assistant", "content": "0123456789"},
            {"role": "user", "content": "new"},
        ]
        pack: PromptPack = prepare_prompt(
            history=history,
            system_prompt="",
            tokenizer=FakeTokenizer(),
            max_model_len=10,
            max_tokens=1,
            enable_thinking=False,
        )
        self.assertEqual(pack.dropped_messages, 2)
        self.assertEqual(pack.messages, [{"role": "user", "content": "new"}])

    def test_stream_parser_handles_tags_across_chunks(self) -> None:
        parser = StreamingThinkingParser()
        events: list[tuple[str, str]] = []
        for chunk in ("<thi", "nk>先分析。", "</thi", "nk>\n\n你好！"):
            events.extend(parser.feed(chunk))
        events.extend(parser.finish())

        thinking = "".join(text for kind, text in events if kind == "thinking")
        answer = "".join(text for kind, text in events if kind == "answer")
        self.assertEqual(thinking, "先分析。")
        self.assertEqual(answer, "你好！")
        self.assertIn("<think>", parser.raw_text)

    def test_stream_parser_handles_unfinished_thinking(self) -> None:
        parser = StreamingThinkingParser()
        events = parser.feed("<think>思考到一半")
        events.extend(parser.finish())

        self.assertEqual(events, [("thinking", "思考到一半")])

    def test_stream_parser_keeps_plain_answer(self) -> None:
        parser = StreamingThinkingParser()
        events = parser.feed("\n\n直接回答。")
        events.extend(parser.finish())

        self.assertEqual(events, [("answer", "直接回答。")])


if __name__ == "__main__":
    unittest.main()
