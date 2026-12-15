from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from send_chat import (
    SendChatError,
    build_payload,
    build_parser,
    load_export,
    stream_chat,
)


class SendChatPayloadTests(unittest.TestCase):
    def write_export(self, value: object) -> Path:
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".json",
            dir=Path.cwd(),
            delete=False,
        )
        try:
            json.dump(value, handle, ensure_ascii=False)
        finally:
            handle.close()
        path = Path(handle.name)
        self.addCleanup(path.unlink, missing_ok=True)
        return path

    def test_exports_messages_and_optional_title_prompt(self) -> None:
        path = self.write_export(
            {
                "title": "试分析此电路的功能",
                "exportedAt": "2026-12-15T04:18:10.642Z",
                "model": "Qwen3.5-9B",
                "messages": [
                    {"role": "assistant", "content": "请提供电路描述。"},
                    {"role": "user", "content": "你好"},
                ],
            }
        )
        metadata, messages = load_export(path)
        args = build_parser().parse_args(
            [str(path), "--use-title", "--max-tokens", "64"]
        )
        payload = build_payload(args, metadata, messages)

        self.assertEqual(payload["messages"], messages)
        self.assertNotIn("model", payload)
        self.assertEqual(
            payload["options"]["system_prompt"],
            "试分析此电路的功能",
        )
        self.assertEqual(payload["options"]["max_tokens"], 64)

    def test_rejects_export_that_does_not_end_with_user_message(self) -> None:
        path = self.write_export(
            {
                "messages": [
                    {"role": "user", "content": "你好"},
                    {"role": "assistant", "content": "你好！"},
                ]
            }
        )
        with self.assertRaisesRegex(SendChatError, "最后一条消息必须是 user"):
            load_export(path)


class SendChatStreamTests(unittest.TestCase):
    def test_streams_ndjson_answer_and_summary(self) -> None:
        events = [
            {"type": "start", "dropped_messages": 0},
            {"type": "thinking", "text": "先分析。"},
            {"type": "delta", "text": "最终"},
            {"type": "delta", "text": "回答。"},
            {
                "type": "done",
                "completion_tokens": 8,
                "elapsed_seconds": 0.5,
                "tokens_per_second": 16.0,
            },
        ]
        body = "".join(
            json.dumps(event, ensure_ascii=False) + "\n" for event in events
        ).encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                self.send_response(200)
                self.send_header(
                    "Content-Type", "application/x-ndjson; charset=utf-8"
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                stream_chat(
                    payload={
                        "request_id": "test",
                        "messages": [{"role": "user", "content": "你好"}],
                    },
                    base_url=base_url,
                    timeout=5,
                    show_thinking=True,
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertEqual(stdout.getvalue(), "最终回答。\n")
        self.assertIn("[思考]\n先分析。\n[/思考]", stderr.getvalue())
        self.assertIn("[完成] 8 completion tokens", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
