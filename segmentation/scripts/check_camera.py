# -*- coding: utf-8 -*-
"""摄像头自检脚本：逐后端尝试打开摄像头，打印可用性与首帧信息。

用法::

    python scripts/check_camera.py            # 检测 0~3 号摄像头
    python scripts/check_camera.py 1          # 只检测 1 号
    python scripts/check_camera.py 0 --preview  # 打开预览窗口，按 q 退出

用于排查 ``python predict.py --source 0`` 打不开摄像头时，究竟是
OpenCV / 后端 / 驱动的问题，还是脚本逻辑的问题。
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2


BACKENDS = [
    ("CAP_MSMF", cv2.CAP_MSMF),
    ("CAP_DSHOW", cv2.CAP_DSHOW),
    ("CAP_ANY", cv2.CAP_ANY),
]


def try_open(index: int, warmup: float = 1.0) -> tuple[bool, str]:
    """依次尝试各后端打开 ``index`` 号摄像头，返回 (是否成功, 说明)。"""
    for name, api in BACKENDS:
        cap = cv2.VideoCapture(index, api)
        ok, frame = False, None
        try:
            if cap.isOpened():
                deadline = time.perf_counter() + warmup
                while time.perf_counter() < deadline:
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        break
                    time.sleep(0.05)
        finally:
            cap.release()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            return True, f"backend={name} 首帧 {w}x{h}"
    return False, "所有后端均失败"


def preview(index: int, api_name: str) -> int:
    """打开预览窗口，按 q / Esc 退出。"""
    api = dict(BACKENDS)[api_name]
    cap = cv2.VideoCapture(index, api)
    if not cap.isOpened():
        print(f"[ERROR] 无法打开摄像头 {index}（{api_name}）")
        return 1
    print("[info] 预览中，按 q 或 Esc 退出 …")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] 读取帧失败")
                break
            cv2.putText(
                frame,
                f"camera {index} / {api_name}",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("camera check", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="摄像头自检")
    p.add_argument("index", nargs="?", type=int, default=None, help="摄像头序号，默认检测 0~3")
    p.add_argument("--preview", action="store_true", help="打开预览窗口确认画面")
    p.add_argument("--backend", default="CAP_DSHOW", choices=[n for n, _ in BACKENDS], help="预览使用后端")
    args = p.parse_args()

    print(f"[info] OpenCV {cv2.__version__} from {cv2.__file__}")
    backends = [b for b in cv2.videoio_registry.getCameraBackends()]
    print("[info] 编译进 OpenCV 的摄像头后端:",
          ", ".join(cv2.videoio_registry.getBackendName(b) for b in backends))

    indices = [args.index] if args.index is not None else [0, 1, 2, 3]
    found = []
    for i in indices:
        ok, msg = try_open(i)
        print(f"[{'OK ' if ok else 'FAIL'}] camera {i}: {msg}")
        if ok:
            found.append(i)

    if not found:
        print("\n[结论] 当前进程无法通过 OpenCV 打开任何摄像头，常见原因：")
        print("  1. 摄像头被其他程序占用（相机 App、Teams/Zoom、另一个 python 进程）")
        print("  2. Windows 设置 → 隐私和安全性 → 相机 → 允许桌面应用访问相机 = 关闭")
        print("  3. 笔记本摄像头被 Fn 快捷键 / 物理遮挡盖 / BIOS 关闭")
        print("  4. 驱动异常：设备管理器中出现感叹号")
        return 1

    print(f"\n[结论] 可用摄像头序号: {found}")
    if args.preview:
        return preview(found[0], args.backend)
    print(f"       可用：python predict.py --source {found[0]} --show")
    return 0


if __name__ == "__main__":
    sys.exit(main())
