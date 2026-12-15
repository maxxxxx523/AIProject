#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLO26 + Transformer 语义分割模型推理脚本。

支持图片 / 图片目录 / 视频 / 摄像头 / 通配符，输出：
  1. 彩色叠加的可视化结果（``--save``，实时流默认关闭）；
  2. 单通道类别索引掩码 PNG（``--save-mask``，可直接用于后续分析）；
  3. 每张图各类别的像素占比统计。

摄像头 / 网络流属于「无限流」，必须用 ``stream=True`` 逐帧推理，否则
Ultralytics 会把整段流先攒成 list 再返回——摄像头永远不会结束，于是脚本
看起来就是"卡住、没有画面、也不产出文件"。本脚本对实时源自动开启
``stream`` 与 ``--show`` 窗口。

用法::

    # 单张图片
    python predict.py --weights runs/semantic/yolo26semtr_voc/weights/best.pt --source test.jpg

    # 整个验证集目录
    python predict.py --source datasets/VOC2012_seg/images/val --name voc_val_pred

    # 视频 / 摄像头（摄像头默认弹窗预览，按 q 退出；默认不录像）
    python predict.py --source demo.mp4
    python predict.py --source 0
    python predict.py --source 0 --save            # 摄像头同时录像

    # 摄像头不开窗，只做统计
    python predict.py --source 0 --no-show

    # 不保存可视化、只打印统计
    python predict.py --source test.jpg --no-save
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hybrid import YOLO26Seg  # noqa: E402

DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "semantic" / "yolo26semtr_voc" / "weights" / "best.pt"

# 无限 / 实时数据源：摄像头序号、网络流、屏幕捕获、.streams 列表
LIVE_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://", "tcp://", "udp://")


def is_live_source(source: str) -> bool:
    """判断 ``source`` 是否为不会自行结束的实时源（摄像头 / 网络流 / 屏幕）。"""
    s = str(source).strip()
    if not s:
        return False
    if s.isdigit():  # 摄像头序号：0 / 1 / 2 ...
        return True
    low = s.lower()
    if low == "screen" or low.startswith(LIVE_PREFIXES) or low.endswith(".streams"):
        return True
    return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="YOLO26 + Transformer 语义分割推理",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="训练好的权重 .pt")
    p.add_argument("--source", required=True, help="图片/目录/视频/摄像头(0)/通配符")
    p.add_argument("--imgsz", type=int, default=512, help="推理分辨率")
    p.add_argument("--device", default="0", help="设备，如 0 / cpu")
    p.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="保存彩色叠加可视化结果；默认图片/视频开启、摄像头等实时流关闭（避免一直录像占满磁盘）",
    )
    p.add_argument(
        "--save-mask",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="保存类别索引掩码 png；默认图片/目录开启、实时流关闭",
    )
    p.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="弹窗显示；默认摄像头/实时流开启、图片/视频文件关闭",
    )
    p.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="流式推理；默认摄像头/实时流开启（无限源不开启会一直卡住）",
    )
    p.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "semantic"), help="输出根目录")
    p.add_argument("--name", default="predict", help="本次输出子目录")
    p.add_argument("--line-width", type=int, default=1, help="可视化线宽（图例边框）")
    p.add_argument("--min-ratio", type=float, default=0.005, help="打印统计时忽略像素占比低于该值的类别")
    p.add_argument("--stats-every", type=int, default=30, help="实时流模式下每 N 帧打印一次统计")
    return p.parse_args(argv)


def save_class_mask(result, save_dir: Path, frame: int | None = None) -> Path:
    """把 (H, W) 的类别索引掩码保存为单通道 png（255 表示忽略/背景外）。

    Args:
        result: 单帧推理结果。
        save_dir: 本次运行的输出目录。
        frame: 实时流的帧序号；给出时文件名追加序号，避免每帧互相覆盖。
    """
    mask = result.semantic_mask.data
    if hasattr(mask, "cpu"):
        mask = mask.cpu().numpy()
    stem = Path(str(result.path)).stem or "frame"
    name = f"{stem}_{frame:05d}.png" if frame is not None else f"{stem}.png"
    out = save_dir / "masks" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)).save(out)
    return out


def format_stats(result, min_ratio: float, top: int = 6) -> str:
    """把单帧的类别像素占比格式化成一行文本。"""
    items = [it for it in result.summary() if it["pixel_ratio"] >= min_ratio]
    items.sort(key=lambda x: x["pixel_ratio"], reverse=True)
    return ", ".join(f"{it['name']}={it['pixel_ratio']:.1%}" for it in items[:top])


def run_batch(
    results: list,
    args: argparse.Namespace,
    save: bool,
    save_mask: bool,
    save_dir: Path | None,
) -> int:
    """图片 / 目录 / 视频文件：一次性拿到全部结果后逐张统计。"""
    if not results:
        print("[WARN] 没有可处理的数据（检查 --source 路径或通配符）")
        return 1

    for r in results:
        print(f"  {Path(str(r.path)).name}: {format_stats(r, args.min_ratio)}")
        if save_mask and save_dir is not None:
            save_class_mask(r, save_dir)

    if save and save_dir is not None:
        print(f"[done] 可视化结果: {save_dir.resolve()}")
    if save_mask and save_dir is not None:
        print(f"[done] 类别掩码  : {(save_dir / 'masks').resolve()}")
    return 0


def run_stream(
    model: YOLO26Seg,
    results,
    args: argparse.Namespace,
    save: bool,
    save_mask: bool,
    save_dir: Path | None,
    t0: float,
) -> int:
    """摄像头 / 网络流：逐帧推理，边推理边弹窗、边统计。"""
    frames = 0
    ratio_sum: dict[str, float] = {}
    ratio_cnt = 0
    try:
        for r in results:
            frames += 1
            for it in r.summary():
                ratio_sum[it["name"]] = ratio_sum.get(it["name"], 0.0) + it["pixel_ratio"]
            ratio_cnt += 1

            if save_mask and save_dir is not None:
                save_class_mask(r, save_dir, frame=frames)

            if args.stats_every > 0 and frames % args.stats_every == 0:
                fps = frames / max(time.perf_counter() - t0, 1e-6)
                print(f"  [stream] {frames} 帧  {fps:.1f} FPS  {format_stats(r, args.min_ratio, top=4)}")

    except KeyboardInterrupt:
        print("\n[info] 已手动停止实时推理")
    finally:
        # 主动关闭生成器，并保证 --save 的视频被正常收尾（否则 avi 可能无法播放）
        close = getattr(results, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - 关闭失败不应掩盖主流程
                pass
        predictor = getattr(model, "predictor", None)
        for writer in getattr(predictor, "vid_writer", {}).values():
            try:
                writer.release()
            except Exception:  # noqa: BLE001
                pass

    elapsed = time.perf_counter() - t0
    if frames == 0:
        print("[WARN] 实时源没有读到任何帧（摄像头被占用 / 权限被拒 / 设备被禁用？）")
        return 1

    print(f"\n[done] 实时流共处理 {frames} 帧，耗时 {elapsed:.2f}s"
          f"（{frames / max(elapsed, 1e-6):.1f} FPS）")
    if ratio_cnt:
        items = [(n, v / ratio_cnt) for n, v in ratio_sum.items() if v / ratio_cnt >= args.min_ratio]
        items.sort(key=lambda x: x[1], reverse=True)
        if items:
            print("  平均像素占比: " + ", ".join(f"{n}={v:.1%}" for n, v in items[:6]))
    if save_dir is not None:
        if save:
            print(f"[done] 录像结果  : {save_dir.resolve()}")
        if save_mask:
            print(f"[done] 类别掩码  : {(save_dir / 'masks').resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = (PROJECT_ROOT / weights).resolve()
    if not weights.exists():
        print(f"[ERROR] 找不到权重文件 {weights}")
        print("        请先训练：python train.py")
        return 1

    live = is_live_source(args.source)
    stream = live if args.stream is None else args.stream
    show = live if args.show is None else args.show
    save = (not live) if args.save is None else args.save
    save_mask = (not live) if args.save_mask is None else args.save_mask

    print(f"[info] 权重   : {weights}")
    print(f"[info] 数据源 : {args.source}")
    print(f"[info] 分辨率 : imgsz={args.imgsz} device={args.device}")
    print(f"[info] 模式   : {'实时流' if live else '文件'}  "
          f"stream={stream} show={show} save={save} save_mask={save_mask}")
    if live:
        print("[info] 实时源：按 q 关闭窗口，或在终端按 Ctrl+C 结束")

    model = YOLO26Seg(str(weights))
    t0 = time.perf_counter()

    try:
        # stream=True 时返回生成器，真正的数据源打开发生在首次迭代时，
        # 所以 ConnectionError（摄像头打不开）也可能在后面抛出，下面统一兜住。
        results = model.predict(
            source=args.source,
            imgsz=args.imgsz,
            device=args.device,
            save=save,
            show=show,
            line_width=args.line_width,
            project=args.project,
            name=args.name,
            stream=stream,  # 实时源必须 True，否则会在 list() 里永远等下去
            verbose=False,
        )

        predictor = getattr(model, "predictor", None)
        save_dir = getattr(predictor, "save_dir", None)
        save_dir = Path(save_dir) if save_dir is not None else None

        if stream:
            return run_stream(model, results, args, save, save_mask, save_dir, t0)

        results = list(results)
        elapsed = time.perf_counter() - t0
        print(f"\n[done] 处理 {len(results)} 张图，耗时 {elapsed:.2f}s"
              f"（{elapsed / max(len(results), 1) * 1000:.1f} ms/张）")
        if save_dir is None and results and getattr(results[0], "save_dir", None):
            save_dir = Path(results[0].save_dir)
        return run_batch(results, args, save, save_mask, save_dir)

    except ConnectionError as e:
        print(f"\n[ERROR] 打不开数据源：{e}")
        print("        摄像头排查：python scripts/check_camera.py 0")
        print("        常见原因：被其他程序占用 / Windows 相机权限关闭 / 笔记本 Fn 快捷键或物理遮挡 / 驱动异常")
        return 2
    except KeyboardInterrupt:
        print("\n[info] 已取消")
        return 130


if __name__ == "__main__":
    sys.exit(main())
