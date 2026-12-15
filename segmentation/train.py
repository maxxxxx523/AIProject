#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLO26 + Transformer 语义分割模型训练脚本（PASCAL VOC2012）。

快速开始
--------
1. 解压并转换数据集（只需一次）::

       tar -xf VOCtrainval_11-May-2012.tar -C datasets
       python scripts/prepare_voc_seg.py

2. 训练::

       python train.py                                   # 默认配置，80 epochs
       python train.py --epochs 30 --batch 8              # 快速跑一版
       python train.py --scale s --name yolo26semtr_s     # 更大的模型
       python train.py --fraction 0.2 --epochs 3          # 冒烟测试

3. 续训（自动恢复优化器/EMA/epoch）::

       python train.py --resume runs/semantic/yolo26semtr_voc/weights/last.pt

训练产物（权重、mIoU 曲线、混淆矩阵、IoU 柱状图、验证集可视化）保存在
``runs/semantic/<name>/`` 下。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hybrid import YOLO26Seg  # noqa: E402

DEFAULT_CFG = PROJECT_ROOT / "configs" / "yolo26_sem_tr.yaml"
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "VOC2012_seg" / "data.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="训练 YOLO26 + Transformer 语义分割模型",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ---------------- 模型 ----------------
    p.add_argument("--cfg", default=str(DEFAULT_CFG), help="模型结构 YAML")
    p.add_argument("--scale", default="n", choices=list("nsmlx"), help="模型规模 n/s/m/l/x")
    p.add_argument(
        "--pretrained",
        default="yolo26n.pt",
        help="YOLO26 预训练权重（迁移主干/颈部卷积权重）；设为 none 则从头训练",
    )
    # ---------------- 数据 ----------------
    p.add_argument("--data", default=str(DEFAULT_DATA), help="语义分割数据集 YAML")
    p.add_argument("--imgsz", type=int, default=512, help="训练分辨率（VOC 常用 512）")
    p.add_argument("--epochs", type=int, default=80, help="训练轮数")
    p.add_argument("--batch", type=int, default=16, help="batch size（显存不足时减小）")
    p.add_argument("--workers", type=int, default=8, help="DataLoader 线程数（Windows 卡死时改成 0）")
    p.add_argument("--fraction", type=float, default=1.0, help="仅使用该比例的训练数据（调试用）")
    p.add_argument("--cache", action=argparse.BooleanOptionalAction, default=False, help="缓存图片到内存")
    # ---------------- 优化器 ----------------
    p.add_argument("--optimizer", default="AdamW", choices=["SGD", "Adam", "AdamW", "auto"], help="优化器")
    p.add_argument("--lr0", type=float, default=0.001, help="初始学习率")
    p.add_argument("--lrf", type=float, default=0.01, help="最终学习率 = lr0 * lrf")
    p.add_argument("--momentum", type=float, default=0.937, help="SGD 动量 / Adam beta1")
    p.add_argument("--weight-decay", type=float, default=0.0005, help="权重衰减")
    p.add_argument("--warmup-epochs", type=float, default=3.0, help="warmup 轮数")
    p.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=True, help="余弦学习率")
    p.add_argument(
        "--cls-pw",
        type=float,
        default=0.0,
        help="类别频率加权指数（0=关闭；VOC 类别不平衡时可用 0.5 增强稀有类）",
    )
    # ---------------- 训练策略 ----------------
    p.add_argument("--patience", type=int, default=30, help="早停耐心值（epoch）")
    p.add_argument("--close-mosaic", type=int, default=10, help="最后 N 轮关闭 mosaic 增强")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="混合精度训练")
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    p.add_argument("--device", default="0", help="设备，如 0 / 0,1 / cpu")
    # ---------------- 输出 ----------------
    p.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "semantic"), help="输出根目录")
    p.add_argument("--name", default="yolo26semtr_voc", help="本次实验名")
    p.add_argument("--exist-ok", action=argparse.BooleanOptionalAction, default=False, help="允许覆盖同名目录")
    p.add_argument("--resume", default="", help="从 last.pt 续训（传入权重路径）")
    p.add_argument("--save-period", type=int, default=-1, help="每 N 轮保存一次权重（-1 表示不额外保存）")
    return p.parse_args(argv)


def materialize_cfg(cfg: Path, scale: str, out_dir: Path) -> Path:
    """把基础结构文件复制成带 scale 的文件名。

    Ultralytics 会从文件名解析模型规模（``yolo26s_sem_tr.yaml`` -> scale='s'），
    这样同一个 ``configs/yolo26_sem_tr.yaml`` 就能生成 n/s/m/l/x 五种尺寸。
    """
    dst = out_dir / f"yolo26{scale}_sem_tr.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg, dst)
    return dst


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    data = Path(args.data)
    if not data.exists():
        print(f"[ERROR] 找不到数据集文件 {data}")
        print("        请先执行: python scripts/prepare_voc_seg.py --source VOC2012.tar.gz")
        print("        （--source 支持 .tar/.tar.gz/.tgz 压缩包或已解压目录，省略则自动查找）")
        return 1

    # ---------------- 续训 ----------------
    if args.resume:
        ckpt = Path(args.resume)
        if not ckpt.is_absolute():
            ckpt = (PROJECT_ROOT / ckpt).resolve()
        if not ckpt.exists():
            print(f"[ERROR] 找不到续训权重 {ckpt}")
            return 1
        print(f"[resume] 从 {ckpt} 继续训练")
        model = YOLO26Seg(str(ckpt))
        model.train(resume=True)
        print(f"\n[done] 最佳权重: {Path(model.trainer.best).resolve()}")
        return 0

    # ---------------- 从结构定义开始训练 ----------------
    cfg = Path(args.cfg)
    if not cfg.is_absolute():
        cfg = (PROJECT_ROOT / cfg).resolve()
    if not cfg.exists():
        print(f"[ERROR] 找不到模型结构文件 {cfg}")
        return 1
    cfg = materialize_cfg(cfg, args.scale, PROJECT_ROOT / "runs" / "cfg")

    pretrained = None if str(args.pretrained).lower() in {"none", "false", "0", ""} else args.pretrained

    print("=" * 70)
    print(f"任务     : 语义分割 (semantic)")
    print(f"模型结构 : {cfg}")
    print(f"模型规模 : {args.scale}")
    print(f"预训练   : {pretrained or '无（从头训练）'}")
    print(f"数据集   : {data}")
    print(
        f"训练配置 : epochs={args.epochs} batch={args.batch} imgsz={args.imgsz} "
        f"optimizer={args.optimizer} lr0={args.lr0} amp={args.amp}"
    )
    print("=" * 70)

    model = YOLO26Seg(str(cfg), verbose=True)
    model.train(
        data=str(data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        fraction=args.fraction,
        cache=args.cache,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        cos_lr=args.cos_lr,
        cls_pw=args.cls_pw,
        patience=args.patience,
        close_mosaic=args.close_mosaic,
        amp=args.amp,
        seed=args.seed,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        save_period=args.save_period,
        pretrained=pretrained,
        plots=True,
        val=True,
    )

    best = Path(model.trainer.best).resolve()
    metrics = float(model.trainer.metrics.get("metrics/mIoU", 0.0) or 0.0)
    print("\n" + "=" * 70)
    print(f"训练完成，最佳 mIoU: {metrics:.4f}")
    print(f"最佳权重: {best}")
    print(f"下一步：python val.py --weights \"{best}\"")
    print(f"        python predict.py --weights \"{best}\" --source <图片或目录>")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
