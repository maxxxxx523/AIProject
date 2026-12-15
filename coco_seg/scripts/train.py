#!/usr/bin/env python
"""用 COCO2017 训练 YOLO26s 目标检测模型。

用法::

    # 使用默认配置（configs/train.yaml + configs/coco2017-det.yaml）
    python scripts/train.py

    # 常用覆盖
    python scripts/train.py --epochs 50 --batch 16 --device 0
    python scripts/train.py --model yolo26s.yaml      # 不用预训练权重，从零训练
    python scripts/train.py --dry-run                 # 只检查配置和数据集，不训练

训练产物::

    runs/detect/coco2017_yolo26s/
    ├── weights/{best.pt,last.pt}
    ├── results.png / confusion_matrix.png / PR_curve.png ...
    └── train_args.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cocodet.dataset import dataset_stats, format_stats  # noqa: E402
from cocodet.model import DEFAULT_WEIGHTS, load_model  # noqa: E402
from cocodet.utils import dump_yaml, get_logger, load_yaml, seed_everything, strip_none  # noqa: E402

logger = get_logger("train")

# 与 configs/train.yaml 保持一致的默认值；CLI 与 YAML 都可以覆盖
DEFAULTS: dict[str, Any] = {
    "model": DEFAULT_WEIGHTS,
    "data": "configs/coco2017-det.yaml",
    "epochs": 50,
    "imgsz": 640,
    "batch": 16,
    "workers": 8,
    "project": "runs/detect",
    "name": "coco2017_yolo26s",
    "patience": 30,
    "optimizer": "auto",
    "lr0": 0.01,
    "lrf": 0.01,
    "cos_lr": True,
    "mosaic": 1.0,
    "mixup": 0.0,
    "close_mosaic": 10,
    "amp": True,
    "cache": False,
    "seed": 0,
    "deterministic": True,
    "plots": True,
    "save_period": -1,
    "exist_ok": False,
    "resume": False,
    "device": None,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="训练 YOLO26s 目标检测模型（COCO2017）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="configs/train.yaml", help="训练超参 YAML")
    parser.add_argument("--model", default=None, help=".pt 预训练权重或 .yaml 结构文件")
    parser.add_argument("--data", default=None, help="数据集 YAML")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None, help="总 batch（多卡会自动平分）")
    parser.add_argument("--device", default=None, help="如 0 / 0,1 / cpu，默认自动选择")
    parser.add_argument("--workers", type=int, default=None, help="DataLoader 进程数")
    parser.add_argument("--project", default=None, help="runs 输出目录")
    parser.add_argument("--name", default=None, help="实验名")
    parser.add_argument("--patience", type=int, default=None, help="早停轮数")
    parser.add_argument("--lr0", type=float, default=None, help="初始学习率")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cache", action="store_true", default=None, help="把图片缓存到内存/磁盘加速")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="混合精度")
    parser.add_argument("--resume", action="store_true", default=None, help="从 last.pt 继续训练")
    parser.add_argument("--exist-ok", action="store_true", default=None, help="允许复用已存在的 run 目录")
    parser.add_argument("--dry-run", action="store_true", help="只打印最终配置并检查数据集")
    return parser.parse_args(argv)


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    """DEFAULTS <- config YAML <- CLI，优先级从低到高。"""
    cfg = dict(DEFAULTS)
    config_path = Path(args.config)
    if config_path.is_file():
        cfg.update(load_yaml(config_path))
        logger.info("已加载训练配置: %s", config_path)
    elif args.config != "configs/train.yaml":
        logger.warning("找不到配置文件 %s，使用默认参数", config_path)

    overrides = {
        key: value
        for key, value in vars(args).items()
        if key not in {"config", "dry_run"} and value is not None
    }
    cfg.update(overrides)
    return cfg


def check_dataset(data_path: Path) -> bool:
    """打印数据集规模；返回是否可以直接训练。"""
    if not data_path.is_file():
        logger.error("数据集 YAML 不存在: %s（先运行 scripts/prepare_dataset.py）", data_path)
        return False
    data_cfg = load_yaml(data_path)
    root = Path(str(data_cfg.get("path", "")))
    if not root.is_dir():
        logger.error("数据集 YAML 中的 path 不存在: %s", root)
        return False

    splits = []
    for key in ("train", "val"):
        rel = data_cfg.get(key)
        if isinstance(rel, str):
            splits.append(Path(rel).name)
    logger.info("数据集根目录: %s", root)
    logger.info("\n%s", format_stats(dataset_stats(root, sorted(set(splits)))))
    if not (root / "labels").is_dir():
        logger.warning(
            "未找到 %s：训练时会把它当成“所有图片都没有目标”，请先运行 "
            "scripts/prepare_dataset.py 生成 YOLO 标签。", root / "labels",
        )
    return True


def build_train_args(cfg: dict[str, Any], data_path: Path) -> dict[str, Any]:
    """把配置字典翻译成 Ultralytics 的 train 参数。"""
    required = {
        "data": data_path.resolve().as_posix(),
        "epochs": int(cfg["epochs"]),
        "imgsz": int(cfg["imgsz"]),
        "batch": int(cfg["batch"]),
        "workers": int(cfg["workers"]),
        # project 用绝对路径：Ultralytics 会把 *相对* project 放到 runs/<task>/ 下，
        # 那样默认的 runs/detect 会变成 runs/detect/runs/detect
        "project": Path(str(cfg["project"])).expanduser().resolve().as_posix(),
        "name": str(cfg["name"]),
        "patience": int(cfg["patience"]),
        "seed": int(cfg["seed"]),
        "deterministic": bool(cfg["deterministic"]),
        "plots": bool(cfg["plots"]),
    }
    optional = {
        "device": cfg.get("device"),
        "optimizer": cfg.get("optimizer"),
        "lr0": cfg.get("lr0"),
        "lrf": cfg.get("lrf"),
        "cos_lr": cfg.get("cos_lr"),
        "mosaic": cfg.get("mosaic"),
        "mixup": cfg.get("mixup"),
        "close_mosaic": cfg.get("close_mosaic"),
        "amp": cfg.get("amp"),
        "cache": cfg.get("cache"),
        "save_period": cfg.get("save_period"),
        "exist_ok": cfg.get("exist_ok"),
        "resume": cfg.get("resume"),
    }
    required.update(strip_none(optional))
    return required


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = resolve_config(args)

    data_path = Path(str(cfg["data"]))
    if not check_dataset(data_path):
        return 2

    train_args = build_train_args(cfg, data_path)
    logger.info("=" * 60)
    logger.info("模型: %s", cfg["model"])
    for key, value in train_args.items():
        logger.info("  %-14s %s", key, value)
    logger.info("=" * 60)

    if args.dry_run:
        logger.info("dry-run 结束，未启动训练。")
        return 0

    seed_everything(int(cfg["seed"]))
    model = load_model(str(cfg["model"]), task="detect")
    logger.info("开始训练 ...")
    results = model.train(**train_args)

    trainer = getattr(model, "trainer", None)
    best = getattr(trainer, "best", None)
    if best is not None:
        logger.info("最佳权重: %s", best)
    metrics = getattr(results, "results_dict", None)
    if metrics:
        logger.info("最终验证指标:")
        for key, value in metrics.items():
            logger.info("  %-22s %.5f", key, float(value))

    # 把本次实际使用的参数存到 run 目录，方便复现
    save_dir = getattr(trainer, "save_dir", None)
    if save_dir is not None:
        dump_yaml(cfg, Path(save_dir) / "train_args.yaml", header="# 本次训练参数")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
