"""通用小工具：日志、YAML/JSON 读写、目录创建等。"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import yaml

_LOG_FORMAT = "[%(asctime)s] %(levelname)s %(name)s: %(message)s"
_DATEFMT = "%H:%M:%S"


def get_logger(name: str = "cocodet", level: int = logging.INFO) -> logging.Logger:
    """创建（或复用）带统一格式的 logger，避免重复添加 handler。"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATEFMT))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取 YAML 文件，返回 dict；空文件返回空 dict。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 YAML 文件: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML 顶层必须是映射(dict): {path}")
    return data


def dump_yaml(data: Mapping[str, Any], path: str | Path, header: str | None = None) -> Path:
    """把 dict 写成 YAML（保留中文，不排序键），可选在文件顶部加注释头。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(
        dict(data),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    with path.open("w", encoding="utf-8") as f:
        if header:
            f.write(header.rstrip("\n") + "\n\n")
        f.write(body)
    return path


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj: Any, path: str | Path, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
    return path


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def strip_none(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """去掉值为 None 的键（用于把 CLI 未指定的参数交给 Ultralytics 默认值）。"""
    return {k: v for k, v in mapping.items() if v is not None}


def posix(path: str | Path) -> str:
    """转成 POSIX 风格字符串，写进 YAML 时在 Windows 上也不会被当成转义符。"""
    return Path(path).expanduser().resolve().as_posix()


def seed_everything(seed: int = 0) -> None:
    """固定 Python / NumPy 随机种子（Ultralytics 内部会固定 torch 的种子）。"""
    random.seed(seed)
    np.random.seed(seed)


def human_int(n: int | float) -> str:
    """把大数字格式化成 1,234,567 便于日志阅读。"""
    return f"{int(n):,}"


def iter_images(source: str | Path) -> list[Path]:
    """把 --source 解析成图片路径列表（支持单文件 / 目录 / glob 通配符）。"""
    source = Path(source).expanduser()
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in exts)

    pattern = str(source)
    matches: Iterable[Path]
    if source.is_absolute():
        matches = source.parent.glob(source.name)
    else:
        matches = Path().glob(pattern)
    files = [p for p in matches if p.is_file() and p.suffix.lower() in exts]
    if not files:
        raise FileNotFoundError(f"source 未匹配到任何图片: {source}")
    return sorted(files)
