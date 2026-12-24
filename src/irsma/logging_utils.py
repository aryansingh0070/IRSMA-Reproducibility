"""Structured JSON + console experiment logger."""

import json
import logging
import os
from datetime import datetime, timezone


def setup_logger(log_dir: str, run_name: str = "irsma") -> tuple[logging.Logger, str]:
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{run_name}_{ts}.log")
    jsonl_path = os.path.join(log_dir, f"{run_name}_{ts}.jsonl")

    logger = logging.getLogger(f"{run_name}_{ts}")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger, jsonl_path


def log_event(jsonl_path: str, event: dict) -> None:
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **event}
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
