"""A checkpoint torn by a power cut is detected, and atomic writes flush first (2026-11-26).

    python tests/test_checkpoint_recovery.py
"""
from __future__ import annotations

import importlib
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
bc = importlib.import_module("_dataset_lib.build_common")


def test_atomic_replace_moves_flushed_file() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path, final = Path(tmp) / "x.pt.tmp", Path(tmp) / "x.pt"
        torch.save({"epoch": 3}, tmp_path)
        bc.atomic_replace(tmp_path, final)
        assert not tmp_path.exists()
        assert torch.load(final, weights_only=False)["epoch"] == 3


def test_torn_checkpoint_raises_what_resume_catches() -> None:
    """`Trainer.try_resume` sets a file aside on RuntimeError/EOFError; a truncated
    zip (what the 10:11 cut left) must raise one of those, not something else."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint_last.pt"
        torch.save({"weights": torch.zeros(1000)}, path)
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 2])
        try:
            torch.load(path, weights_only=False)
        except (RuntimeError, EOFError):
            return
        raise AssertionError("a truncated checkpoint loaded without error")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} PASS")
