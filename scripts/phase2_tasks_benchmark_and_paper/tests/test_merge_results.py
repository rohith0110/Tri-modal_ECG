"""Merging results into the R2 root must keep every cell's text and be repeatable.

    ./ecg_env/Scripts/python.exe scripts/phase2_tasks_benchmark_and_paper/tests/test_merge_results.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dgx_portability"))

from merge_acct2_results import merge_csv  # noqa: E402

HEADER = "arch_tier,head,metric,group_key,group_value,text_encoder,value"
# pandas' default float parser changes some of these last digits.
VALUES = [repr(1 / n) for n in range(3, 60)] + ["5e-324", "1.0", "0"]


def write(path: Path, tier: str, encoder: str, values: list[str]) -> Path:
    rows = [f"{tier},h,m,g,{i:03d},{encoder},{value}" for i, value in enumerate(values)]
    path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    return path


class MergeCsvTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        # The signal tier's text_encoder column is empty; the text tier's is not.
        self.root = write(self.folder / "root.csv", "text", "bert", VALUES)
        self.other = write(self.folder / "other.csv", "signal", "", VALUES)
        self.merged = self.folder / "merged.csv"

    def merge_once(self) -> None:
        merged, _ = merge_csv(self.root, self.other)
        merged.to_csv(self.merged, index=False)

    def test_every_row_keeps_its_exact_text(self) -> None:
        self.merge_once()
        before = (self.root.read_text(encoding="utf-8").splitlines()[1:]
                  + self.other.read_text(encoding="utf-8").splitlines()[1:])
        after = self.merged.read_text(encoding="utf-8").splitlines()[1:]
        self.assertEqual(sorted(before), sorted(after))

    def test_second_merge_adds_nothing(self) -> None:
        self.merge_once()
        again, added = merge_csv(self.merged, self.other)
        self.assertEqual(added, [])
        self.assertEqual(len(again), 2 * len(VALUES))

    def test_first_merge_without_a_root_file_is_repeatable(self) -> None:
        merged, _ = merge_csv(None, self.other)
        merged.to_csv(self.merged, index=False)
        self.assertEqual(merge_csv(self.merged, self.other)[1], [])

    def test_different_numbers_for_the_same_tier_still_stop_the_merge(self) -> None:
        clash = write(self.folder / "clash.csv", "text", "bert", ["0.5", *VALUES[1:]])
        with self.assertRaises(SystemExit):
            merge_csv(self.root, clash)


if __name__ == "__main__":
    unittest.main()
