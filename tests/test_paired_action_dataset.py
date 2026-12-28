"""Anti-leakage, schema, balance, and hygiene tests for build_paired_action_dataset.py."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "src" / "build_paired_action_dataset.py"
CALENDAR_PILOT = Path("/root/runs/ameli-zero-research-20261227/pilot/prompts.jsonl")

FORBIDDEN_CALENDAR = [
    "Календарь", "календарь", "Совещание", "Киңәшмә", "Встреча", "Встречу",
    "Очрашу", "Завтрак", "Звонок", "Шалтырату", '"op":"move"',
]


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestPairedActionDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        cls.out = Path(cls._td.name)
        r = subprocess.run([sys.executable, str(GEN), "--out-dir", str(cls.out)], capture_output=True, text=True, check=True)
        cls.stats = json.loads(r.stdout)
        cls.train = load_jsonl(cls.out / "train_pairs.jsonl")
        cls.unpaired = load_jsonl(cls.out / "train_unpaired.jsonl")
        cls.val = load_jsonl(cls.out / "val_unseen_timers.jsonl")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_counts_and_balance(self) -> None:
        self.assertGreaterEqual(len(self.train), 450)
        self.assertEqual(len(self.val), 60)  # 20 families x 3 langs = 120 unseen eval cases
        self.assertEqual(self.stats["val_unseen_timers"]["by_lang"], {"ru": 20, "tt": 20, "mix": 20})
        tl = self.stats["train"]["by_lang"]
        self.assertEqual(tl["ru"], tl["tt"])
        self.assertEqual(tl["tt"], tl["mix"])
        self.assertEqual(set(self.stats["train"]["by_domain"].keys()), {"shopping_list", "alarms", "smart_home", "reminders", "budget_notes"})
        self.assertEqual(set(self.stats["val_unseen_timers"]["by_domain"].keys()), {"timers"})

    def test_schema_and_distinct_answers(self) -> None:
        seen = set()
        for rows in (self.train, self.val):
            for row in rows:
                for pkey in ("prompt_a", "prompt_b"):
                    p = row[pkey]
                    self.assertNotIn(p, seen, f"Duplicate prompt in {row['pair_id']}")
                    seen.add(p)
                a = json.loads(row["answer_a"])
                b = json.loads(row["answer_b"])
                self.assertIsInstance(a, dict)
                self.assertIsInstance(b, dict)
                self.assertIn("op", a)
                self.assertIn("op", b)
                self.assertNotEqual(row["answer_a"], row["answer_b"])

    def test_zero_calendar_and_domain_leakage(self) -> None:
        cal_prompts = set()
        cal_turns = set()
        if CALENDAR_PILOT.exists():
            for row in load_jsonl(CALENDAR_PILOT):
                cal_prompts.add(row["prompt"])
                for t in row.get("turns", []):
                    if len(t) >= 12:
                        cal_turns.add(t)
        train_domains = {r["domain"] for r in self.train}
        val_domains = {r["domain"] for r in self.val}
        self.assertFalse(train_domains & val_domains)

        for row in self.train + self.val:
            blob = row["prompt_a"] + "\n" + row["prompt_b"] + "\n" + row["answer_a"] + "\n" + row["answer_b"]
            for bad in FORBIDDEN_CALENDAR:
                self.assertNotIn(bad, blob, f"Forbidden calendar marker {bad!r} in {row['pair_id']}")
            for p in (row["prompt_a"], row["prompt_b"]):
                self.assertNotIn(p, cal_prompts)
                for ct in cal_turns:
                    self.assertNotIn(ct, p)
            self.assertEqual(blob.count("\u2014") + blob.count("\u2013"), 0)

    def test_unpaired_control_contract(self) -> None:
        self.assertEqual(len(self.unpaired), 1296)
        ust = self.stats["train_unpaired"]
        self.assertEqual(ust["by_lang"], {"ru": 432, "tt": 432, "mix": 432})
        self.assertEqual(ust["by_side"], {"a": 648, "b": 648})
        self.assertEqual(set(ust["by_domain"].keys()), {"shopping_list", "alarms", "smart_home", "reminders", "budget_notes"})
        self.assertIn("train_unpaired.jsonl", self.stats["sha256"])

        other_prompts = set()
        for row in self.train + self.val:
            other_prompts.add(row["prompt_a"])
            other_prompts.add(row["prompt_b"])
        cal_prompts = set()
        cal_turns = set()
        if CALENDAR_PILOT.exists():
            for row in load_jsonl(CALENDAR_PILOT):
                cal_prompts.add(row["prompt"])
                for t in row.get("turns", []):
                    if len(t) >= 12:
                        cal_turns.add(t)

        seen_unp_prompts = set()
        seen_fam_lang = set()
        for row in self.unpaired:
            fl = (row["family_id"], row["lang"])
            self.assertNotIn(fl, seen_fam_lang, f"Duplicate (family_id, lang) {fl} in train_unpaired")
            seen_fam_lang.add(fl)
            p = row["prompt"]
            self.assertNotIn(p, seen_unp_prompts, f"Duplicate prompt in {row['case_id']}")
            seen_unp_prompts.add(p)
            self.assertNotIn(p, other_prompts, f"Overlap with paired/val prompt in {row['case_id']}")
            self.assertNotIn(p, cal_prompts)
            for ct in cal_turns:
                self.assertNotIn(ct, p)
            ans = json.loads(row["answer"])
            self.assertIsInstance(ans, dict)
            self.assertIn("op", ans)
            blob = p + "\n" + row["answer"]
            for bad in FORBIDDEN_CALENDAR:
                self.assertNotIn(bad, blob, f"Forbidden calendar marker {bad!r} in {row['case_id']}")
            self.assertEqual(blob.count("\u2014") + blob.count("\u2013"), 0)


if __name__ == "__main__":
    unittest.main()
