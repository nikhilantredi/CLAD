"""Zero-dependency standard-library verification tests for CLAD data generation & invariants.

Runnable in environments without third-party ML packages (e.g., standard Python 3.11).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CLAD_ROOT = Path(__file__).resolve().parents[1]
if str(CLAD_ROOT) not in sys.path:
    sys.path.insert(0, str(CLAD_ROOT))

from src.data.generator import generate_synthetic_records, summarize_dataset  # noqa: E402


class TestStdlibCLADData(unittest.TestCase):
    def test_deterministic_seed_and_chronological_splits(self) -> None:
        r1 = generate_synthetic_records(seed=42, n_genuine_users=150, n_rings=4, ring_size=5, n_days=90)
        r2 = generate_synthetic_records(seed=42, n_genuine_users=150, n_rings=4, ring_size=5, n_days=90)
        self.assertEqual(len(r1), len(r2))
        self.assertEqual(r1[0]["transaction_id"], r2[0]["transaction_id"])
        self.assertEqual(r1[-1]["amount"], r2[-1]["amount"])

        summary = summarize_dataset(r1)
        self.assertEqual(summary["total_users"], 170)
        self.assertEqual(summary["synthetic_accounts"], 20)
        self.assertGreater(summary["fraud_by_type"]["APP"], 0)
        self.assertGreater(summary["fraud_by_type"]["ATO"], 0)
        self.assertGreater(summary["fraud_by_type"]["SYNTHETIC_ID"], 0)

        prev_ts = ""
        for row in r1:
            self.assertGreaterEqual(str(row["timestamp_utc"]), prev_ts)
            prev_ts = str(row["timestamp_utc"])
            day = int(row["day_index"])
            if day < 58:
                self.assertEqual(row["split"], "train")
            elif day <= 69:
                self.assertEqual(row["split"], "val")
            else:
                self.assertEqual(row["split"], "test")


if __name__ == "__main__":
    unittest.main()
