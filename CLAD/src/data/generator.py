"""Reproducible synthetic dataset generator for CLAD.

Follows the README dataset specification:
- ~65,300 transactions across 90 days starting 2026-06-01 (configurable scale for fast tests)
- 1,600 users: 1,500 genuine users + 100 synthetic identity accounts (20 rings of 5)
- ~2.5% overall fraud across APP, ATO, and SYNTHETIC_ID
- Hard negatives: travelling users, new phones, large legitimate purchases, shared family identifiers
- Chronological split: Train (day < 58), Validation (58 <= day <= 69), Test (day >= 70)
- Zero real-world PII; all hashes and identifiers are synthetically generated.
"""

from __future__ import annotations

import csv
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple


START_DATE = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
PAYMENT_TYPES = ("P2P", "MERCHANT", "BILL_PAY", "BANK_TRANSFER")

DATASET_COLUMNS = [
    "transaction_id",
    "user_id",
    "payee_id",
    "day_index",
    "timestamp_utc",
    "hour_of_day",
    "amount",
    "payment_type",
    # Identity attributes (used to construct bipartite graph, never raw model features)
    "phone_hash",
    "address_hash",
    "home_device_hash",
    "account_age_days",
    "identity_consistency_score",
    "identity_builder_score",
    # ATO session signals
    "is_new_device",
    "location_jump_km",
    "login_to_tx_sec",
    "failed_logins_24h",
    "recent_sim_change",
    "typing_drift_score",
    # APP communication metadata (no private message/call content)
    "unknown_call_active_or_recent",
    "unknown_sms_trigger",
    "screen_share_active",
    "chatbot_suspicion_score",
    # Labels (strictly excluded from model features; used only for training/evaluation)
    "is_synthetic_account",
    "is_fraud",
    "fraud_type",
    "split",
]


@dataclass
class UserProfile:
    user_id: str
    is_synthetic: bool
    ring_id: int
    phone_hash: str
    address_hash: str
    home_device_hash: str
    base_amount: float
    amount_sigma: float
    account_created_day: int
    identity_consistency: float
    identity_builder: float
    regular_payees: List[str]
    hard_negative_family: bool


def _lognormal(rng: random.Random, median: float, sigma: float) -> float:
    return max(50.0, round(rng.lognormvariate(math.log(max(median, 1.0)), sigma), 2))


def assign_chronological_split(day_index: int) -> str:
    if day_index < 58:
        return "train"
    if day_index <= 69:
        return "val"
    return "test"


def generate_synthetic_records(
    seed: int = 42,
    n_genuine_users: int = 1500,
    n_rings: int = 20,
    ring_size: int = 5,
    n_days: int = 90,
    avg_tx_per_user: float = 40.8,
) -> List[Dict[str, object]]:
    """Generate chronologically ordered synthetic transactions matching CLAD README specs.

    With defaults (1500 genuine + 20*5 synthetic = 1600 users, avg ~40.8 tx/user),
    this produces ~65,300 transactions across 90 days with ~2.5% fraud.
    """
    rng = random.Random(seed)
    n_synthetic = n_rings * ring_size

    # Pre-create shared family clusters for hard negatives (~6% of genuine users)
    family_phones = [f"ph_fam_{i:03d}" for i in range(max(1, n_genuine_users // 40))]
    family_addrs = [f"addr_fam_{i:03d}" for i in range(max(1, n_genuine_users // 35))]

    users: List[UserProfile] = []
    # Genuine users
    for u_idx in range(n_genuine_users):
        is_family = rng.random() < 0.06
        phone = (
            rng.choice(family_phones)
            if is_family and rng.random() < 0.7
            else f"ph_gen_{u_idx:04d}"
        )
        addr = (
            rng.choice(family_addrs)
            if is_family
            else f"addr_gen_{u_idx:04d}"
        )
        dev = (
            f"dev_fam_{u_idx // 2:04d}"
            if is_family and rng.random() < 0.4
            else f"dev_gen_{u_idx:04d}"
        )
        base_amt = rng.uniform(350.0, 4200.0)
        regular_payees = [f"pay_gen_{rng.randint(0, max(50, n_genuine_users // 2)):04d}" for _ in range(rng.randint(3, 8))]
        users.append(
            UserProfile(
                user_id=f"usr_{u_idx:04d}",
                is_synthetic=False,
                ring_id=-1,
                phone_hash=phone,
                address_hash=addr,
                home_device_hash=dev,
                base_amount=base_amt,
                amount_sigma=rng.uniform(0.35, 0.75),
                account_created_day=-rng.randint(60, 720),
                identity_consistency=round(rng.uniform(0.82, 0.99), 4),
                identity_builder=round(rng.uniform(0.02, 0.25), 4),
                regular_payees=regular_payees,
                hard_negative_family=is_family,
            )
        )

    # Synthetic identity rings (20 rings of 5 = 100 accounts)
    # Rings share combinations of phone, address, and device hashes and target shared mule payees.
    ring_mule_payees: Dict[int, List[str]] = {}
    for r in range(n_rings):
        ring_phone_a = f"ph_ring_{r:02d}_a"
        ring_phone_b = f"ph_ring_{r:02d}_b"
        ring_addr = f"addr_ring_{r:02d}"
        ring_dev_a = f"dev_ring_{r:02d}_a"
        ring_dev_b = f"dev_ring_{r:02d}_b"
        ring_mule_payees[r] = [f"pay_mule_{r:02d}_{k}" for k in range(3)]
        ring_created_base = -rng.randint(5, 45)
        for m in range(ring_size):
            u_idx = n_genuine_users + r * ring_size + m
            users.append(
                UserProfile(
                    user_id=f"usr_{u_idx:04d}",
                    is_synthetic=True,
                    ring_id=r,
                    phone_hash=ring_phone_a if m < 3 else ring_phone_b,
                    address_hash=ring_addr,
                    home_device_hash=ring_dev_a if m % 2 == 0 else ring_dev_b,
                    base_amount=rng.uniform(600.0, 2200.0),
                    amount_sigma=0.45,
                    account_created_day=ring_created_base + m,
                    identity_consistency=round(rng.uniform(0.28, 0.68), 4),
                    identity_builder=round(rng.uniform(0.62, 0.96), 4),
                    regular_payees=[f"pay_gen_{rng.randint(0, 120):04d}" for _ in range(3)],
                    hard_negative_family=False,
                )
            )

    # Determine ATO compromise events on genuine users (one short burst window per compromised user)
    ato_windows: Dict[str, Tuple[int, int]] = {}
    for u in users:
        if not u.is_synthetic and rng.random() < 0.085:
            start_day = rng.randint(6, n_days - 2)
            ato_windows[u.user_id] = (start_day, rng.randint(1, 2))

    # Determine bust-out windows for synthetic rings (concentrated across train/val/test)
    ring_bustout_days: Dict[int, int] = {}
    for r in range(n_rings):
        # Spread bust-outs so train, val, and test all contain synthetic rings,
        # while keeping some rings exclusively busting out in val/test to test unseen periods.
        if r < 10:
            ring_bustout_days[r] = rng.randint(25, 55)
        elif r < 14:
            ring_bustout_days[r] = rng.randint(58, 68)
        else:
            ring_bustout_days[r] = rng.randint(71, n_days - 2)

    raw_events: List[Dict[str, object]] = []

    for u in users:
        # Target ~40-41 transactions per user across 90 days
        n_tx = max(8, int(rng.gauss(avg_tx_per_user, 9.0)))
        days = sorted(rng.randint(0, n_days - 1) for _ in range(n_tx))

        # Add burst transactions if user has an ATO window
        if u.user_id in ato_windows:
            ato_day, ato_span = ato_windows[u.user_id]
            burst_count = rng.randint(3, 5)
            for _ in range(burst_count):
                days.append(min(n_days - 1, ato_day + rng.randint(0, ato_span - 1)))

        # Add bust-out transactions if synthetic ring reaches bust-out day
        if u.is_synthetic:
            b_day = ring_bustout_days[u.ring_id]
            for _ in range(rng.randint(3, 6)):
                days.append(min(n_days - 1, b_day + rng.randint(0, 2)))

        days.sort()

        for d in days:
            # Determine fraud regime for this transaction
            is_ato = False
            is_app = False
            is_synth_bustout = False

            if u.user_id in ato_windows:
                a_start, a_span = ato_windows[u.user_id]
                if a_start <= d < a_start + a_span and rng.random() < 0.72:
                    is_ato = True

            if u.is_synthetic:
                b_day = ring_bustout_days[u.ring_id]
                if b_day <= d <= b_day + 2 and rng.random() < 0.75:
                    is_synth_bustout = True

            # APP scams hit genuine users independently (~0.9% of genuine transactions)
            if not u.is_synthetic and not is_ato and d >= 5 and rng.random() < 0.0095:
                is_app = True

            # Determine timing & payment type
            if is_ato or is_app:
                hour = rng.choice([0, 1, 2, 3, 4, 22, 23]) if rng.random() < 0.65 else rng.randint(8, 21)
            else:
                hour = rng.choices(
                    population=list(range(24)),
                    weights=[1, 1, 1, 1, 1, 2, 4, 6, 8, 10, 11, 11, 10, 10, 10, 10, 10, 11, 11, 10, 8, 6, 3, 2],
                    k=1,
                )[0]
            minute = rng.randint(0, 59)
            second = rng.randint(0, 59)
            ts = START_DATE + timedelta(days=d, hours=hour, minutes=minute, seconds=second)

            # Hard negatives for genuine non-fraud transactions
            is_travel = (not u.is_synthetic and not is_ato and not is_app and rng.random() < 0.015)
            is_new_phone_legit = (not u.is_synthetic and not is_ato and not is_app and rng.random() < 0.018)
            is_large_legit = (not u.is_synthetic and not is_ato and not is_app and rng.random() < 0.020)

            if is_app:
                fraud_type = "APP"
                is_fraud = 1
                amount = round(u.base_amount * rng.uniform(3.5, 11.0), 2)
                payee_id = f"pay_scam_{rng.randint(0, 250):04d}"
                payment_type = rng.choice(["P2P", "BANK_TRANSFER"])
                is_new_device = 0
                location_jump_km = round(rng.uniform(0.0, 8.0), 2)
                login_to_tx_sec = round(rng.uniform(45.0, 240.0), 1)
                failed_logins = 0
                recent_sim_change = 0
                typing_drift = round(rng.uniform(0.05, 0.28), 3)
                unknown_call = 1 if rng.random() < 0.82 else 0
                unknown_sms = 1 if rng.random() < 0.68 else 0
                screen_share = 1 if rng.random() < 0.58 else 0
                # Simulated/consent chatbot catch signal (~80% high suspicion on APP)
                chatbot_score = (
                    round(rng.uniform(0.68, 0.98), 3)
                    if rng.random() < 0.82
                    else round(rng.uniform(0.25, 0.55), 3)
                )

            elif is_ato:
                fraud_type = "ATO"
                is_fraud = 1
                amount = round(u.base_amount * rng.uniform(2.8, 9.5), 2)
                payee_id = f"pay_ato_{rng.randint(0, 180):04d}"
                payment_type = rng.choice(["P2P", "BANK_TRANSFER"])
                is_new_device = 1 if rng.random() < 0.88 else 0
                location_jump_km = round(rng.uniform(180.0, 2400.0), 1) if rng.random() < 0.82 else round(rng.uniform(10.0, 80.0), 1)
                login_to_tx_sec = round(rng.uniform(4.0, 28.0), 1)
                failed_logins = rng.randint(2, 7) if rng.random() < 0.78 else rng.randint(0, 1)
                recent_sim_change = 1 if rng.random() < 0.48 else 0
                typing_drift = round(rng.uniform(0.58, 0.96), 3)
                unknown_call = 0
                unknown_sms = 1 if recent_sim_change and rng.random() < 0.4 else 0
                screen_share = 0
                chatbot_score = 0.0

            elif is_synth_bustout:
                fraud_type = "SYNTHETIC_ID"
                is_fraud = 1
                amount = round(u.base_amount * rng.uniform(3.0, 8.5), 2)
                payee_id = rng.choice(ring_mule_payees[u.ring_id])
                payment_type = "BANK_TRANSFER"
                is_new_device = 1 if rng.random() < 0.35 else 0
                location_jump_km = round(rng.uniform(0.0, 25.0), 1)
                login_to_tx_sec = round(rng.uniform(15.0, 90.0), 1)
                failed_logins = 0
                recent_sim_change = 0
                typing_drift = round(rng.uniform(0.10, 0.35), 3)
                unknown_call = 0
                unknown_sms = 0
                screen_share = 0
                chatbot_score = 0.0

            else:
                fraud_type = "NONE"
                is_fraud = 0
                if is_large_legit:
                    amount = round(u.base_amount * rng.uniform(3.2, 6.5), 2)
                else:
                    amount = _lognormal(rng, u.base_amount, u.amount_sigma)
                if rng.random() < 0.88:
                    payee_id = rng.choice(u.regular_payees)
                else:
                    payee_id = f"pay_merch_{rng.randint(0, 600):04d}"
                payment_type = rng.choice(PAYMENT_TYPES)
                is_new_device = 1 if is_new_phone_legit else (1 if rng.random() < 0.015 else 0)
                location_jump_km = (
                    round(rng.uniform(150.0, 1600.0), 1)
                    if is_travel
                    else round(rng.uniform(0.0, 12.0), 1)
                )
                login_to_tx_sec = round(rng.uniform(25.0, 320.0), 1)
                failed_logins = 1 if rng.random() < 0.04 else 0
                recent_sim_change = 1 if is_new_phone_legit and rng.random() < 0.15 else 0
                typing_drift = round(rng.uniform(0.02, 0.24), 3)
                unknown_call = 1 if rng.random() < 0.025 else 0
                unknown_sms = 1 if rng.random() < 0.030 else 0
                screen_share = 1 if rng.random() < 0.004 else 0
                chatbot_score = round(rng.uniform(0.0, 0.18), 3) if unknown_call and rng.random() < 0.3 else 0.0

            raw_events.append(
                {
                    "user_id": u.user_id,
                    "payee_id": payee_id,
                    "day_index": d,
                    "timestamp_utc": ts.isoformat(),
                    "_ts_sort": ts.timestamp(),
                    "hour_of_day": hour,
                    "amount": amount,
                    "payment_type": payment_type,
                    "phone_hash": u.phone_hash,
                    "address_hash": u.address_hash,
                    "home_device_hash": u.home_device_hash,
                    "account_age_days": max(1, d - u.account_created_day),
                    "identity_consistency_score": u.identity_consistency,
                    "identity_builder_score": u.identity_builder,
                    "is_new_device": is_new_device,
                    "location_jump_km": location_jump_km,
                    "login_to_tx_sec": login_to_tx_sec,
                    "failed_logins_24h": failed_logins,
                    "recent_sim_change": recent_sim_change,
                    "typing_drift_score": typing_drift,
                    "unknown_call_active_or_recent": unknown_call,
                    "unknown_sms_trigger": unknown_sms,
                    "screen_share_active": screen_share,
                    "chatbot_suspicion_score": chatbot_score,
                    "is_synthetic_account": 1 if u.is_synthetic else 0,
                    "is_fraud": is_fraud,
                    "fraud_type": fraud_type,
                    "split": assign_chronological_split(d),
                }
            )

    raw_events.sort(key=lambda r: r["_ts_sort"])  # strictly chronological
    for idx, row in enumerate(raw_events):
        row["transaction_id"] = f"tx_{idx + 1:06d}"
        row.pop("_ts_sort", None)

    return raw_events


def save_synthetic_csv(records: List[Dict[str, object]], output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DATASET_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k) for k in DATASET_COLUMNS})
    return out


def summarize_dataset(records: List[Dict[str, object]]) -> Dict[str, object]:
    total = len(records)
    fraud_counts: Dict[str, int] = {"APP": 0, "ATO": 0, "SYNTHETIC_ID": 0, "NONE": 0}
    split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_fraud: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    users = set()
    synth_users = set()

    for r in records:
        ft = str(r["fraud_type"])
        sp = str(r["split"])
        fraud_counts[ft] = fraud_counts.get(ft, 0) + 1
        split_counts[sp] = split_counts.get(sp, 0) + 1
        if int(r["is_fraud"]) == 1:
            split_fraud[sp] = split_fraud.get(sp, 0) + 1
        users.add(str(r["user_id"]))
        if int(r["is_synthetic_account"]) == 1:
            synth_users.add(str(r["user_id"]))

    total_fraud = sum(v for k, v in fraud_counts.items() if k != "NONE")
    return {
        "total_transactions": total,
        "total_users": len(users),
        "synthetic_accounts": len(synth_users),
        "total_fraud": total_fraud,
        "fraud_rate": round(total_fraud / max(1, total), 5),
        "fraud_by_type": fraud_counts,
        "split_counts": split_counts,
        "split_fraud": split_fraud,
    }


if __name__ == "__main__":
    import json

    out_file = os.environ.get("CLAD_DATA_PATH", "data/synthetic/clad_synthetic_transactions.csv")
    recs = generate_synthetic_records(seed=int(os.environ.get("CLAD_RANDOM_SEED", "42")))
    saved = save_synthetic_csv(recs, out_file)
    print(f"Generated {len(recs)} rows -> {saved}")
    print(json.dumps(summarize_dataset(recs), indent=2))
