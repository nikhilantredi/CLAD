"""Feature engineering for CLAD: causal transaction history, bipartite identity graph,
time-aware payee graph, 10-step LSTM sequences, and APP adapter.

All historical and payee features are computed strictly causally (past-only)
from chronologically sorted rows so no future information leaks into training or inference.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from datetime import datetime
from typing import Any, Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from src.contracts import TransactionContext

ODD_HOURS = {0, 1, 2, 3, 4, 5, 23}

APP_FEATURE_NAMES = [
    "amount_to_user_median",
    "is_new_payee",
    "is_odd_hour",
    "tx_count_24h",
    "unknown_call_active_or_recent",
    "unknown_sms_trigger",
    "screen_share_active",
    "chatbot_suspicion_score",
]

ATO_SESSION_FEATURE_NAMES = [
    "amount_to_user_median",
    "amount_zscore",
    "is_odd_hour",
    "time_since_last_tx_log",
    "tx_count_1h",
    "tx_count_24h",
    "is_new_payee",
    "is_new_device",
    "location_jump_log",
    "login_to_tx_log",
    "failed_logins_24h",
    "recent_sim_change",
    "typing_drift_score",
]

SYNTHETIC_FEATURE_NAMES = [
    "id_cluster_size",
    "shared_phone_accounts",
    "shared_address_accounts",
    "shared_device_accounts",
    "account_age_days",
    "identity_consistency_score",
    "identity_builder_score",
    "payee_prior_senders_count",
    "payee_same_cluster_senders_count",
    "payee_cluster_concentration",
    "amount_to_user_median",
    "tx_count_24h",
]

SEQUENCE_STEP_DIM = 5
SEQUENCE_LENGTH = 10


def is_odd_hour_flag(hour_of_day: int) -> int:
    return 1 if int(hour_of_day) in ODD_HOURS else 0


def build_identity_bipartite_graph(df: pd.DataFrame) -> Tuple[nx.Graph, Dict[str, Dict[str, int]]]:
    """Build a NetworkX bipartite graph linking users to phone, address, and home device hashes.

    Returns the graph and per-user cluster statistics without leaking labels.
    """
    g = nx.Graph()
    user_cols = df[["user_id", "phone_hash", "address_hash", "home_device_hash"]].drop_duplicates(
        subset=["user_id"]
    )

    phone_counts: Dict[str, int] = defaultdict(int)
    addr_counts: Dict[str, int] = defaultdict(int)
    dev_counts: Dict[str, int] = defaultdict(int)

    for row in user_cols.itertuples(index=False):
        u_node = f"u:{row.user_id}"
        p_node = f"p:{row.phone_hash}"
        a_node = f"a:{row.address_hash}"
        d_node = f"d:{row.home_device_hash}"
        g.add_node(u_node, bipartite="user")
        g.add_node(p_node, bipartite="phone")
        g.add_node(a_node, bipartite="address")
        g.add_node(d_node, bipartite="device")
        g.add_edge(u_node, p_node)
        g.add_edge(u_node, a_node)
        g.add_edge(u_node, d_node)
        phone_counts[row.phone_hash] += 1
        addr_counts[row.address_hash] += 1
        dev_counts[row.home_device_hash] += 1

    component_id_map: Dict[str, int] = {}
    component_user_size: Dict[int, int] = {}
    for cid, comp in enumerate(nx.connected_components(g)):
        u_members = [n for n in comp if n.startswith("u:")]
        component_user_size[cid] = len(u_members)
        for u_node in u_members:
            component_id_map[u_node[2:]] = cid

    user_stats: Dict[str, Dict[str, int]] = {}
    for row in user_cols.itertuples(index=False):
        cid = component_id_map[row.user_id]
        user_stats[row.user_id] = {
            "cluster_id": cid,
            "id_cluster_size": component_user_size[cid],
            "shared_phone_accounts": phone_counts[row.phone_hash],
            "shared_address_accounts": addr_counts[row.address_hash],
            "shared_device_accounts": dev_counts[row.home_device_hash],
        }
    return g, user_stats


def engineer_features_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Compute causal history, identity graph, time-aware payee graph, and 10-step LSTM sequences.

    Assumes df can be sorted by timestamp_utc. Does not touch is_fraud / fraud_type.
    Returns (enriched_df, sequences_array[N, 10, 5]).
    """
    work = df.copy()
    work["_ts"] = pd.to_datetime(work["timestamp_utc"], utc=True)
    work = work.sort_values("_ts").reset_index(drop=True)

    _, user_graph_stats = build_identity_bipartite_graph(work)

    user_amounts: Dict[str, List[float]] = defaultdict(list)
    user_timestamps: Dict[str, deque] = defaultdict(deque)
    user_last_ts: Dict[str, float] = {}
    user_payees: Dict[str, set] = defaultdict(set)
    user_seq_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=SEQUENCE_LENGTH))

    # Time-aware payee graph: payee_id -> set of prior sender user_ids
    payee_prior_senders: Dict[str, set] = defaultdict(set)

    n = len(work)
    sequences = np.zeros((n, SEQUENCE_LENGTH, SEQUENCE_STEP_DIM), dtype=np.float32)

    derived_cols: Dict[str, List[float]] = defaultdict(list)

    for idx, row in enumerate(work.itertuples(index=False)):
        uid = str(row.user_id)
        pid = str(row.payee_id)
        ts_sec = float(row._ts.timestamp())
        amt = float(row.amount)
        hour = int(row.hour_of_day)
        odd_hour = is_odd_hour_flag(hour)

        past_amts = user_amounts[uid]
        if len(past_amts) == 0:
            med_amt = max(amt, 1000.0)
            mean_amt = med_amt
            std_amt = max(med_amt * 0.4, 250.0)
        else:
            arr = np.asarray(past_amts, dtype=np.float64)
            med_amt = float(np.median(arr))
            mean_amt = float(np.mean(arr))
            std_amt = float(max(np.std(arr), 100.0))

        amt_ratio = min(amt / max(med_amt, 1.0), 50.0)
        amt_z = max(-5.0, min((amt - mean_amt) / max(std_amt, 1.0), 25.0))

        prev_ts = user_last_ts.get(uid)
        gap_sec = 86400.0 if prev_ts is None else max(1.0, ts_sec - prev_ts)

        ts_q = user_timestamps[uid]
        while ts_q and ts_sec - ts_q[0] > 86400.0:
            ts_q.popleft()
        tx_24h = len(ts_q)
        tx_1h = sum(1 for t in ts_q if ts_sec - t <= 3600.0)

        new_payee = 0 if pid in user_payees[uid] else 1

        # Identity graph lookup
        ustats = user_graph_stats[uid]
        cid = ustats["cluster_id"]

        # Time-aware payee graph lookup (strictly prior senders only)
        prior_senders = payee_prior_senders[pid]
        prior_count = len(prior_senders)
        same_cluster_count = sum(
            1 for s in prior_senders if user_graph_stats.get(s, {}).get("cluster_id") == cid
        )
        cluster_conc = float(same_cluster_count) / float(max(1, prior_count))

        # Sequence step vector (current step appended AFTER extracting window or included as current step)
        step_vec = [
            math.log1p(amt_ratio),
            math.log1p(gap_sec) / 12.0,
            float(new_payee),
            float(odd_hour),
            min(float(tx_1h) / 5.0, 2.0),
        ]
        seq_deque = user_seq_history[uid]
        seq_deque.append(step_vec)
        seq_list = list(seq_deque)
        pad_len = SEQUENCE_LENGTH - len(seq_list)
        if pad_len > 0:
            sequences[idx, pad_len:, :] = np.asarray(seq_list, dtype=np.float32)
        else:
            sequences[idx, :, :] = np.asarray(seq_list, dtype=np.float32)

        # Store derived features
        derived_cols["user_tx_count_past"].append(float(len(past_amts)))
        derived_cols["user_median_amount_past"].append(med_amt)
        derived_cols["amount_to_user_median"].append(amt_ratio)
        derived_cols["amount_zscore"].append(amt_z)
        derived_cols["is_odd_hour"].append(float(odd_hour))
        derived_cols["time_since_last_tx_sec"].append(gap_sec)
        derived_cols["time_since_last_tx_log"].append(math.log1p(gap_sec))
        derived_cols["tx_count_1h"].append(float(tx_1h))
        derived_cols["tx_count_24h"].append(float(tx_24h))
        derived_cols["is_new_payee"].append(float(new_payee))
        derived_cols["location_jump_log"].append(math.log1p(float(row.location_jump_km)))
        derived_cols["login_to_tx_log"].append(math.log1p(float(row.login_to_tx_sec)))
        derived_cols["id_cluster_size"].append(float(ustats["id_cluster_size"]))
        derived_cols["shared_phone_accounts"].append(float(ustats["shared_phone_accounts"]))
        derived_cols["shared_address_accounts"].append(float(ustats["shared_address_accounts"]))
        derived_cols["shared_device_accounts"].append(float(ustats["shared_device_accounts"]))
        derived_cols["payee_prior_senders_count"].append(float(prior_count))
        derived_cols["payee_same_cluster_senders_count"].append(float(same_cluster_count))
        derived_cols["payee_cluster_concentration"].append(cluster_conc)

        # Update causal state AFTER extracting features for this transaction
        user_amounts[uid].append(amt)
        ts_q.append(ts_sec)
        user_last_ts[uid] = ts_sec
        user_payees[uid].add(pid)
        payee_prior_senders[pid].add(uid)

    for col_name, values in derived_cols.items():
        work[col_name] = values

    work.drop(columns=["_ts"], inplace=True)
    return work, sequences


def context_to_feature_dict(tx: TransactionContext) -> Dict[str, float]:
    """Convert a single runtime TransactionContext into consistent model feature values."""
    med = max(float(tx.user_median_amount_past), 1.0)
    mean = max(float(tx.user_mean_amount_past), 1.0)
    std = max(float(tx.user_std_amount_past), 100.0)
    amt_ratio = min(float(tx.amount) / med, 50.0)
    amt_z = max(-5.0, min((float(tx.amount) - mean) / std, 25.0))
    odd = float(is_odd_hour_flag(tx.hour_of_day))
    gap_sec = max(1.0, float(tx.time_since_last_tx_sec))

    # Derive chatbot score from explicit consent answers if provided
    chatbot_score = float(tx.chatbot_suspicion_score)
    if tx.chatbot_answers is not None and tx.chatbot_answers.consented:
        ans = tx.chatbot_answers
        weights = (
            (ans.unexpected_call_or_message, 0.22),
            (ans.urgency_or_secrecy_pressure, 0.26),
            (ans.asked_for_screen_share_or_otp, 0.28),
            (ans.authority_or_support_impersonation, 0.16),
            (ans.unverified_payee_purpose, 0.08),
        )
        chatbot_score = min(1.0, round(sum(w for flag, w in weights if flag), 3))

    prior_senders = max(0, int(tx.payee_prior_senders_count))
    same_cluster = max(0, int(tx.payee_same_cluster_senders_count))
    cluster_conc = float(same_cluster) / float(max(1, prior_senders))

    return {
        "amount_to_user_median": amt_ratio,
        "amount_zscore": amt_z,
        "is_new_payee": float(tx.is_new_payee),
        "is_odd_hour": odd,
        "time_since_last_tx_sec": gap_sec,
        "time_since_last_tx_log": math.log1p(gap_sec),
        "tx_count_1h": float(max(tx.tx_count_1h, tx.tx_velocity_1h)),
        "tx_count_24h": float(tx.tx_count_24h),
        "unknown_call_active_or_recent": float(tx.unknown_call_active_or_recent),
        "unknown_sms_trigger": float(tx.unknown_sms_trigger),
        "screen_share_active": float(tx.screen_share_active),
        "chatbot_suspicion_score": chatbot_score,
        "is_new_device": float(tx.is_new_device),
        "location_jump_log": math.log1p(float(tx.location_jump_km)),
        "login_to_tx_log": math.log1p(float(tx.login_to_tx_sec)),
        "failed_logins_24h": float(tx.failed_logins_24h),
        "recent_sim_change": float(tx.recent_sim_change),
        "typing_drift_score": float(tx.typing_drift_score),
        "id_cluster_size": float(tx.id_cluster_size),
        "shared_phone_accounts": float(tx.shared_phone_accounts),
        "shared_address_accounts": float(tx.shared_address_accounts),
        "shared_device_accounts": float(tx.shared_device_accounts),
        "account_age_days": float(tx.account_age_days),
        "identity_consistency_score": float(tx.identity_consistency_score),
        "identity_builder_score": float(tx.identity_builder_score),
        "payee_prior_senders_count": float(prior_senders),
        "payee_same_cluster_senders_count": float(same_cluster),
        "payee_cluster_concentration": cluster_conc,
    }


def context_to_sequence(tx: TransactionContext) -> np.ndarray:
    """Build a (1, 10, 5) sequence tensor for a single runtime TransactionContext."""
    seq = np.zeros((1, SEQUENCE_LENGTH, SEQUENCE_STEP_DIM), dtype=np.float32)
    feat = context_to_feature_dict(tx)
    current_step = [
        math.log1p(feat["amount_to_user_median"]),
        feat["time_since_last_tx_log"] / 12.0,
        feat["is_new_payee"],
        feat["is_odd_hour"],
        min(feat["tx_count_1h"] / 5.0, 2.0),
    ]
    if tx.sequence_history:
        hist = [list(map(float, step[:SEQUENCE_STEP_DIM])) for step in tx.sequence_history[-(SEQUENCE_LENGTH - 1):]]
    else:
        hist = [[0.7, 0.8, 0.0, 0.0, 0.0] for _ in range(4)]
    combined = hist + [current_step]
    combined = combined[-SEQUENCE_LENGTH:]
    seq[0, SEQUENCE_LENGTH - len(combined):, :] = np.asarray(combined, dtype=np.float32)
    return seq
