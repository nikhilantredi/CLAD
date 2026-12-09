"""End-to-end training, calibration, ablation, and multi-seed evaluation pipeline for CLAD.

Usage:
    python -m evaluation.evaluate --seeds 42 43 44 --out evaluation/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.app_detection.detector import APPDetector
from src.ato_detection.detector import ATODetector
from src.data.generator import generate_synthetic_records, save_synthetic_csv
from src.decision_gate.gate import UnifiedDecisionGate
from src.features.engineering import engineer_features_dataframe
from src.synthetic_identity.detector import SyntheticIdentityDetector


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs <= bins[i + 1] if i == n_bins - 1 else probs < bins[i + 1])
        if mask.sum() == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(probs[mask].mean())
        ece += (mask.sum() / max(1, n)) * abs(acc - conf)
    return round(float(ece), 5)


def compute_classification_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> Dict[str, object]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp) / float(max(1, fp + tn))
    alert_rate = float(preds.mean())
    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4) if y_true.sum() > 0 else 0.0,
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "fpr": round(fpr, 5),
        "alert_rate": round(alert_rate, 5),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 5),
        "ece": expected_calibration_error(y_true, probs),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": round(float(threshold), 3),
    }


def run_single_seed(
    seed: int,
    models_root: Path,
    data_out_path: Path,
    save_artifacts: bool = False,
) -> Dict[str, object]:
    records = generate_synthetic_records(seed=seed)
    if save_artifacts:
        save_synthetic_csv(records, data_out_path)

    raw_df = pd.DataFrame(records)
    feat_df, seq_all = engineer_features_dataframe(raw_df)

    train_mask = (feat_df["split"] == "train").to_numpy()
    val_mask = (feat_df["split"] == "val").to_numpy()
    test_mask = (feat_df["split"] == "test").to_numpy()

    train_df = feat_df.loc[train_mask].reset_index(drop=True)
    val_df = feat_df.loc[val_mask].reset_index(drop=True)
    test_df = feat_df.loc[test_mask].reset_index(drop=True)

    train_seq, val_seq, test_seq = seq_all[train_mask], seq_all[val_mask], seq_all[test_mask]

    app_det = APPDetector(model_dir=models_root / "app")
    ato_det = ATODetector(model_dir=models_root / "ato")
    synth_det = SyntheticIdentityDetector(model_dir=models_root / "synthetic_identity")
    gate = UnifiedDecisionGate(model_dir=models_root / "unified")

    app_det.fit(train_df, val_df, seed=seed)
    ato_det.fit(train_df, train_seq, val_df, val_seq, seed=seed, epochs=6)
    synth_det.fit(train_df, val_df, seed=seed)

    val_app = app_det.predict_batch_scores(val_df)
    val_ato = ato_det.predict_batch_scores(val_df, val_seq)
    val_synth = synth_det.predict_batch_scores(val_df)
    val_stack_x = np.column_stack([val_app, val_ato, val_synth])
    y_val_any = val_df["is_fraud"].astype(int).to_numpy()
    stacker_info = gate.fit_stacker(val_stack_x, y_val_any, seed=seed)

    if save_artifacts:
        app_det.save()
        ato_det.save()
        synth_det.save()
        gate.save()

    # Test evaluation
    test_app = app_det.predict_batch_scores(test_df)
    test_ato = ato_det.predict_batch_scores(test_df, test_seq)
    test_synth = synth_det.predict_batch_scores(test_df)
    test_stack_x = np.column_stack([test_app, test_ato, test_synth])
    test_unified = gate.predict_batch_stacker(test_stack_x)
    test_rule_fallback = np.clip(
        np.maximum(0.36 * test_app + 0.34 * test_ato + 0.30 * test_synth, 0.75 * test_stack_x.max(axis=1)),
        0.0,
        1.0,
    )

    y_test_any = test_df["is_fraud"].astype(int).to_numpy()
    y_test_app = (test_df["fraud_type"] == "APP").astype(int).to_numpy()
    y_test_ato = (test_df["fraud_type"] == "ATO").astype(int).to_numpy()
    y_test_synth = (test_df["fraud_type"] == "SYNTHETIC_ID").astype(int).to_numpy()

    results = {
        "seed": seed,
        "test_rows": int(len(test_df)),
        "test_fraud_rate": round(float(y_test_any.mean()), 5),
        "modules": {
            "APP_on_APP": compute_classification_metrics(y_test_app, test_app, app_det.threshold),
            "ATO_on_ATO": compute_classification_metrics(y_test_ato, test_ato, ato_det.threshold),
            "SYNTHETIC_ID_on_SYNTHETIC_ID": compute_classification_metrics(
                y_test_synth, test_synth, synth_det.threshold
            ),
            "APP_on_ALL": compute_classification_metrics(y_test_any, test_app, app_det.threshold),
            "ATO_on_ALL": compute_classification_metrics(y_test_any, test_ato, ato_det.threshold),
            "SYNTHETIC_ID_on_ALL": compute_classification_metrics(
                y_test_any, test_synth, synth_det.threshold
            ),
        },
        "unified": {
            "logistic_stacker": compute_classification_metrics(
                y_test_any, test_unified, gate.warn_threshold
            ),
            "rule_fallback": compute_classification_metrics(
                y_test_any, test_rule_fallback, gate.warn_threshold
            ),
            "stacker_info": stacker_info,
        },
        "ablations": {
            "without_app": compute_classification_metrics(
                y_test_any,
                0.53 * test_ato + 0.47 * test_synth,
                gate.warn_threshold,
            ),
            "without_ato": compute_classification_metrics(
                y_test_any,
                0.55 * test_app + 0.45 * test_synth,
                gate.warn_threshold,
            ),
            "without_synthetic_id": compute_classification_metrics(
                y_test_any,
                0.52 * test_app + 0.48 * test_ato,
                gate.warn_threshold,
            ),
        },
    }

    # Chatbot sensitivity sweep on APP cases in test set
    sweep = []
    for catch_rate in (0.0, 0.3, 0.5, 0.7, 0.85, 1.0):
        rng = np.random.default_rng(seed)
        mod_df = test_df.copy()
        app_idx = mod_df["fraud_type"] == "APP"
        mod_df.loc[app_idx, "chatbot_suspicion_score"] = np.where(
            rng.random(int(app_idx.sum())) < catch_rate,
            0.85,
            0.0,
        )
        probs_sweep = app_det.predict_batch_scores(mod_df)
        sweep.append(
            {
                "chatbot_catch_rate": catch_rate,
                "app_pr_auc": round(float(average_precision_score(y_test_app, probs_sweep)), 4),
                "app_recall": round(
                    float(recall_score(y_test_app, (probs_sweep >= app_det.threshold).astype(int), zero_division=0)),
                    4,
                ),
            }
        )
    results["chatbot_sensitivity_sweep"] = sweep
    return results


def plot_pr_curves_if_possible(out_dir: Path, y_true: np.ndarray, curves: Dict[str, np.ndarray]) -> None:
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 5.0))
        for label, scores in curves.items():
            prec, rec, _ = precision_recall_curve(y_true, scores)
            ap = average_precision_score(y_true, scores)
            ax.plot(rec, prec, label=f"{label} (PR-AUC={ap:.3f})", linewidth=2.0)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("CLAD Test Precision-Recall Curves")
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "clad_pr_curves.png", dpi=150)
        plt.close(fig)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate CLAD modules across multiple seeds.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--data-path", type=Path, default=Path("data/synthetic/clad_synthetic_transactions.csv"))
    parser.add_argument("--out", type=Path, default=Path("evaluation/results"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    seed_reports: List[Dict[str, object]] = []
    for idx, seed in enumerate(args.seeds):
        rep = run_single_seed(
            seed=seed,
            models_root=args.models_dir,
            data_out_path=args.data_path,
            save_artifacts=(idx == 0),
        )
        seed_reports.append(rep)

    # Aggregate mean and std across seeds for key PR-AUC metrics
    summary = {
        "seeds": args.seeds,
        "seed_reports": seed_reports,
        "variability_summary": {
            key: {
                "mean_pr_auc": round(
                    float(np.mean([r["modules"][key]["pr_auc"] for r in seed_reports])), 4
                ),
                "std_pr_auc": round(
                    float(np.std([r["modules"][key]["pr_auc"] for r in seed_reports])), 4
                ),
            }
            for key in ("APP_on_APP", "ATO_on_ATO", "SYNTHETIC_ID_on_SYNTHETIC_ID")
        },
        "unified_variability": {
            "mean_pr_auc": round(
                float(np.mean([r["unified"]["logistic_stacker"]["pr_auc"] for r in seed_reports])), 4
            ),
            "std_pr_auc": round(
                float(np.std([r["unified"]["logistic_stacker"]["pr_auc"] for r in seed_reports])), 4
            ),
        },
    }
    report_path = args.out / "evaluation_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved multi-seed evaluation report to {report_path}")


if __name__ == "__main__":
    main()
