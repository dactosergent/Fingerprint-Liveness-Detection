"""
liveness_eval.py
-----------------
Script 2: Threshold calibration, evaluation & plotting for the Fingerprint PAD module.

Workflow:
    1. Load the trained model (models/liveness_model.pth).
    2. Run inference on the VALIDATION set to get LIVE-probability scores.
    3. Sweep threshold T from 0.00 to 1.00 (step 0.01); compute APCER(T) and BPCER(T).
    4. Find T_target where BPCER <= 3%, and find the EER point (APCER == BPCER).
    5. Freeze T_target, then run inference on the held-out TEST set and report
       APCER, BPCER, EER, and per-image CPU inference time at T_target.
    6. Save outputs/score_distribution.png and outputs/apcer_bpcer_curve.png.

Usage:
    python liveness_eval.py
    python liveness_eval.py --target_bpcer 0.03
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets

from liveness_train import build_liveness_model, data_transforms, get_device


# --------------------------------------------------------------------------
# Snippet 3: Threshold Calibration and Metric Computation Loop
# --------------------------------------------------------------------------
def calibrate_threshold(y_true, live_scores, target_bpcer=0.03):
    """
    y_true: array of true ground truth labels (0 for LIVE, 1 for SPOOF)
    live_scores: predicted probability array of sample being LIVE (class 0)
    target_bpcer: fixed target BPCER rate (e.g. 0.03 = 3%)
    """
    thresholds = np.arange(0.0, 1.01, 0.01)
    calibrated_threshold = 0.5
    calibrated_apcer = 1.0
    eer = 1.0
    min_eer_diff = float('inf')

    live_mask = (y_true == 0)
    spoof_mask = (y_true == 1)

    total_live = np.sum(live_mask)
    total_spoof = np.sum(spoof_mask)

    for T in thresholds:
        # Predictions based on threshold T
        pred_live = (live_scores >= T)

        # BPCER: Live samples falsely rejected (predicted as spoof)
        bpcer = np.sum(live_mask & (~pred_live)) / total_live if total_live > 0 else 0

        # APCER: Spoof samples falsely accepted (predicted as live)
        apcer = np.sum(spoof_mask & pred_live) / total_spoof if total_spoof > 0 else 0

        # Target threshold calibration at BPCER <= target_bpcer
        if bpcer <= target_bpcer:
            calibrated_threshold = T
            calibrated_apcer = apcer

        # Equal Error Rate (EER) approximation
        diff = abs(apcer - bpcer)
        if diff < min_eer_diff:
            min_eer_diff = diff
            eer = (apcer + bpcer) / 2.0

    return calibrated_threshold, calibrated_apcer, eer


def sweep_curve(y_true, live_scores):
    """Compute APCER(T) and BPCER(T) across the full threshold sweep, for plotting."""
    thresholds = np.arange(0.0, 1.01, 0.01)
    live_mask = (y_true == 0)
    spoof_mask = (y_true == 1)
    total_live = np.sum(live_mask)
    total_spoof = np.sum(spoof_mask)

    apcers, bpcers = [], []
    for T in thresholds:
        pred_live = (live_scores >= T)
        bpcer = np.sum(live_mask & (~pred_live)) / total_live if total_live > 0 else 0
        apcer = np.sum(spoof_mask & pred_live) / total_spoof if total_spoof > 0 else 0
        apcers.append(apcer)
        bpcers.append(bpcer)
    return thresholds, np.array(apcers), np.array(bpcers)


# --------------------------------------------------------------------------
# Snippet 4: Plotting Score Distributions and Operating Threshold
# --------------------------------------------------------------------------
def plot_score_distributions(live_scores, spoof_scores, threshold, save_path='outputs/score_distribution.png'):
    plt.figure(figsize=(8, 5))

    plt.hist(live_scores, bins=20, alpha=0.6, color='green', label='LIVE Samples', edgecolor='black')
    plt.hist(spoof_scores, bins=20, alpha=0.6, color='red', label='SPOOF Samples', edgecolor='black')

    plt.axvline(x=threshold, color='blue', linestyle='--', linewidth=2,
                label=f'Operating Threshold ({threshold:.2f})')

    plt.title('Fingerprint Liveness Probability Distribution')
    plt.xlabel('Probability Score (Live)')
    plt.ylabel('Sample Count')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_apcer_bpcer_curve(thresholds, apcers, bpcers, eer, threshold_used,
                            save_path='outputs/apcer_bpcer_curve.png'):
    """APCER (Y-axis) vs BPCER (X-axis) tradeoff curve, ROC-curve style, with EER highlighted."""
    plt.figure(figsize=(7, 6))
    plt.plot(bpcers, apcers, color='darkorange', linewidth=2, label='APCER vs BPCER')

    # EER point: where the curve crosses the diagonal APCER == BPCER
    plt.plot([0, 1], [0, 1], color='gray', linestyle=':', linewidth=1, label='APCER = BPCER (diagonal)')
    plt.scatter([eer], [eer], color='blue', zorder=5, s=60, label=f'EER = {eer:.3f}')

    # Mark the chosen operating point (closest threshold in the sweep)
    idx = np.argmin(np.abs(thresholds - threshold_used))
    plt.scatter([bpcers[idx]], [apcers[idx]], color='black', zorder=5, marker='x', s=80,
                label=f'Operating point (T={threshold_used:.2f})')

    plt.title('APCER vs BPCER Tradeoff Curve')
    plt.xlabel('BPCER (User Inconvenience)')
    plt.ylabel('APCER (Security Risk)')
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.legend(loc='upper right', fontsize=9)
    plt.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()


# --------------------------------------------------------------------------
# Inference helpers
# --------------------------------------------------------------------------
def get_scores_and_labels(model, loader, device):
    """Returns (y_true, live_scores) as numpy arrays for a given dataloader."""
    model.eval()
    all_labels, all_scores = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            live_prob = probs[:, 0]  # class 0 = LIVE
            all_scores.extend(live_prob.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
    return np.array(all_labels), np.array(all_scores)


def measure_cpu_inference_time(model, dataset, n_samples=None):
    """Average single-image inference time on CPU, in milliseconds."""
    cpu_device = torch.device("cpu")
    model_cpu = model.to(cpu_device)
    model_cpu.eval()

    n = len(dataset) if n_samples is None else min(n_samples, len(dataset))
    times = []
    with torch.no_grad():
        for i in range(n):
            img, _ = dataset[i]
            img = img.unsqueeze(0).to(cpu_device)
            start = time.perf_counter()
            _ = model_cpu(img)
            times.append((time.perf_counter() - start) * 1000.0)  # ms
    return float(np.mean(times)), float(np.std(times))


def main():
    parser = argparse.ArgumentParser(description="Calibrate threshold and evaluate the PAD model.")
    parser.add_argument("--data_dir", type=str, default="dataset_split")
    parser.add_argument("--model_path", type=str, default="models/liveness_model.pth")
    parser.add_argument("--target_bpcer", type=float, default=0.03)
    parser.add_argument("--outputs_dir", type=str, default="outputs")
    parser.add_argument("--threshold_out", type=str, default="models/threshold_config.json")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=data_transforms['val_test'])
    test_ds = datasets.ImageFolder(data_dir / "test", transform=data_transforms['val_test'])

    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)

    model = build_liveness_model(pretrained=False)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)

    # --- Step 4: calibrate threshold on VALIDATION set only ---
    y_val, scores_val = get_scores_and_labels(model, val_loader, device)
    threshold, val_apcer_at_thresh, val_eer = calibrate_threshold(y_val, scores_val, target_bpcer=args.target_bpcer)
    print(f"\n[Calibration on VAL set]")
    print(f"  T_target (BPCER<={args.target_bpcer:.0%}) = {threshold:.2f}")
    print(f"  APCER at T_target (val)                = {val_apcer_at_thresh:.4f}")
    print(f"  EER (val)                              = {val_eer:.4f}")

    # Save calibrated threshold for use by liveness_infer.py
    Path(args.threshold_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.threshold_out, "w") as f:
        json.dump({
            "threshold": float(threshold),
            "target_bpcer": args.target_bpcer,
            "val_apcer_at_threshold": float(val_apcer_at_thresh),
            "val_eer": float(val_eer),
        }, f, indent=2)

    # --- Step 4/Part D: freeze T_target, evaluate on held-out TEST set ---
    y_test, scores_test = get_scores_and_labels(model, test_loader, device)
    live_mask = (y_test == 0)
    spoof_mask = (y_test == 1)
    pred_live_test = (scores_test >= threshold)

    test_bpcer = np.sum(live_mask & (~pred_live_test)) / np.sum(live_mask) if np.sum(live_mask) > 0 else 0.0
    test_apcer = np.sum(spoof_mask & pred_live_test) / np.sum(spoof_mask) if np.sum(spoof_mask) > 0 else 0.0

    # EER computed on the TEST set independently (reported per Part D)
    _, test_apcer_at_thresh_dummy, test_eer = calibrate_threshold(y_test, scores_test, target_bpcer=args.target_bpcer)

    # Inference timing on CPU
    mean_ms, std_ms = measure_cpu_inference_time(model, test_ds)

    print(f"\n[Final evaluation on TEST set @ T={threshold:.2f}]")
    print(f"  APCER (test)        = {test_apcer:.4f}  ({test_apcer:.2%})")
    print(f"  BPCER (test)        = {test_bpcer:.4f}  ({test_bpcer:.2%})  [target <= {args.target_bpcer:.0%}]")
    print(f"  EER (test)          = {test_eer:.4f}")
    print(f"  Inference time (CPU) = {mean_ms:.2f} ms/image (std={std_ms:.2f} ms)  [target < 500 ms]")

    # --- Step 5: required plots ---
    live_scores_test = scores_test[live_mask]
    spoof_scores_test = scores_test[spoof_mask]
    plot_score_distributions(
        live_scores_test, spoof_scores_test, threshold,
        save_path=str(Path(args.outputs_dir) / "score_distribution.png")
    )

    thresholds, apcers, bpcers = sweep_curve(y_test, scores_test)
    plot_apcer_bpcer_curve(
        thresholds, apcers, bpcers, test_eer, threshold,
        save_path=str(Path(args.outputs_dir) / "apcer_bpcer_curve.png")
    )

    # Save a machine-readable summary for the report
    summary_path = Path(args.outputs_dir) / "eval_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "threshold": float(threshold),
            "target_bpcer": args.target_bpcer,
            "test_apcer": float(test_apcer),
            "test_bpcer": float(test_bpcer),
            "test_eer": float(test_eer),
            "val_apcer_at_threshold": float(val_apcer_at_thresh),
            "val_eer": float(val_eer),
            "inference_time_ms_mean": mean_ms,
            "inference_time_ms_std": std_ms,
        }, f, indent=2)

    print(f"\nSaved plots to '{args.outputs_dir}/' and summary to '{summary_path}'.")


if __name__ == "__main__":
    main()
