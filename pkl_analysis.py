"""
NodLink PKL Threshold Analysis Script
SENG402 EB2.2 — Ben Irvine

Analyses PIDSMaker NodLink output PKL files to find the best achievable
precision/recall tradeoff across all thresholds, independent of the default
Grubbs' Test configuration. Reports two operating points:

  1. Best F1        — optimal mathematical tradeoff (F1 = 2*P*R / (P+R))
  2. Paper target   — best recall achievable at precision >= 0.14
                      (NodLink paper's reported precision on CADETS_E3)

Usage:
    python pkl_threshold_analysis.py <path_to_pkl_file> [--save-plots]

Example:
    python pkl_threshold_analysis.py scores_model_epoch_27.pkl --save-plots

Dependencies:
    pip install numpy matplotlib
    (pickle, zipfile are standard library — no PyTorch required)
"""

import pickle
import zipfile
import sys
import os
import numpy as np


def load_pkl(path):
    """Load a PIDSMaker scores PKL file. Handles PyTorch ZIP format."""
    with zipfile.ZipFile(path, 'r') as z:
        inner = [n for n in z.namelist() if n.endswith('data.pkl')]
        if not inner:
            raise ValueError(f"No data.pkl found inside {path}")
        with z.open(inner[0]) as f:
            return pickle.load(f)


def threshold_sweep(pred_scores, y_truth, n_steps=2000):
    """Sweep thresholds and compute precision, recall, F1 at each point."""
    thresholds = np.linspace(0.0, pred_scores.max() + 0.05, n_steps)
    results = []
    for thresh in thresholds:
        y_pred = (pred_scores >= thresh).astype(int)
        tp = int(((y_pred == 1) & (y_truth == 1)).sum())
        fp = int(((y_pred == 1) & (y_truth == 0)).sum())
        fn = int(((y_pred == 0) & (y_truth == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        results.append({
            'threshold': float(thresh),
            'precision': precision,
            'recall':    recall,
            'f1':        f1,
            'tp':        tp,
            'fp':        fp,
            'fn':        fn
        })
    return results


def find_operating_points(results):
    """Find both operating points."""
    best_f1 = max(results, key=lambda x: x['f1'])

    at_paper = [r for r in results if r['precision'] >= 0.14 and r['recall'] > 0]
    paper_op = max(at_paper, key=lambda x: x['recall']) if at_paper else None

    return best_f1, paper_op


def summarise(results, mal_scores, ben_scores):
    """Print a full summary of both operating points."""
    best_f1, paper_op = find_operating_points(results)
    total = len(mal_scores) + len(ben_scores)

    print("\n" + "="*60)
    print("NODLINK PKL THRESHOLD ANALYSIS")
    print("="*60)
    print(f"\nDataset:    {total:,} total nodes")
    print(f"Malicious:  {len(mal_scores)} nodes")
    print(f"Benign:     {len(ben_scores):,} nodes")
    print(f"Ratio:      {len(mal_scores)/total*100:.4f}% malicious")

    print(f"\nScore distribution — malicious nodes:")
    print(f"  Min={mal_scores.min():.4f}  Max={mal_scores.max():.4f}")
    print(f"  Mean={mal_scores.mean():.4f}  Median={np.median(mal_scores):.4f}"
          f"  Std={mal_scores.std():.4f}")

    print(f"\nScore distribution — benign nodes:")
    print(f"  Min={ben_scores.min():.4f}  Max={ben_scores.max():.4f}")
    print(f"  Mean={ben_scores.mean():.4f}  Median={np.median(ben_scores):.4f}"
          f"  Std={ben_scores.std():.4f}")

    overlap = (ben_scores > mal_scores.mean()).sum()
    print(f"\nOverlap: {overlap:,} benign nodes ({overlap/len(ben_scores)*100:.2f}%)"
          f" score above malicious mean ({mal_scores.mean():.4f})")

    print(f"\n{'─'*60}")

    def print_op(label, op, not_achievable_msg):
        print(f"\nOPERATING POINT — {label}")
        if op:
            print(f"  Threshold: {op['threshold']:.4f}")
            print(f"  Precision: {op['precision']:.4f}")
            print(f"  Recall:    {op['recall']:.4f}")
            print(f"  F1:        {op['f1']:.4f}")
            print(f"  TP={op['tp']}  FP={op['fp']}  FN={op['fn']}")
        else:
            max_p = max(r['precision'] for r in results if r['recall'] > 0)
            print(f"  {not_achievable_msg}")
            print(f"  Maximum precision reached: {max_p:.4f}")

    print_op("Best F1", best_f1, "")
    print_op("Paper target (precision >= 0.14)",
             paper_op, "NOT ACHIEVABLE at any threshold.")

    return best_f1, paper_op


def plot_curves(results, mal_scores, ben_scores, epoch_label,
                best_f1, paper_op, save=False):
    """Generate three plots: P-R curve, score distribution, metrics vs threshold."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("\nmatplotlib not installed — skipping plots.")
        print("Install with: pip install matplotlib")
        return

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f'NodLink PKL Threshold Analysis — {epoch_label}',
                 fontsize=14, fontweight='bold')
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    recalls    = [r['recall'] for r in results]
    precisions = [r['precision'] for r in results]
    thresholds = [r['threshold'] for r in results]
    f1s        = [r['f1'] for r in results]

    # 1. Precision-Recall curve
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(recalls, precisions, color='steelblue', linewidth=1.5,
             label='P-R curve', zorder=2)
    ax1.axhline(0.14, color='firebrick', linestyle='--', linewidth=1.2,
                alpha=0.7, label='Paper target precision (0.14)')

    ax1.scatter([best_f1['recall']], [best_f1['precision']],
                color='seagreen', zorder=5, s=80, marker='D',
                label=f"Best F1  P={best_f1['precision']:.3f}"
                      f"  R={best_f1['recall']:.3f}")
    if paper_op:
        ax1.scatter([paper_op['recall']], [paper_op['precision']],
                    color='firebrick', zorder=5, s=80, marker='s',
                    label=f"Paper target  P={paper_op['precision']:.3f}"
                          f"  R={paper_op['recall']:.3f}")

    ax1.set_xlabel('Recall', fontsize=11)
    ax1.set_ylabel('Precision', fontsize=11)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, max(precisions) * 1.2 if max(precisions) > 0 else 0.5)
    ax1.legend(fontsize=9, loc='upper right')
    ax1.grid(alpha=0.3)
    ax1.set_title('Precision-Recall curve — all thresholds', fontsize=12)

    # 2. Score distribution
    ax2 = fig.add_subplot(gs[1, 0])
    score_max = max(mal_scores.max(), ben_scores.max())
    bins = np.linspace(0, score_max + 0.1, 60)
    ax2.hist(ben_scores, bins=bins, alpha=0.5, color='steelblue',
             label=f'Benign ({len(ben_scores):,})', density=True)
    ax2.hist(mal_scores, bins=bins, alpha=0.75, color='firebrick',
             label=f'Malicious ({len(mal_scores)})', density=True)
    ax2.axvline(best_f1['threshold'], color='seagreen', linestyle='-',
                linewidth=1.2, label=f"Best F1 t={best_f1['threshold']:.2f}")
    if paper_op:
        ax2.axvline(paper_op['threshold'], color='firebrick', linestyle='--',
                    linewidth=1.2,
                    label=f"Paper target t={paper_op['threshold']:.2f}")
    ax2.set_xlabel('Anomaly score', fontsize=11)
    ax2.set_ylabel('Density', fontsize=11)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    ax2.set_title('Score distribution: malicious vs benign', fontsize=11)

    # 3. Precision, Recall & F1 vs Threshold
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(thresholds, precisions, color='steelblue',
             linewidth=1.2, label='Precision')
    ax3.plot(thresholds, recalls, color='firebrick',
             linewidth=1.2, label='Recall')
    ax3.plot(thresholds, f1s, color='seagreen',
             linewidth=1.2, linestyle='--', label='F1')
    ax3.axhline(0.14, color='firebrick', linestyle='--',
                linewidth=1.0, alpha=0.4)
    ax3.axvline(best_f1['threshold'], color='seagreen', linestyle='-',
                linewidth=1.0, alpha=0.7,
                label=f"Best F1 t={best_f1['threshold']:.2f}")
    if paper_op:
        ax3.axvline(paper_op['threshold'], color='firebrick', linestyle='--',
                    linewidth=1.0, alpha=0.7,
                    label=f"Paper t={paper_op['threshold']:.2f}")
    ax3.set_xlabel('Threshold', fontsize=11)
    ax3.set_ylabel('Score', fontsize=11)
    ax3.set_xlim(0, max(thresholds))
    ax3.set_ylim(0, 1)
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)
    ax3.set_title('Precision, recall & F1 vs threshold', fontsize=11)

    plt.tight_layout()

    if save:
        out_path = (epoch_label.replace(' ', '_').replace('/', '_')
                    + '_analysis.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {out_path}")
    else:
        plt.show()


def main():
    if len(sys.argv) < 2:
        print("Usage: python pkl_threshold_analysis.py <path_to_pkl> [--save-plots]")
        sys.exit(1)

    pkl_path   = sys.argv[1]
    save_plots = '--save-plots' in sys.argv

    if not os.path.exists(pkl_path):
        print(f"Error: file not found: {pkl_path}")
        sys.exit(1)

    print(f"Loading: {pkl_path}")
    data = load_pkl(pkl_path)

    pred_scores  = np.array(data['pred_scores'])
    y_truth      = np.array(data['y_truth'])
    node2attacks = data.get('node2attacks', {})
    nodes        = data.get('nodes', [])

    mal_scores = pred_scores[y_truth == 1]
    ben_scores = pred_scores[y_truth == 0]

    results = threshold_sweep(pred_scores, y_truth)
    best_f1, paper_op = summarise(results, mal_scores, ben_scores)

    # Per-campaign breakdown at both operating points
    if node2attacks and len(nodes) > 0:
        node_list = list(nodes)
        campaigns = sorted(set().union(*node2attacks.values()))
        for label, op in [('Best F1', best_f1),
                          ('Paper target', paper_op)]:
            if op is None:
                continue
            y_pred = (pred_scores >= op['threshold']).astype(int)
            print(f"\nPer-campaign at {label} threshold ({op['threshold']:.4f}):")
            for c in campaigns:
                c_nodes  = [nid for nid, atts in node2attacks.items()
                            if c in atts]
                detected = sum(1 for nid in c_nodes
                               if nid in node_list
                               and y_pred[node_list.index(nid)] == 1)
                print(f"  Campaign {c}: {detected}/{len(c_nodes)} nodes detected")

    epoch_label = os.path.splitext(os.path.basename(pkl_path))[0]
    plot_curves(results, mal_scores, ben_scores, epoch_label,
                best_f1, paper_op, save=save_plots)


if __name__ == '__main__':
    main()