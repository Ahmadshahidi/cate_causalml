"""
End-to-End Hold-Out Evaluation
==============================

Score a labelled hold-out CSV (or DataFrame) through the production X-Learner
+ Attrition models and produce the standard diagnostic charts:

  1. Score every row → CATE per arm + retention/attrition probability.
  2. Pick the optimal arm per row via NET-LIFT optimisation
     (lift_k = P(retention) × CATE_k − cost_k; control's lift = 0).
     The actual opening_balance is NOT used in scoring — production
     will not have it, and the eval script must mirror that.
  3. Rank rows by ``optimal_net_lift`` and bucket into deciles
     (1 = highest score, N = lowest).  A tiny jitter is added to the
     ranking score to break ties and prevent empty deciles in qcut.
  4. Bar chart: average ACTUAL opening balance per decile  (uses actuals
     only as a post-hoc diagnostic, never as scoring input).
  5. Confusion matrix + ROC curve for attrition (positive class = attrited).
  6. AUUC + Qini curves per arm (delegates to evaluate_uplift_from_csv).

Required input columns
----------------------
  - All features used by the X-Learner and Attrition model
    (missing features are filled with NaN — CatBoost handles them).
  - Actual opening balance column   (`opening_balance` or `opening_balance_actual`)
  - Actual retention column 0/1     (`on_book_month9` or `retention_actual`)
  - Actual treatment arm assignment (`treatment`, integer arm id)

Usage
-----
  python src/evaluation/evaluate_holdout.py \\
      --input      data/holdout.csv \\
      --output_dir results/holdout_eval \\
      --label      _holdout
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay,
)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

import config
from src.models.model_registry import load_pipeline
from src.utils import set_plot_style, ensure_dir
from src.evaluation.evaluate_uplift import evaluate_uplift_from_csv


TREATMENT_COL = 'treatment'
JITTER_SCALE  = 1e-6   # × std(score) → tie-break for qcut


# ───────────────────────────────────────────────────────────────────────────
# Column-name resolution (raw CSV ↔ pipeline-renamed)
# ───────────────────────────────────────────────────────────────────────────

def _resolve_balance_col(df):
    """Locate the actual opening-balance column (used only for diagnostics)."""
    for c in ('opening_balance_actual', 'opening_balance'):
        if c in df.columns:
            return c
    raise ValueError(
        "Input must contain an actual opening-balance column "
        "('opening_balance' or 'opening_balance_actual') for diagnostics."
    )


def _resolve_retention_col(df):
    """Locate the actual retention column.  Returns None if absent."""
    for c in ('retention_actual', 'on_book_month9'):
        if c in df.columns:
            return c
    return None


# ───────────────────────────────────────────────────────────────────────────
# 1) Score: CATE + attrition
# ───────────────────────────────────────────────────────────────────────────

def _align_features(df_raw, feature_names, label=''):
    missing = [c for c in feature_names if c not in df_raw.columns]
    if missing:
        print(f"  ⚠  {label}: {len(missing)} feature(s) missing — filled with NaN")
        print(f"     First 10: {missing[:10]}")
        df = df_raw.copy()
        for col in missing:
            df[col] = np.nan
    else:
        df = df_raw
    return df[feature_names].copy()


def score_dataset(df_raw, models_dir=None):
    """Run X-Learner (CATE) + Attrition model and return the scored frame."""
    pkg                = load_pipeline(models_dir or config.MODELS_DIR)
    xlearner           = pkg['xlearner']
    attrition          = pkg['attrition']
    balance_features   = pkg['xlearner'].feature_names
    attrition_features = pkg['attrition_feature_names']
    cfg_snap           = pkg['config']

    X_balance   = _align_features(df_raw, balance_features,   label='balance')
    X_attrition = _align_features(df_raw, attrition_features, label='attrition')

    cates_df = xlearner.predict_all_cates(X_balance)

    treatment_arr = (
        df_raw[TREATMENT_COL].values.astype(int)
        if TREATMENT_COL in df_raw.columns
        else np.zeros(len(df_raw), dtype=int)
    )
    retention_proba = attrition.predict_proba(X_attrition,
                                              treatment=treatment_arr)

    scored = df_raw.copy()
    scored['retention_predicted_proba'] = retention_proba
    scored['attrition_predicted_proba'] = 1.0 - retention_proba
    for col in cates_df.columns:
        scored[col] = cates_df[col].values

    print(f"  Retention proba  : mean={retention_proba.mean():.3f}  "
          f"std={retention_proba.std():.3f}")
    print(f"  CATE columns     : {list(cates_df.columns)}")
    return scored, cfg_snap


# ───────────────────────────────────────────────────────────────────────────
# 2) Net-lift-based optimal arm assignment  (baseline-free)
# ───────────────────────────────────────────────────────────────────────────

def assign_optimal_arm(scored, cfg_snap):
    """
    Per row:
        net_lift_arm_k = P(retention) · CATE_k − OFFER_COST_RATE · offer_k
        net_lift_arm_0 = 0  (control: no offer, no CATE — by construction)

    Pick the arm with the highest net lift.  Recorded columns:
        net_lift_arm_<id>   one per arm (control + offers)
        optimal_offer_arm   arm id with max net lift
        optimal_offer_name  label (e.g. 'Control', '$400')
        optimal_net_lift    net lift at the chosen arm
        optimal_cate        CATE at the chosen arm (0 if control)
    """
    df            = scored.copy()
    p_ret         = df['retention_predicted_proba'].values
    offer_cost_rt = cfg_snap['offer_cost_rate']
    arm_ids       = sorted(int(k) for k in cfg_snap['treatment_components'])

    lift_cols         = []
    cate_cols_per_arm = {}
    for arm_id in arm_ids:
        col = f'net_lift_arm_{arm_id}'
        if arm_id == 0:
            df[col] = 0.0
            cate_cols_per_arm[arm_id] = np.zeros(len(df))
        else:
            offer     = cfg_snap['treatment_components'][str(arm_id)]
            cost      = offer_cost_rt * offer
            cate_vals = df[f'cate_treatment_{arm_id}'].values
            df[col]   = p_ret * cate_vals - cost
            cate_cols_per_arm[arm_id] = cate_vals
        lift_cols.append(col)

    lift_matrix = df[lift_cols].values
    cate_matrix = np.column_stack([cate_cols_per_arm[a] for a in arm_ids])
    best_idx    = np.argmax(lift_matrix, axis=1)
    arm_arr     = np.array(arm_ids)
    chosen_arms = arm_arr[best_idx]

    df['optimal_offer_arm']  = chosen_arms
    df['optimal_offer_name'] = [cfg_snap['treatments'][str(a)]
                                 for a in chosen_arms]
    df['optimal_net_lift']   = lift_matrix[np.arange(len(df)), best_idx]
    df['optimal_cate']       = cate_matrix[np.arange(len(df)), best_idx]

    print(f"\n  Optimal arm distribution:")
    for name, cnt in df['optimal_offer_name'].value_counts().sort_index().items():
        print(f"    {name:<10}: {cnt:>6,}  ({100*cnt/len(df):.1f}%)")
    print(f"  Total portfolio net lift : ${df['optimal_net_lift'].sum():,.2f}")
    print(f"  Avg lift per prospect    : ${df['optimal_net_lift'].mean():,.2f}")
    return df


# ───────────────────────────────────────────────────────────────────────────
# 3) Decile assignment  (1 = highest score, n_deciles = lowest)
# ───────────────────────────────────────────────────────────────────────────

def assign_deciles(df, score_col='optimal_net_lift', n_deciles=10,
                   jitter_seed=42):
    rng       = np.random.default_rng(jitter_seed)
    score     = df[score_col].values.astype(float)
    score_std = float(np.nanstd(score))
    if not np.isfinite(score_std) or score_std == 0:
        score_std = max(1.0, float(np.nanmax(np.abs(score)) or 1.0))
    jitter    = rng.uniform(-1, 1, size=len(score)) * score_std * JITTER_SCALE
    score_jit = score + jitter

    # qcut on the negated score → smallest negated value (= highest score) → bin 1
    bins = pd.qcut(-score_jit, q=n_deciles,
                   labels=list(range(1, n_deciles + 1)),
                   duplicates='drop')
    df = df.copy()
    df['decile'] = bins.astype(int)
    return df


# ───────────────────────────────────────────────────────────────────────────
# 4) Avg actual opening balance by decile (post-hoc diagnostic)
# ───────────────────────────────────────────────────────────────────────────

def plot_decile_actual_balance(df, output_dir, balance_col, label='',
                                n_deciles=10):
    summary = (df.groupby('decile')[balance_col]
                 .agg(['mean', 'count'])
                 .reindex(range(1, n_deciles + 1)))

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap   = plt.get_cmap('viridis')
    colors = cmap(np.linspace(0.1, 0.9, n_deciles))
    bars = ax.bar(summary.index.astype(int).astype(str),
                  summary['mean'].values, color=colors)

    ax.set_xlabel(f'Decile  (1 = highest score, {n_deciles} = lowest)',
                  fontsize=11)
    ax.set_ylabel(f'Average actual {balance_col}', fontsize=11)
    title_suffix = f' — {label.strip("_").title()}' if label else ''
    ax.set_title(f'Average Actual Opening Balance by Decile{title_suffix}',
                 fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val, n in zip(bars, summary['mean'].values, summary['count'].values):
        if pd.notna(val):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f'${val:,.0f}\n(n={int(n):,})',
                    ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    path = os.path.join(output_dir, f'decile_actual_balance{label}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
    return summary


# ───────────────────────────────────────────────────────────────────────────
# 4b) Actual uplift by CATE decile  (primary model-quality chart)
# ───────────────────────────────────────────────────────────────────────────

def plot_uplift_by_cate_decile(df, output_dir, balance_col, label='',
                                n_deciles=10):
    """
    For each offer arm rank the treated+control subset by that arm's predicted
    CATE, bin into n_deciles, then compute within-decile actual uplift:

        uplift_d = mean(balance | treated, decile d) − mean(balance | control, decile d)

    Monotone decrease from decile 1 → n_deciles means the model correctly
    identifies who benefits most from each offer.  Requires random (or
    quasi-random) treatment assignment to be causally valid.
    """
    import config as _cfg

    arm_ids = sorted(k for k in _cfg.TREATMENT_COMPONENTS if k != 0)
    rng     = np.random.default_rng(42)
    cmap    = plt.get_cmap('tab10')

    n_arms = len(arm_ids)
    fig, axes = plt.subplots(1, n_arms, figsize=(6 * n_arms, 6), sharey=False)
    if n_arms == 1:
        axes = [axes]

    title_suffix  = f' — {label.strip("_").title()}' if label else ''
    all_summaries = {}

    for ax, arm_id in zip(axes, arm_ids):
        cate_col = f'cate_treatment_{arm_id}'
        if cate_col not in df.columns:
            ax.set_title(f'Arm {arm_id}: CATE column missing')
            continue

        sub = df[df[TREATMENT_COL].isin([0, arm_id])].copy()
        if len(sub) == 0:
            ax.set_title(f'Arm {arm_id}: no data')
            continue

        # Rank by predicted CATE descending; jitter breaks ties
        score     = sub[cate_col].values.astype(float)
        score_std = float(np.nanstd(score)) or 1.0
        jitter    = rng.uniform(-1, 1, size=len(score)) * score_std * JITTER_SCALE
        sub['_decile'] = pd.qcut(
            -(score + jitter),
            q=n_deciles,
            labels=list(range(1, n_deciles + 1)),
            duplicates='drop',
        ).astype(int)

        rows = []
        for d in range(1, n_deciles + 1):
            bucket  = sub[sub['_decile'] == d]
            t_vals  = bucket.loc[bucket[TREATMENT_COL] == arm_id, balance_col]
            c_vals  = bucket.loc[bucket[TREATMENT_COL] == 0,      balance_col]
            uplift  = (t_vals.mean() - c_vals.mean()
                       if len(t_vals) > 0 and len(c_vals) > 0 else np.nan)
            rows.append({
                'decile':    d,
                'uplift':    uplift,
                'n_treated': len(t_vals),
                'n_control': len(c_vals),
            })
        summary = pd.DataFrame(rows).set_index('decile')
        all_summaries[arm_id] = summary

        color  = cmap(arm_ids.index(arm_id))
        bar_colors = [color if pd.notna(v) else '#cccccc'
                      for v in summary['uplift']]
        bars = ax.bar(summary.index.astype(str),
                      summary['uplift'].fillna(0), color=bar_colors)
        ax.axhline(0, color='black', lw=0.8, linestyle='--', alpha=0.5)
        ax.set_xlabel(f'Decile  (1 = highest CATE, {n_deciles} = lowest)',
                      fontsize=10)
        ax.set_ylabel('Actual uplift  (mean treated − mean control)', fontsize=10)
        ax.set_title(
            f'{_cfg.TREATMENTS[arm_id]}  (arm {arm_id})\n'
            f'Actual Uplift by CATE Decile{title_suffix}',
            fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        for bar, row in zip(bars, summary.itertuples()):
            if pd.notna(row.uplift):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f'${row.uplift:,.0f}\n(t={row.n_treated}, c={row.n_control})',
                        ha='center',
                        va='bottom' if row.uplift >= 0 else 'top',
                        fontsize=7)

    fig.suptitle(
        f'Actual Uplift by CATE Decile{title_suffix}\n'
        f'Monotone decrease ↓ = model ranks correctly',
        fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(output_dir, f'uplift_by_cate_decile{label}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
    return all_summaries


# ───────────────────────────────────────────────────────────────────────────
# 5) Attrition ROC + confusion matrix  (positive class = attrited)
# ───────────────────────────────────────────────────────────────────────────

def plot_attrition_diagnostics(df, output_dir, retention_col,
                                label='', threshold=0.5):
    if retention_col is None or retention_col not in df.columns:
        print("  ⚠  No actual retention column — skipping attrition diagnostics.")
        return None

    y_actual_attr = (1 - df[retention_col]).astype(int).values
    y_proba_attr  = df['attrition_predicted_proba'].values
    y_pred_attr   = (y_proba_attr >= threshold).astype(int)

    # ROC
    fpr, tpr, _ = roc_curve(y_actual_attr, y_proba_attr)
    roc_auc     = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='#2E86AB', lw=2,
            label=f'ROC (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], '--', color='grey', label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    title_suffix = f' — {label.strip("_").title()}' if label else ''
    ax.set_title(f'Attrition ROC Curve{title_suffix}',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    plt.tight_layout()
    path_roc = os.path.join(output_dir, f'attrition_roc_curve{label}.png')
    plt.savefig(path_roc, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path_roc}")

    # Confusion matrix (rows = actual, cols = predicted)
    cm = confusion_matrix(y_actual_attr, y_pred_attr, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=['Retained (0)',
                                                   'Attrited (1)'])
    disp.plot(ax=ax, cmap='Blues', colorbar=True, values_format='d')
    ax.set_title(f'Attrition Confusion Matrix '
                 f'(threshold={threshold:.2f}){title_suffix}',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path_cm = os.path.join(output_dir, f'attrition_confusion_matrix{label}.png')
    plt.savefig(path_cm, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path_cm}")

    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy  = (tp + tn) / cm.sum()
    f1        = (2 * precision * recall / (precision + recall)
                  if (precision + recall) else 0.0)

    metrics = {
        'roc_auc':   roc_auc,
        'accuracy':  accuracy,
        'precision': precision,
        'recall':    recall,
        'f1':        f1,
        'threshold': threshold,
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }
    print(f"\n  Attrition: ROC-AUC={roc_auc:.3f}  acc={accuracy:.3f}  "
          f"P={precision:.3f}  R={recall:.3f}  F1={f1:.3f}")
    return metrics


# ───────────────────────────────────────────────────────────────────────────
# Main orchestrator
# ───────────────────────────────────────────────────────────────────────────

def evaluate_holdout(
    df_raw,
    output_dir,
    models_dir=None,
    label='',
    n_deciles=10,
    decile_score='optimal_net_lift',
    threshold=0.5,
):
    """
    Parameters
    ----------
    df_raw : pd.DataFrame
        Hold-out frame with model features + actuals.
    output_dir : str
        Destination directory for charts and CSVs.
    models_dir : str, optional
        Defaults to config.MODELS_DIR.
    label : str, optional
        Suffix appended to output filenames (e.g. '_test').
    n_deciles : int
        Number of deciles (default 10).
    decile_score : {'optimal_net_lift', 'optimal_cate'}
        Column used to rank rows for decile bucketing.
    threshold : float
        Decision threshold for the attrition confusion matrix.

    Returns
    -------
    dict with keys: scored, decile_summary, attrition_metrics, uplift_metrics
    """
    ensure_dir(output_dir)
    set_plot_style()

    print("\n" + "="*70)
    print("HOLD-OUT EVALUATION")
    print("="*70)
    print(f"  Input rows      : {len(df_raw):,}")
    print(f"  Output dir      : {output_dir}")
    print(f"  Decile rank     : {decile_score}  "
          f"({n_deciles} buckets, 1=highest, {n_deciles}=lowest)")
    print(f"  Attr. threshold : {threshold}")

    balance_col   = _resolve_balance_col(df_raw)
    retention_col = _resolve_retention_col(df_raw)
    print(f"  Balance col   : {balance_col}  (used only for diagnostics)")
    print(f"  Retention col : {retention_col or '(none — attrition skipped)'}")

    # 1) Score
    print("\n──── 1) Score features through CATE + Attrition models ────")
    scored, cfg_snap = score_dataset(df_raw, models_dir=models_dir)

    # 2) Optimal arm via net lift (baseline-free)
    print("\n──── 2) Optimal arm assignment (net-lift optimization) ────")
    scored = assign_optimal_arm(scored, cfg_snap)

    # 3) Decile assignment
    print(f"\n──── 3) Decile assignment by '{decile_score}' ────")
    if decile_score not in scored.columns:
        raise ValueError(
            f"decile_score='{decile_score}' not found in scored columns. "
            f"Choose one of: optimal_net_lift, optimal_cate."
        )
    scored = assign_deciles(scored, score_col=decile_score, n_deciles=n_deciles)

    # 4) Avg actual balance per decile (diagnostic only — uses actuals)
    print("\n──── 4) Average actual opening balance per decile ────")
    decile_summary = plot_decile_actual_balance(
        scored, output_dir, balance_col, label=label, n_deciles=n_deciles)
    decile_summary.to_csv(
        os.path.join(output_dir, f'decile_actual_balance{label}.csv'))

    # 4b) Actual uplift by CATE decile (primary model-quality chart)
    print("\n──── 4b) Actual uplift by CATE decile ────")
    if TREATMENT_COL in scored.columns:
        uplift_decile_summary = plot_uplift_by_cate_decile(
            scored, output_dir, balance_col, label=label, n_deciles=n_deciles)
        for arm_id, arm_summary in uplift_decile_summary.items():
            arm_summary.to_csv(
                os.path.join(output_dir,
                             f'uplift_by_cate_decile_arm{arm_id}{label}.csv'))
    else:
        print(f"  ⚠  '{TREATMENT_COL}' column missing — skipping uplift decile chart.")
        uplift_decile_summary = None

    # 5) Attrition diagnostics
    print("\n──── 5) Attrition ROC + confusion matrix ────")
    attrition_metrics = plot_attrition_diagnostics(
        scored, output_dir, retention_col, label=label, threshold=threshold)
    if attrition_metrics is not None:
        pd.DataFrame([attrition_metrics]).to_csv(
            os.path.join(output_dir, f'attrition_metrics{label}.csv'),
            index=False)

    # 6) AUUC + Qini per arm — delegate to the existing evaluator
    print("\n──── 6) AUUC + Qini curves per arm ────")
    if TREATMENT_COL not in scored.columns:
        print(f"  ⚠  '{TREATMENT_COL}' column missing — skipping AUUC/Qini.")
        uplift_metrics = None
    else:
        # evaluate_uplift_from_csv expects 'opening_balance_actual'; alias if needed
        scored_for_uplift = scored
        if balance_col != 'opening_balance_actual':
            scored_for_uplift = scored.copy()
            scored_for_uplift['opening_balance_actual'] = scored[balance_col]
        uplift_metrics = evaluate_uplift_from_csv(
            scored_for_uplift, output_dir, label=label)

    # Save scored hold-out
    scored_path = os.path.join(output_dir, f'scored_holdout{label}.csv')
    scored.to_csv(scored_path, index=False)
    print(f"\n  Scored hold-out saved to: {scored_path}")

    print("\n" + "="*70)
    print("EVALUATION COMPLETE")
    print("="*70 + "\n")

    return {
        'scored':                 scored,
        'decile_summary':         decile_summary,
        'uplift_decile_summary':  uplift_decile_summary,
        'attrition_metrics':      attrition_metrics,
        'uplift_metrics':         uplift_metrics,
    }


# ───────────────────────────────────────────────────────────────────────────
# CLI
# ───────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        description="End-to-end hold-out evaluation: score, decile, diagnostics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument('--input', '-i', required=True,
                   help='Path to the hold-out CSV.')
    p.add_argument('--output_dir', '-o', required=True,
                   help='Directory for charts and CSVs.')
    p.add_argument('--models_dir', '-m', default=None,
                   help=f'Model package directory (default: {config.MODELS_DIR}).')
    p.add_argument('--label', default='',
                   help="Suffix appended to output filenames (e.g. '_test').")
    p.add_argument('--n_deciles', type=int, default=10,
                   help='Number of deciles (default 10).')
    p.add_argument('--decile_score', default='optimal_net_lift',
                   choices=['optimal_net_lift', 'optimal_cate'],
                   help="Column used to rank rows (default: optimal_net_lift).")
    p.add_argument('--threshold', type=float, default=0.5,
                   help='Attrition decision threshold (default 0.5).')
    return p.parse_args()


def main():
    args = _parse_args()
    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)

    print(f"\nLoading hold-out from: {args.input}")
    df_raw = pd.read_csv(args.input)
    print(f"  {len(df_raw):,} rows × {df_raw.shape[1]} columns")

    evaluate_holdout(
        df_raw       = df_raw,
        output_dir   = args.output_dir,
        models_dir   = args.models_dir,
        label        = args.label,
        n_deciles    = args.n_deciles,
        decile_score = args.decile_score,
        threshold    = args.threshold,
    )


if __name__ == '__main__':
    main()
