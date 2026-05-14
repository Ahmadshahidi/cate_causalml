"""
Step 2d: Propensity Score Model + Overlap Weighting + Entropy Balancing
========================================================================
Three-stage covariate balance pipeline for the causalML X-Learner:

1. Propensity score model (calibrated logistic regression per arm vs control)
   Fitted on the Leshy-confirmed confounders from Step 2c.
   Outputs calibrated P(T=t | X) for every unit in each arm-vs-control pair.

2. Overlap weights  (Li, Morgan & Zaslavsky 2018)
     Treated arm t  →  w = 1 − e_t(X)
     Control        →  w = mean_arms( e_t(X) )
   Concentrates the analysis on the overlap population where both groups
   have reasonable representation, avoiding extreme-PS instability.

3. Entropy balancing  (Hainmueller 2012, ebal package)
   Conditional: only run for arms where any overlap-weighted SMD > threshold
   (default 0.1).  ebal refines the control-unit weights, starting from the
   overlap weights as a base, to achieve near-exact moment balance.

Usage
-----
    from src.feature_selection.step2d_propensity_weighting import run_propensity_weighting

    ps_weighter = run_propensity_weighting(
        X           = X_step1.loc[train_idx],
        treatment   = treatment.loc[train_idx],
        confounders = psm_leshy_confirmed,   # from Step 2c
        y           = y_balance.loc[train_idx],
        smd_threshold = 0.1,
        save_report_path = 'results/step2d_propensity_report.txt',
    )

    sample_weight_xl = ps_weighter.sample_weights  # shape (n_train,) — pass to X-Learner
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
import config

warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────────────────────
# SMD helper
# ─────────────────────────────────────────────────────────────────────────────

def _smd_arm(
    X: np.ndarray,
    feature_names: list,
    t_arr: np.ndarray,
    arm_id: int,
    weights: np.ndarray = None,
) -> pd.Series:
    """
    Compute absolute (weighted) SMD for each feature: arm_id vs control (0).

    Parameters
    ----------
    X            : float array (n, p)  — imputed, ordinal-encoded values
    feature_names: list[str]
    t_arr        : int array (n,)      — treatment IDs
    arm_id       : int                 — non-control arm to compare
    weights      : float array (n,)    — sample weights; None → unweighted

    Returns
    -------
    pd.Series  index=feature_names, values=abs_SMD (float)
    """
    arm_mask  = (t_arr == arm_id)
    ctrl_mask = (t_arr == 0)
    smds = {}

    for j, col in enumerate(feature_names):
        x_t = X[arm_mask,  j]
        x_c = X[ctrl_mask, j]

        if weights is not None:
            w_t = weights[arm_mask]
            w_c = weights[ctrl_mask]
            # Guard against zero-sum weights (can happen with extreme overlap)
            w_t = w_t / w_t.sum() if w_t.sum() > 0 else np.ones_like(w_t) / len(w_t)
            w_c = w_c / w_c.sum() if w_c.sum() > 0 else np.ones_like(w_c) / len(w_c)
            mu_t  = np.dot(w_t, x_t)
            mu_c  = np.dot(w_c, x_c)
            var_t = np.dot(w_t, (x_t - mu_t) ** 2)
            var_c = np.dot(w_c, (x_c - mu_c) ** 2)
        else:
            mu_t,  mu_c  = x_t.mean(),  x_c.mean()
            var_t, var_c = x_t.var(),   x_c.var()

        pooled_sd = np.sqrt((var_t + var_c) / 2 + 1e-12)
        smds[col] = abs(mu_t - mu_c) / pooled_sd

    return pd.Series(smds, name=f'arm_{arm_id}')


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class PropensityWeighter:
    """
    Fits per-arm propensity score models, computes overlap weights, and
    conditionally applies entropy balancing to achieve covariate balance.

    Attributes
    ----------
    sample_weights    : np.ndarray (n,)         final sample weights, mean=1
    propensity_scores : dict {arm_id: (n,)}     P(T=t|X) for all units
    smd_report        : pd.DataFrame            before / after SMD per arm × feature
    ebal_info         : dict {arm_id: {...}}    ebal convergence metadata
    """

    def __init__(self, smd_threshold: float = 0.1):
        self.smd_threshold     = smd_threshold
        self.sample_weights    = None
        self.propensity_scores = {}
        self.smd_report        = None
        self.ebal_info         = {}

        # internals
        self.arm_ids           = []
        self.feature_names     = []
        self._enc              = None
        self._imputer          = None
        self._scaler           = None
        self._ps_models        = {}   # {arm_id: CalibratedClassifierCV}

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------
    def _fit_preprocess(self, X_conf: pd.DataFrame) -> np.ndarray:
        """Ordinal-encode → impute → standardise. Fits and stores transformers."""
        cat_cols = [c for c in X_conf.columns
                    if not pd.api.types.is_numeric_dtype(X_conf[c])]

        X_work = X_conf.copy()
        if cat_cols:
            self._enc = OrdinalEncoder(
                handle_unknown='use_encoded_value', unknown_value=-1
            )
            X_work[cat_cols] = self._enc.fit_transform(
                X_conf[cat_cols].astype(str)
            )
        else:
            self._enc = None

        X_arr = X_work.values.astype(float)
        self._imputer = SimpleImputer(strategy='median')
        X_imp = self._imputer.fit_transform(X_arr)
        self._scaler = StandardScaler()
        return self._scaler.fit_transform(X_imp)

    def _apply_preprocess(self, X_conf: pd.DataFrame) -> np.ndarray:
        """Apply fitted transformers (inference mode)."""
        cat_cols = [c for c in X_conf.columns
                    if not pd.api.types.is_numeric_dtype(X_conf[c])]

        X_work = X_conf.copy()
        if self._enc is not None and cat_cols:
            X_work[cat_cols] = self._enc.transform(
                X_conf[cat_cols].astype(str)
            )

        X_arr = X_work.values.astype(float)
        X_imp = self._imputer.transform(X_arr)
        return self._scaler.transform(X_imp)

    def _raw_encoded(self, X_conf: pd.DataFrame) -> np.ndarray:
        """Ordinal-encode + impute but NO standardisation.
        Used for SMD (interpretable scale) and passed to ebal."""
        cat_cols = [c for c in X_conf.columns
                    if not pd.api.types.is_numeric_dtype(X_conf[c])]

        X_work = X_conf.copy()
        if self._enc is not None and cat_cols:
            X_work[cat_cols] = self._enc.transform(
                X_conf[cat_cols].astype(str)
            )

        X_arr = X_work.values.astype(float)
        return self._imputer.transform(X_arr)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(
        self,
        X_conf: pd.DataFrame,
        treatment,
        y=None,
    ) -> 'PropensityWeighter':
        """
        Fit propensity models, compute overlap weights, conditionally run ebal.

        Parameters
        ----------
        X_conf    : pd.DataFrame  Leshy-confirmed confounders (Step 2c output)
        treatment : array-like    Multi-arm integer IDs (0 = control)
        y         : array-like    Outcome (used by ebal's WLS regression; may be None)

        Returns
        -------
        self  (sample_weights, propensity_scores, smd_report set after return)
        """
        t_arr = np.asarray(treatment, dtype=int)
        n     = len(X_conf)
        self.arm_ids       = sorted(k for k in np.unique(t_arr) if k != 0)
        self.feature_names = X_conf.columns.tolist()
        n_arms             = len(self.arm_ids)
        ctrl_mask          = (t_arr == 0)
        n_ctrl             = ctrl_mask.sum()

        if not self.feature_names:
            print("  PropensityWeighter: no confounders — returning uniform weights.")
            self.sample_weights = np.ones(n)
            self.smd_report     = pd.DataFrame()
            return self

        print(f"\n  Confounders          : {len(self.feature_names)}")
        print(f"  Treatment arms       : {self.arm_ids}")
        print(f"  SMD threshold        : {self.smd_threshold}")
        print(f"  n (training set)     : {n:,}")
        print(f"  n (control)          : {n_ctrl:,}")

        # Preprocessing
        X_std = self._fit_preprocess(X_conf)          # standardised (for PS model)
        X_raw = self._raw_encoded(X_conf)             # imputed, not standardised (for ebal + SMD)

        # Per-arm accumulators
        ctrl_w_acc     = np.zeros(n_ctrl)             # sums refined ctrl weights
        sample_weights = np.ones(n)
        smd_rows       = []

        y_arr = (np.asarray(y, dtype=float) if y is not None
                 else np.zeros(n, dtype=float))

        for arm_id in self.arm_ids:
            arm_name  = config.TREATMENTS.get(arm_id, str(arm_id))
            arm_mask  = (t_arr == arm_id)
            sub_mask  = arm_mask | ctrl_mask          # arm t ∪ control
            sub_idx   = np.where(sub_mask)[0]
            ctrl_idx  = np.where(ctrl_mask)[0]        # global ctrl indices

            X_sub = X_std[sub_mask]
            t_sub = arm_mask[sub_mask].astype(int)    # binary: 1=arm, 0=ctrl
            n_sub = sub_mask.sum()

            print(f"\n  {'─'*56}")
            print(f"  Arm {arm_id} ({arm_name})  vs  control  "
                  f"(n_treated={arm_mask.sum():,}, n_ctrl={n_ctrl:,})")

            # ── 1. Propensity score model ──────────────────────────────
            lr    = LogisticRegression(
                C=1.0, max_iter=1000, solver='lbfgs',
                random_state=config.RANDOM_SEED,
            )
            calib = CalibratedClassifierCV(lr, cv=5, method='sigmoid')
            calib.fit(X_sub, t_sub)
            self._ps_models[arm_id] = calib

            e_sub = np.clip(calib.predict_proba(X_sub)[:, 1], 1e-6, 1 - 1e-6)
            e_all = np.clip(calib.predict_proba(X_std)[:, 1], 1e-6, 1 - 1e-6)
            self.propensity_scores[arm_id] = e_all

            print(f"    PS model  — mean P(T=arm|X):  "
                  f"treated={e_sub[t_sub==1].mean():.3f}  "
                  f"ctrl={e_sub[t_sub==0].mean():.3f}")

            # ── 2. Overlap weights ─────────────────────────────────────
            ow = np.where(t_sub == 1, 1.0 - e_sub, e_sub)

            # Expand to full-n array for SMD (non-subset units get weight 0)
            w_ov = np.zeros(n)
            w_ov[sub_idx] = ow

            # ── 3. SMD: unweighted and after overlap weighting ─────────
            smd_b  = _smd_arm(X_raw, self.feature_names, t_arr, arm_id, weights=None)
            smd_ov = _smd_arm(X_raw, self.feature_names, t_arr, arm_id, weights=w_ov)

            print(f"    SMD (unweighted)    — max={smd_b.max():.4f}  "
                  f"mean={smd_b.mean():.4f}")
            print(f"    SMD (overlap wts)   — max={smd_ov.max():.4f}  "
                  f"mean={smd_ov.mean():.4f}")

            # Control weights so far (overlap)
            ctrl_ow = ow[t_sub == 0]                  # shape (n_ctrl,)
            refined_ctrl_w = ctrl_ow.copy()

            # ── 4. Entropy balancing (conditional) ────────────────────
            ebal_applied   = False
            ebal_converged = False
            ebal_maxdiff   = float('nan')

            if smd_ov.max() > self.smd_threshold:
                print(f"    Max overlap-weighted SMD > {self.smd_threshold}"
                      f" — applying entropy balancing (ebal) ...")
                try:
                    from ebal import ebal_bin

                    X_ebal = X_raw[sub_mask]           # unscaled, ebal does PCA
                    y_sub  = y_arr[sub_mask]

                    eb = ebal_bin(
                        print_level          = -1,
                        effect               = 'ATT',
                        max_iterations       = 500,
                        constraint_tolerance = 1e-4,
                        PCA                  = True,
                    )
                    result = eb.ebalance(
                        Treatment   = t_sub,
                        X           = X_ebal,
                        Y           = y_sub,
                        base_weight = ctrl_ow,
                    )
                    ebal_applied = True

                    if result['converged']:
                        # result['w'] is shape (n_sub,): 1/n_treated for arm,
                        # ebal weights for control.  We only want ctrl weights.
                        refined_ctrl_w = np.asarray(
                            result['w'][t_sub == 0], dtype=float
                        )
                        ebal_converged = True
                        ebal_maxdiff   = float(result['maxdiff'])
                        print(f"    ebal converged  (maxdiff={ebal_maxdiff:.6f})")
                    else:
                        ebal_converged = False
                        print(f"    ebal did NOT converge — keeping overlap weights")

                except Exception as exc:
                    print(f"    ⚠  ebal error: {exc}  — keeping overlap weights")

            self.ebal_info[arm_id] = {
                'applied':   ebal_applied,
                'converged': ebal_converged,
                'maxdiff':   ebal_maxdiff,
            }

            # ── 5. Final SMD ───────────────────────────────────────────
            w_fin = np.zeros(n)
            w_fin[np.where(arm_mask)[0]] = ow[t_sub == 1]
            w_fin[ctrl_idx]              = refined_ctrl_w

            smd_fin = _smd_arm(X_raw, self.feature_names, t_arr, arm_id, weights=w_fin)
            print(f"    SMD (final)         — max={smd_fin.max():.4f}  "
                  f"mean={smd_fin.mean():.4f}"
                  + (" ✓" if smd_fin.max() <= self.smd_threshold else " ✗"))

            # Record SMD for report
            for feat in self.feature_names:
                smd_rows.append({
                    'arm_id':      arm_id,
                    'arm_name':    arm_name,
                    'feature':     feat,
                    'smd_before':  round(float(smd_b[feat]),  4),
                    'smd_overlap': round(float(smd_ov[feat]), 4),
                    'smd_final':   round(float(smd_fin[feat]),4),
                })

            # ── Accumulate weights ─────────────────────────────────────
            treated_in_sub       = (t_sub == 1)
            arm_global_idx       = np.where(arm_mask)[0]
            sample_weights[arm_global_idx] = ow[treated_in_sub]
            ctrl_w_acc          += refined_ctrl_w

        # Average control weights over all arms
        ctrl_global_idx             = np.where(ctrl_mask)[0]
        sample_weights[ctrl_global_idx] = ctrl_w_acc / n_arms

        # Normalise to mean = 1
        sample_weights             /= sample_weights.mean()
        self.sample_weights         = sample_weights
        self.smd_report             = pd.DataFrame(smd_rows)

        print(f"\n  {'─'*56}")
        print(f"  Final weights summary:")
        print(f"    range   : [{sample_weights.min():.4f}, {sample_weights.max():.4f}]")
        print(f"    mean    : {sample_weights.mean():.4f}")
        print(f"    std     : {sample_weights.std():.4f}")

        return self

    # ------------------------------------------------------------------
    # Predict propensity scores on new data
    # ------------------------------------------------------------------
    def predict_propensity(self, X_conf: pd.DataFrame) -> dict:
        """
        Predict propensity scores for new (out-of-sample) data.

        Parameters
        ----------
        X_conf : pd.DataFrame  Must contain the same confounder columns used
                               at fit time.

        Returns
        -------
        dict  {arm_id: np.ndarray (n,)}  P(T=t | X) for each arm
        """
        X_std = self._apply_preprocess(X_conf)
        return {
            arm_id: np.clip(
                self._ps_models[arm_id].predict_proba(X_std)[:, 1],
                1e-6, 1 - 1e-6,
            )
            for arm_id in self.arm_ids
        }

    # ------------------------------------------------------------------
    # Love plots
    # ------------------------------------------------------------------
    def plot_love(self, save_dir: str, file_prefix: str = 'love_plot') -> None:
        """
        Save one horizontal grouped-bar Love plot per treatment arm.

        Each feature gets three bars:
          • Before weighting   (red)
          • After overlap weighting (orange)
          • After entropy balancing (green)

        A dashed vertical line marks the SMD threshold.
        Features are sorted by pre-weighting SMD (largest at top).
        """
        if self.smd_report is None or self.smd_report.empty:
            print("  No SMD data available for Love plots — skipping.")
            return

        os.makedirs(save_dir, exist_ok=True)

        BAR_H  = 0.25
        COLORS = {
            'before':  '#d62728',   # red
            'overlap': '#ff7f0e',   # orange
            'final':   '#2ca02c',   # green
        }
        LABELS = {
            'before':  'Before weighting',
            'overlap': 'After overlap weighting',
            'final':   'After entropy balancing',
        }

        for arm_id in self.arm_ids:
            arm_name = config.TREATMENTS.get(arm_id, str(arm_id))
            arm_df = (
                self.smd_report[self.smd_report['arm_id'] == arm_id]
                .sort_values('smd_before', ascending=True)  # worst balance at top
                .reset_index(drop=True)
            )
            if arm_df.empty:
                continue

            n     = len(arm_df)
            y_pos = np.arange(n)

            fig, ax = plt.subplots(figsize=(9, max(4, n * 0.35 + 1.5)))
            fig.patch.set_facecolor('white')
            ax.set_facecolor('white')

            ax.barh(y_pos + BAR_H, arm_df['smd_before'].values,
                    height=BAR_H, color=COLORS['before'],  label=LABELS['before'],  align='center')
            ax.barh(y_pos,          arm_df['smd_overlap'].values,
                    height=BAR_H, color=COLORS['overlap'], label=LABELS['overlap'], align='center')
            ax.barh(y_pos - BAR_H, arm_df['smd_final'].values,
                    height=BAR_H, color=COLORS['final'],   label=LABELS['final'],   align='center')

            ax.axvline(self.smd_threshold, color='black', linestyle='--',
                       linewidth=1.2, label=f'Threshold ({self.smd_threshold})')

            ax.set_yticks(y_pos)
            ax.set_yticklabels(arm_df['feature'].tolist(), fontsize=8)
            ax.set_xlabel('Absolute Standardized Mean Difference (SMD)', fontsize=11)
            ax.set_title(
                f'Love Plot — Arm {arm_id} ({arm_name}) vs Control',
                fontsize=12, fontweight='bold', pad=10,
            )
            ax.legend(loc='lower right', fontsize=8)
            ax.set_xlim(left=0)
            ax.grid(True, alpha=0.3, axis='x', linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            fig.tight_layout()
            save_path = os.path.join(save_dir, f'{file_prefix}_arm_{arm_id}.png')
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"  Love plot saved: {save_path}")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    def save_report(self, path: str) -> None:
        """Write a text report with PS model summaries and SMD tables."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        lines = [
            "=" * 70,
            "STEP 2d: PROPENSITY WEIGHTING + ENTROPY BALANCING REPORT",
            "=" * 70,
            "",
            f"SMD threshold           : {self.smd_threshold}",
            f"Confirmed confounders   : {len(self.feature_names)}",
            f"Treatment arms          : {self.arm_ids}",
            "",
        ]

        if self.sample_weights is not None:
            lines += [
                "FINAL SAMPLE WEIGHTS",
                f"  range : [{self.sample_weights.min():.4f}, "
                f"{self.sample_weights.max():.4f}]",
                f"  mean  : {self.sample_weights.mean():.4f}",
                f"  std   : {self.sample_weights.std():.4f}",
                "",
            ]

        for arm_id in self.arm_ids:
            arm_name = config.TREATMENTS.get(arm_id, str(arm_id))
            info     = self.ebal_info.get(arm_id, {})
            lines += [
                "-" * 70,
                f"ARM {arm_id} ({arm_name})  vs  Control",
                "-" * 70,
                f"  ebal applied   : {info.get('applied',   False)}",
                f"  ebal converged : {info.get('converged', False)}",
                f"  ebal maxdiff   : {info.get('maxdiff',   float('nan')):.6f}"
                if isinstance(info.get('maxdiff'), float) else "",
                "",
                f"  {'Feature':<50}  {'Before':>8}  {'Overlap':>8}  {'Final':>8}",
                f"  {'-'*50}  {'-'*8}  {'-'*8}  {'-'*8}",
            ]
            if self.smd_report is not None:
                arm_smd = self.smd_report[self.smd_report['arm_id'] == arm_id]
                for _, row in arm_smd.sort_values('smd_final', ascending=False).iterrows():
                    flag = ' ✗' if row['smd_final'] > self.smd_threshold else '  '
                    lines.append(
                        f"  {row['feature']:<50}  "
                        f"{row['smd_before']:>8.4f}  "
                        f"{row['smd_overlap']:>8.4f}  "
                        f"{row['smd_final']:>8.4f}{flag}"
                    )
            lines.append("")

        lines.append("=" * 70)
        with open(path, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"  Step-2d report saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def run_propensity_weighting(
    X,
    treatment,
    confounders: list,
    y=None,
    smd_threshold: float = 0.1,
    save_report_path: str = None,
) -> 'PropensityWeighter':
    """
    Convenience wrapper: fit PropensityWeighter on the confounder subset of X.

    Parameters
    ----------
    X              : pd.DataFrame  Full feature matrix (post Step 1 pruning)
    treatment      : array-like    Multi-arm treatment IDs (0 = control)
    confounders    : list[str]     Column names to use (from Step 2c Leshy)
    y              : array-like    Outcome variable (optional, used by ebal WLS)
    smd_threshold  : float         Max allowed SMD before triggering ebal
    save_report_path : str         If set, write a text report here

    Returns
    -------
    PropensityWeighter  (fitted; .sample_weights, .propensity_scores, .smd_report)
    """
    print(f"\n{'─'*60}")
    print("STEP 2d: PROPENSITY SCORE + OVERLAP WEIGHTING + ENTROPY BALANCING")
    print(f"{'─'*60}")

    if not confounders:
        print("  No confirmed confounders — skipping propensity weighting.")
        print("  Returning uniform sample weights.")
        pw = PropensityWeighter(smd_threshold=smd_threshold)
        pw.arm_ids       = sorted(
            k for k in pd.Series(treatment).unique() if k != 0
        )
        pw.feature_names = []
        pw.sample_weights = np.ones(len(X))
        pw.smd_report     = pd.DataFrame()
        return pw

    # Extract confounder columns that are present in X
    avail = [c for c in confounders if c in X.columns]
    missing = [c for c in confounders if c not in X.columns]
    if missing:
        print(f"  WARNING  {len(missing)} confounder(s) not in X — skipped: {missing}")
    if not avail:
        print("  No available confounders after column check — uniform weights.")
        pw = PropensityWeighter(smd_threshold=smd_threshold)
        pw.sample_weights = np.ones(len(X))
        pw.smd_report     = pd.DataFrame()
        return pw

    X_conf = X[avail]
    pw     = PropensityWeighter(smd_threshold=smd_threshold)
    pw.fit(X_conf, treatment, y=y)

    if save_report_path:
        pw.save_report(save_report_path)

    return pw
