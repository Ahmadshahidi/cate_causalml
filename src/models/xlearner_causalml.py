"""
X-Learner via causalML (parallel implementation)
==================================================
Uses causalml.inference.meta.BaseXRegressor with XGBoost base learners.

Key differences from xlearner_uplift.py (CatBoost, hand-rolled):
  • Base learner: XGBoost (sklearn-compatible API)
  • Categorical encoding: OrdinalEncoder applied before fit/predict;
    causalML does not pass cat_features to learners.
  • Metrics / plots: causalML native tools —
      auuc_score, qini_score, get_qini, get_cumgain, get_cumlift,
      plot_qini, plot_gain, plot_lift
  • sample_weight: NOT supported by BaseXRegressor.fit(); accepted for
    API compatibility but training proceeds unweighted.

Interface (identical to train_xlearner):
    from src.models.xlearner_causalml import train_xlearner_causalml
    model, metrics_df = train_xlearner_causalml(X, y, treatment, save_results_dir)
    cates = model.predict_all_cates(X_new)   # same column names as XLearnerUplift
"""

import os
import sys
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from causalml.inference.meta import BaseXRegressor
from causalml.metrics import (
    auuc_score,
    qini_score,
    get_qini,
    get_cumgain,
    get_cumlift,
    plot_qini,
    plot_gain,
    plot_lift,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
import config

warnings.filterwarnings('ignore')
logging.getLogger('causalml').setLevel(logging.WARNING)

# Column name used for the predicted CATE inside causalML metric DataFrames.
# Must NOT match any of the reserved causalML column names:
#   outcome_col ('y'), treatment_col ('w'), treatment_effect_col ('tau')
# causalML's get_qini / get_cumgain / get_cumlift treat every column that is
# NOT in [outcome_col, treatment_col, treatment_effect_col] as a model
# prediction to be evaluated. Using a distinct name ensures our CATE ends up
# in model_names rather than being silently excluded.
_MODEL_COL = 'causalml_xlearner'


# ──────────────────────────────────────────────────────────────────────────────
# Main class
# ──────────────────────────────────────────────────────────────────────────────

class XLearnerCausalML:
    """
    Multi-arm X-Learner using causalML's BaseXRegressor with XGBoost base learners.

    Provides:
      - predict_all_cates(X) → same column names as XLearnerUplift
      - compute_metrics_causalml(X, y, treatment) → AUUC + Qini per arm
      - plot_per_arm_curves() → per-arm Qini / cumulative gain / lift PNGs
      - plot_combined_*()    → all-arm overlay charts

    Note: sample_weight is accepted for API compatibility but ignored —
    causalML's BaseXRegressor.fit() does not support sample weighting.
    """

    def __init__(self):
        self.model        = None   # BaseXRegressor
        self.encoder      = None   # OrdinalEncoder for categorical columns
        self.imputer      = None   # SimpleImputer for NaN in numeric columns
        self.cat_columns  = []     # names of categorical columns
        self.num_columns  = []     # names of numeric columns (imputed at inference)
        self.feature_names = []    # ordered list of feature names used in training
        self.arm_ids      = []     # sorted non-control arm IDs, e.g. [1,2,3,4]
        self.ps_weighter  = None   # PropensityWeighter — used for p= at predict time

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------
    def _encode(self, X: pd.DataFrame) -> np.ndarray:
        """
        Encode features for causalML / XGBoost:
          1. Ordinal-encode categorical columns (unseen → -1)
          2. Median-impute ALL numeric columns (handles NaN from raw data and
             avoids the ValueError from causalML's internal LogisticRegressionCV
             propensity model, which does not accept NaN inputs)
          3. Return a guaranteed NaN-free float numpy array
        """
        cat_set = set(self.cat_columns)

        if self.cat_columns:
            encoded_cats = self.encoder.transform(X[self.cat_columns].astype(str))
            cat_col_idx  = {col: i for i, col in enumerate(self.cat_columns)}

        # Always apply imputer to numeric columns — even if no NaN was seen at
        # fit time, this is a no-op; when NaN is present it fills with medians.
        if self.num_columns:
            imputed_nums = self.imputer.transform(
                X[self.num_columns].to_numpy(dtype=float)
            )
            num_col_idx = {col: i for i, col in enumerate(self.num_columns)}

        result = np.empty((len(X), len(self.feature_names)), dtype=float)
        for j, col in enumerate(self.feature_names):
            if col in cat_set:
                result[:, j] = encoded_cats[:, cat_col_idx[col]]
            else:
                result[:, j] = imputed_nums[:, num_col_idx[col]]

        # Hard safety net: causalML's internal LogisticRegressionCV rejects NaN.
        # Replace any residual NaN/Inf with 0 — covers edge cases where the
        # imputer's statistic itself is NaN (e.g. all-NaN column at fit time with
        # certain sklearn versions) or Inf values from numeric overflow.
        nan_or_inf = ~np.isfinite(result)
        if nan_or_inf.any():
            n_bad = int(nan_or_inf.sum())
            bad_col_idx = np.where(nan_or_inf.any(axis=0))[0]
            bad_col_names = [self.feature_names[i] for i in bad_col_idx]
            print(f"\n  INFO: Replacing {n_bad} non-finite values (NaN/Inf) across "
                  f"{len(bad_col_idx)} column(s) with 0: {bad_col_names[:10]}")
            result[nan_or_inf] = 0.0
        return result

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y, treatment,
            sample_weight=None, ps_weighter=None):
        """
        Fit the causalML X-Learner for all treatment arms vs. control (0).

        Parameters
        ----------
        X             : pd.DataFrame
        y             : array-like   Continuous outcome (opening_balance)
        treatment     : array-like   Multi-arm integer IDs (0 = control)
        sample_weight : array-like or None
            Per-sample overlap/ebal weights from Step 2d.
            Applied via weighted bootstrap resampling before fitting —
            balances Stages 1-3 (mu_c, mu_t, tau_c, tau_t model fitting).
            BaseXRegressor.fit() does not accept sample_weight directly.
        ps_weighter   : PropensityWeighter or None
            Fitted Step 2d propensity weighter.  When provided its
            calibrated propensity scores are passed as p= to
            BaseXRegressor.fit(), replacing causalML's internal
            ElasticNet — fixes Stage 4 tau blending.  Must also be
            available at predict time (stored as self.ps_weighter).
        """
        resample_idx = None   # track for p= remapping after resampling

        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=float)
            if w.shape[0] != len(X):
                raise ValueError(
                    f"sample_weight length {w.shape[0]} != X rows {len(X)}"
                )
            w = np.clip(w, 0, None)
            w_sum = w.sum()
            if w_sum <= 0:
                print("  ⚠  sample_weight sums to 0 — ignoring weights.")
            else:
                rng = np.random.default_rng(config.RANDOM_SEED)
                probs = w / w_sum
                resample_idx = rng.choice(len(X), size=len(X), replace=True, p=probs)

                X         = X.iloc[resample_idx].reset_index(drop=True)
                y         = np.asarray(y)[resample_idx]
                treatment = np.asarray(treatment)[resample_idx]

                eff_n = int(round(1.0 / (probs ** 2).sum()))
                print(f"\n  Weighted resampling applied  "
                      f"(effective n ≈ {eff_n:,} / actual n = {len(X):,})")

        self.feature_names = X.columns.tolist()

        # Identify categorical columns — any non-numeric dtype
        # (covers pandas 3.x StringDtype as well as classic object/category)
        self.cat_columns = [
            c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])
        ]

        if self.cat_columns:
            print(f"\n  Categorical columns ({len(self.cat_columns)}): {self.cat_columns}")
            print("  Applying OrdinalEncoder (causalML/XGBoost don't handle cats natively)")
            self.encoder = OrdinalEncoder(
                handle_unknown='use_encoded_value',
                unknown_value=-1,
            )
            self.encoder.fit(X[self.cat_columns].astype(str))

        # Numeric columns: always fit a median imputer.
        # causalML's internal propensity model (LogisticRegressionCV) raises
        # ValueError on NaN inputs. We fit unconditionally so _encode() can
        # always call self.imputer.transform() without conditional logic.
        self.num_columns = [c for c in X.columns if c not in self.cat_columns]
        if self.num_columns:
            n_nan = int(X[self.num_columns].isnull().sum().sum())
            if n_nan > 0:
                n_cols = int(X[self.num_columns].isnull().any().sum())
                print(f"\n  Numeric NaN: {n_nan} values across {n_cols} columns "
                      f"— median-imputed (causalML propensity model requirement)")
            # keep_empty_features=True prevents SimpleImputer from dropping
            # all-NaN columns, which would shrink the output width and cause
            # IndexError in _encode. All-NaN columns are filled with 0.
            self.imputer = SimpleImputer(strategy='median',
                                         keep_empty_features=True)
            self.imputer.fit(X[self.num_columns].to_numpy(dtype=float))

        X_enc = self._encode(X)
        y_arr = np.array(y, dtype=float)
        t_arr = np.array(treatment, dtype=int)
        self.arm_ids = sorted(k for k in np.unique(t_arr) if k != 0)

        if config.LOG_TRANSFORM_TARGET:
            y_arr = np.log1p(y_arr.clip(0))

        learner = XGBRegressor(**config.XGBOOST_PARAMS)

        self.model = BaseXRegressor(
            learner      = learner,
            control_name = 0,
        )

        # Build external propensity dict for BaseXRegressor p= blending
        self.ps_weighter = ps_weighter
        p_fit = None
        has_ps = (
            ps_weighter is not None
            and bool(getattr(ps_weighter, 'propensity_scores', {}))
            and bool(getattr(ps_weighter, 'feature_names', []))
        )
        if has_ps:
            try:
                ps_scores = ps_weighter.propensity_scores  # {arm_id: array (n_orig,)}
                if resample_idx is not None:
                    p_fit = {int(k): v[resample_idx]
                             for k, v in ps_scores.items() if int(k) in self.arm_ids}
                else:
                    p_fit = {int(k): v
                             for k, v in ps_scores.items() if int(k) in self.arm_ids}
                print(f"\n  External propensity scores loaded  "
                      f"(arms: {list(p_fit.keys())}) — replacing causalML internal ElasticNet")
            except Exception as exc:
                print(f"\n  ⚠  Failed to load external propensity scores: {exc}")
                print(f"     Falling back to causalML internal ElasticNet.")
                p_fit = None
                self.ps_weighter = None   # predict must stay consistent

        print(f"\n  Fitting causalML BaseXRegressor (XGBoost base learner)")
        print(f"  Arms     : {self.arm_ids}")
        print(f"  Samples  : {len(X_enc):,}   Features: {X_enc.shape[1]}")
        print(f"  Propensity source : "
              f"{'external calibrated LR (Step 2d)' if p_fit is not None else 'causalML internal ElasticNet'}")
        arm_counts = pd.Series(t_arr).value_counts().sort_index()
        for arm_id, cnt in arm_counts.items():
            print(f"    Arm {arm_id} ({config.TREATMENTS.get(arm_id, arm_id):<10}): {cnt:>6,}")

        self.model.fit(X_enc, t_arr, y_arr, p=p_fit)
        print(f"\n  ✓ causalML X-Learner fit complete")
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------
    def predict_all_cates(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Predict CATEs for all arms.

        Uses the stored ps_weighter (if available) to supply calibrated
        propensity scores as p= to BaseXRegressor.predict(), ensuring the
        same blending weights are used at train and inference time.

        Returns
        -------
        pd.DataFrame  columns: cate_treatment_{arm_id}  (same as XLearnerUplift)
        """
        X_enc = self._encode(X)

        # Rebuild propensity dict for predict-time blending
        p_pred = None
        if self.ps_weighter is not None:
            try:
                conf_cols = [c for c in self.ps_weighter.feature_names
                             if c in X.columns]
                if conf_cols:
                    raw = self.ps_weighter.predict_propensity(X[conf_cols])
                    p_pred = {int(k): v for k, v in raw.items()
                              if int(k) in self.arm_ids}
            except Exception as exc:
                print(f"  ⚠  PS predict failed at inference: {exc}")
                p_pred = None

        cate_array = self.model.predict(X_enc, p=p_pred)   # shape (n_samples, n_arms)

        # Ensure 2-D even for single-arm case
        if cate_array.ndim == 1:
            cate_array = cate_array[:, np.newaxis]

        if config.LOG_TRANSFORM_TARGET:
            cate_array = np.expm1(cate_array)

        # causalML orders columns by sorted(unique non-control arms) = arm_ids
        result = {
            f'cate_treatment_{arm_id}': cate_array[:, i]
            for i, arm_id in enumerate(self.arm_ids)
        }
        return pd.DataFrame(result, index=X.index)

    # ------------------------------------------------------------------
    # Metrics helpers
    # ------------------------------------------------------------------
    def _arm_eval_df(self, y_arr, t_arr, cate_col, arm_id):
        """
        Build a causalML-format DataFrame for one arm vs. control.

        Columns:
          y              — actual outcome
          w              — binary treatment indicator (1 = this arm, 0 = control)
          _MODEL_COL     — predicted CATE (the model being evaluated)

        causalML metric functions (get_qini, get_cumgain, get_cumlift, auuc_score,
        qini_score) treat every column that is NOT outcome_col / treatment_col /
        treatment_effect_col as a model prediction to rank and evaluate. Using
        _MODEL_COL (≠ 'tau') ensures the prediction ends up in model_names and
        is evaluated using actual outcomes rather than silently excluded.
        """
        arm_mask = (t_arr == arm_id)
        sub_mask = arm_mask | (t_arr == 0)

        return pd.DataFrame({
            'y':          y_arr[sub_mask],
            'w':          arm_mask[sub_mask].astype(int),
            _MODEL_COL:   cate_col[sub_mask],
        })

    def predict_cate_scenario(
        self, X: pd.DataFrame, overrides: dict
    ) -> pd.DataFrame:
        """Return predict_all_cates() after overriding specified feature columns.

        Used by NetValueOptimizer.run_remail_optimization() to obtain CATEs
        under counterfactual remail=0 / remail=1 scenarios without re-fitting.
        """
        X_mod = X[self.feature_names].copy()
        for col, val in overrides.items():
            if col in X_mod.columns:
                X_mod[col] = val
        return self.predict_all_cates(X_mod)

    def compute_metrics_causalml(
        self, X: pd.DataFrame, y, treatment
    ) -> pd.DataFrame:
        """
        Compute per-arm AUUC and Qini using causalML's native metrics.

        Returns
        -------
        pd.DataFrame  columns: arm_id, arm_name, auuc, qini
        """
        cates = self.predict_all_cates(X)
        y_arr = np.array(y, dtype=float)
        t_arr = np.array(treatment, dtype=int)
        rows  = []

        for arm_id in self.arm_ids:
            cate_col = cates[f'cate_treatment_{arm_id}'].values
            df_arm   = self._arm_eval_df(y_arr, t_arr, cate_col, arm_id)

            try:
                # Pass only outcome_col and treatment_col — the default
                # treatment_effect_col='tau' is not in df_arm, so causalML
                # uses actual outcomes for evaluation (real-data mode).
                # Both functions return a Series indexed by model column name;
                # we extract the scalar for _MODEL_COL.
                auuc_series = auuc_score(
                    df_arm, outcome_col='y', treatment_col='w', normalize=True,
                )
                qini_series = qini_score(
                    df_arm, outcome_col='y', treatment_col='w', normalize=True,
                )
                auuc = float(auuc_series[_MODEL_COL])
                qini = float(qini_series[_MODEL_COL])
            except Exception as exc:
                print(f"  ⚠  causalML metrics error for arm {arm_id}: {exc}")
                auuc = qini = float('nan')

            rows.append({
                'arm_id':   arm_id,
                'arm_name': config.TREATMENTS[arm_id],
                'auuc':     auuc,
                'qini':     qini,
            })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Per-arm curve plots (Qini / cumulative gain / lift)
    # ------------------------------------------------------------------
    def plot_per_arm_curves(
        self, X: pd.DataFrame, y, treatment, save_dir: str
    ):
        """
        For each arm: compute and save Qini, cumulative gain, and
        cumulative lift curves using causalML tools.

        Saves per arm (k):
          causalml_qini_arm_{k}.csv / .png
          causalml_gain_arm_{k}.csv / .png
          causalml_lift_arm_{k}.csv / .png
        """
        os.makedirs(save_dir, exist_ok=True)
        cates = self.predict_all_cates(X)
        y_arr = np.array(y, dtype=float)
        t_arr = np.array(treatment, dtype=int)

        for arm_id in self.arm_ids:
            arm_name = config.TREATMENTS[arm_id]
            cate_col = cates[f'cate_treatment_{arm_id}'].values
            df_arm   = self._arm_eval_df(y_arr, t_arr, cate_col, arm_id)

            prefix = os.path.join(save_dir, f'causalml_{{type}}_arm_{arm_id}')

            # ── Qini ──
            # get_qini: saves CSV of the curve data.
            # plot_qini: expects the ORIGINAL df_arm (y/w/model cols) — it calls
            #   get_qini internally. Passing the curve DataFrame would re-trigger
            #   the assertion and fail.
            try:
                get_qini(df_arm, outcome_col='y', treatment_col='w',
                         normalize=False).to_csv(prefix.format(type='qini') + '.csv')
                ax = plot_qini(df_arm, figsize=(7, 5))
                ax.set_title(f'Qini — Arm {arm_id} ({arm_name})',
                             fontsize=12, fontweight='bold')
                ax.get_figure().tight_layout()
                ax.get_figure().savefig(prefix.format(type='qini') + '.png',
                                        dpi=150, bbox_inches='tight')
                plt.close('all')
            except Exception as exc:
                print(f"  ⚠  Qini failed for arm {arm_id}: {exc}")

            # ── Cumulative gain ──
            try:
                get_cumgain(df_arm, outcome_col='y', treatment_col='w',
                            normalize=False).to_csv(prefix.format(type='gain') + '.csv')
                plot_gain(df_arm, figsize=(7, 5))
                plt.title(f'Cumulative Gain — Arm {arm_id} ({arm_name})',
                          fontsize=12, fontweight='bold')
                plt.tight_layout()
                plt.savefig(prefix.format(type='gain') + '.png',
                            dpi=150, bbox_inches='tight')
                plt.close('all')
            except Exception as exc:
                print(f"  ⚠  Cumulative gain failed for arm {arm_id}: {exc}")

            # ── Cumulative lift ──
            try:
                get_cumlift(df_arm, outcome_col='y',
                            treatment_col='w').to_csv(prefix.format(type='lift') + '.csv')
                plot_lift(df_arm, figsize=(7, 5))
                plt.title(f'Cumulative Lift — Arm {arm_id} ({arm_name})',
                          fontsize=12, fontweight='bold')
                plt.tight_layout()
                plt.savefig(prefix.format(type='lift') + '.png',
                            dpi=150, bbox_inches='tight')
                plt.close('all')
            except Exception as exc:
                print(f"  ⚠  Cumulative lift failed for arm {arm_id}: {exc}")

        print(f"  Per-arm curve plots saved to: {save_dir}")

    # ------------------------------------------------------------------
    # Combined overlay charts (all arms on one figure)
    # ------------------------------------------------------------------
    def _plot_combined(
        self, X, y, treatment, curve_fn,
        ylabel, title_prefix, file_stem, save_dir,
    ):
        """
        Generic helper for combined (all-arm) overlay charts.
        get_qini / get_cumgain / get_cumlift all share the same signature:
          fn(df, outcome_col, treatment_col, treatment_effect_col, ...)
        """
        os.makedirs(save_dir, exist_ok=True)
        cates = self.predict_all_cates(X)
        y_arr = np.array(y, dtype=float)
        t_arr = np.array(treatment, dtype=int)
        n     = len(self.arm_ids)

        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)

        for col_idx, arm_id in enumerate(self.arm_ids):
            arm_name = config.TREATMENTS[arm_id]
            cate_col = cates[f'cate_treatment_{arm_id}'].values
            df_arm   = self._arm_eval_df(y_arr, t_arr, cate_col, arm_id)
            ax       = axes[0, col_idx]

            try:
                curve_df = curve_fn(df_arm, outcome_col='y', treatment_col='w')
                for c in curve_df.columns:
                    ax.plot(curve_df.index, curve_df[c], label=c,
                            linewidth=2, linestyle='--' if c == 'Random' else '-')
            except Exception as exc:
                ax.text(0.5, 0.5, str(exc), transform=ax.transAxes,
                        ha='center', va='center', fontsize=8, color='red')

            ax.set_title(f'Arm {arm_id}: {arm_name}', fontsize=11, fontweight='bold')
            ax.set_xlabel('Population % Targeted', fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        fig.suptitle(f'causalML {title_prefix} — All Arms',
                     fontsize=14, fontweight='bold')
        fig.tight_layout()
        save_path = os.path.join(save_dir, f'{file_stem}.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  {title_prefix} chart saved: {save_path}")

    def plot_combined_qini(self, X, y, treatment, save_dir):
        """All-arm Qini overlay chart using causalML's get_qini."""
        self._plot_combined(
            X, y, treatment, curve_fn=get_qini,
            ylabel='Qini Value', title_prefix='Qini Curves',
            file_stem='causalml_qini_curves', save_dir=save_dir,
        )

    def plot_combined_gain(self, X, y, treatment, save_dir):
        """All-arm cumulative gain chart using causalML's get_cumgain."""
        self._plot_combined(
            X, y, treatment, curve_fn=get_cumgain,
            ylabel='Cumulative Gain', title_prefix='Cumulative Gain',
            file_stem='causalml_gain_curves', save_dir=save_dir,
        )

    def plot_combined_lift(self, X, y, treatment, save_dir):
        """All-arm cumulative lift chart using causalML's get_cumlift."""
        self._plot_combined(
            X, y, treatment, curve_fn=get_cumlift,
            ylabel='Cumulative Lift', title_prefix='Cumulative Lift',
            file_stem='causalml_lift_curves', save_dir=save_dir,
        )

    def evaluate_net_uplift(
        self,
        X: pd.DataFrame,
        insights_df: pd.DataFrame,
        save_dir: str = None,
        output_subdir: str = 'net_uplift',
    ):
        """
        Net-uplift analysis using causalML CATEs.

        Predicts CATEs from the fitted causalML X-Learner, then runs the
        full NetValueOptimizer pipeline — net-uplift computation, optimal
        offer assignment, Qini curve + AUUC (ranked by net uplift), and
        decile targeting strategy — substituting causalML CATEs for the
        custom CatBoost CATEs.

        Parameters
        ----------
        X             : pd.DataFrame  Feature matrix (same columns as fit).
        insights_df   : pd.DataFrame  Must contain retention_predicted_proba.
                                      Any existing cate_treatment_* columns are
                                      replaced with causalML predictions.
        save_dir      : str           Parent directory for outputs.
        output_subdir : str           Subfolder name inside save_dir.
                                      Default 'net_uplift'; use e.g.
                                      'net_uplift_holdout' for test-set runs.

        Returns
        -------
        (results_df, comp_df, qini_data, auuc_metrics, decile_strat_df)
        """
        from src.models.net_value_strategy import NetValueOptimizer

        print("\n" + "="*60)
        print("CAUSALML NET-UPLIFT ANALYSIS")
        print("="*60)
        print("  Predicting CATEs via causalML XGBoost X-Learner ...")

        cate_df = self.predict_all_cates(X)

        out_dir = os.path.join(save_dir or '.', output_subdir)
        os.makedirs(out_dir, exist_ok=True)

        optimizer = NetValueOptimizer()
        results_df, comp_df, qini_data, auuc_metrics = optimizer.generate_full_report(
            df       = insights_df,
            save_dir = out_dir,
            cate_df  = cate_df,
        )

        decile_strat_df, _ = optimizer.evaluate_decile_targeting_strategy(
            df            = results_df,
            n_deciles     = 10,
            top_n_deciles = 3,
            save_dir      = out_dir,
        )

        print("\n  causalML Net-Uplift AUUC Summary:")
        print(f"    AUUC (area)       : ${auuc_metrics['AUUC']:,.2f}")
        print(f"    AUUC Lift         : ${auuc_metrics['AUUC_lift']:,.2f}")
        print(f"    Normalised AUUC   : {auuc_metrics['AUUC_normalized']:.2f}x")
        print(f"    Outputs saved to  : {out_dir}")
        print("="*60 + "\n")

        return results_df, comp_df, qini_data, auuc_metrics, decile_strat_df

    def get_feature_importances(self) -> pd.Series:
        """
        Feature importances for treatment-effect drivers — tau models only.

        Uses XGBoost's native feature_importances_ (gain-based) averaged
        across models_tau_c and models_tau_t — the two sub-models inside
        BaseXRegressor that directly estimate the CATE (τ).

        The outcome models (models_mu_c, models_mu_t) are intentionally
        excluded.  Those capture what predicts the outcome level, which is
        NOT the same as what moderates the treatment effect.  Including them
        would bias selection toward outcome confounders rather than effect
        moderators — the opposite of what uplift variable selection needs.

        This matches the spirit of causalML's get_importance() method, which
        targets τ learners for importance derivation.

        Returns
        -------
        pd.Series  index=feature names, values=mean gain across all tau
                   sub-models (arms × {tau_c, tau_t}), sorted descending.

        Raises RuntimeError if the model is not fitted or no tau sub-model
        exposes feature_importances_.
        """
        if self.model is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        n     = len(self.feature_names)
        total = np.zeros(n, dtype=float)
        count = 0

        for attr in ('models_tau_c', 'models_tau_t'):
            container = getattr(self.model, attr, None)
            if not isinstance(container, dict):
                continue
            for sub_model in container.values():
                fi = getattr(sub_model, 'feature_importances_', None)
                if fi is not None and len(fi) == n:
                    total += np.asarray(fi, dtype=float)
                    count += 1

        if count == 0:
            raise RuntimeError(
                "No feature_importances_ found in models_tau_c / models_tau_t. "
                "Ensure the model is fitted with XGBoost base learners."
            )

        return (
            pd.Series(total / count, index=self.feature_names)
            .sort_values(ascending=False)
        )

    def plot_feature_importances(
        self, save_dir: str, top_n: int = 30, psm_confirmed: list = None
    ):
        """
        Horizontal bar chart of tau-model feature importances (XGBoost gain).

        PSM-confirmed confounders are highlighted in orange so they stand out
        from purely tau-importance-selected features.

        Parameters
        ----------
        save_dir      : directory to write the PNG
        top_n         : how many top features to show (default 30)
        psm_confirmed : list of confounder names from PSM-Leshy step
        """
        os.makedirs(save_dir, exist_ok=True)
        try:
            importances = self.get_feature_importances()
        except RuntimeError as exc:
            print(f"  ⚠  Cannot plot feature importances: {exc}")
            return

        top_imp = importances.head(top_n)
        psm_set = set(psm_confirmed or [])
        n       = len(top_imp)

        # Reverse so highest importance appears at the top of the chart
        feats = top_imp.index.tolist()[::-1]
        vals  = top_imp.values[::-1]

        cmap   = plt.get_cmap('viridis')
        colors = [
            '#e67e22' if f in psm_set
            else cmap(0.85 - 0.55 * i / max(n - 1, 1))
            for i, f in enumerate(feats)
        ]

        fig, ax = plt.subplots(figsize=(11, max(6, n * 0.40)))
        y_pos   = np.arange(n)

        ax.barh(y_pos, vals, color=colors, alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feats, fontsize=9)
        ax.set_xlabel('Mean τ-model XGBoost Gain (avg across arms × {τ_c, τ_t})',
                      fontsize=10)
        ax.set_title(f'X-Learner τ-Model Feature Importances  (top {n})',
                     fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        max_val = float(vals.max()) if len(vals) else 1.0
        for bar, val in zip(ax.patches, vals):
            ax.text(
                bar.get_width() + max_val * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.5f}', va='center', ha='left', fontsize=7,
            )

        if psm_set and any(f in psm_set for f in feats):
            from matplotlib.patches import Patch
            legend_elems = [
                Patch(facecolor='#e67e22', alpha=0.85,
                      label='PSM-confirmed confounder'),
                Patch(facecolor=cmap(0.65), alpha=0.85,
                      label='τ-importance selected'),
            ]
            ax.legend(handles=legend_elems, fontsize=9, loc='lower right')

        fig.tight_layout()
        save_path = os.path.join(save_dir, 'xlearner_feature_importance.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Feature importance chart saved: {save_path}")

    def plot_auuc_bar(self, metrics_df: pd.DataFrame, save_dir: str):
        """Bar chart of AUUC and Qini per arm."""
        os.makedirs(save_dir, exist_ok=True)
        cmap = plt.get_cmap('tab10')
        n    = len(metrics_df)

        fig, axes = plt.subplots(1, 2, figsize=(max(10, n * 2.5), 5))
        x = np.arange(n)
        w = 0.6

        for ax, col, label in [
            (axes[0], 'auuc', 'Normalized AUUC'),
            (axes[1], 'qini', 'Normalized Qini'),
        ]:
            vals  = metrics_df[col].tolist()
            bars  = ax.bar(x, vals, w,
                           color=[cmap(i) for i in range(n)], alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels(metrics_df['arm_name'].tolist(), fontsize=10)
            ax.set_ylabel(label, fontsize=11)
            ax.set_title(f'causalML {label} by Arm',
                         fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f'{val:.4f}', ha='center', va='bottom', fontsize=9)

        fig.tight_layout()
        save_path = os.path.join(save_dir, 'causalml_auuc_comparison.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  AUUC/Qini bar chart saved: {save_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Side-by-side comparison helper (called from pipeline.py)
# ──────────────────────────────────────────────────────────────────────────────

def save_auuc_comparison(
    custom_auuc_df: pd.DataFrame,
    causalml_metrics_df: pd.DataFrame,
    save_dir: str,
):
    """
    Save a grouped bar chart + CSV comparing the custom CatBoost X-Learner
    (auuc_norm from auuc_df) against the causalML XGBoost X-Learner (auuc).

    Parameters
    ----------
    custom_auuc_df    : auuc_df returned by train_xlearner()
                        expected columns: arm_id, arm_name, auuc_norm
    causalml_metrics_df : metrics_df returned by train_xlearner_causalml()
                          expected columns: arm_id, arm_name, auuc, qini
    save_dir          : directory to write outputs
    """
    os.makedirs(save_dir, exist_ok=True)

    compare_df = (
        custom_auuc_df[['arm_id', 'arm_name', 'auuc_norm']]
        .merge(
            causalml_metrics_df[['arm_id', 'auuc', 'qini']],
            on='arm_id',
        )
        .rename(columns={
            'auuc_norm': 'custom_catboost_auuc_norm',
            'auuc':      'causalml_xgboost_auuc',
            'qini':      'causalml_xgboost_qini',
        })
    )

    csv_path = os.path.join(save_dir, 'auuc_comparison_both.csv')
    compare_df.to_csv(csv_path, index=False)

    arm_names = compare_df['arm_name'].tolist()
    x = np.arange(len(arm_names))
    w = 0.35

    fig, ax = plt.subplots(figsize=(max(9, len(arm_names) * 2.5), 5))
    b1 = ax.bar(x - w / 2, compare_df['custom_catboost_auuc_norm'], w,
                label='Custom — CatBoost (normalized AUUC lift)',
                color='steelblue', alpha=0.85)
    b2 = ax.bar(x + w / 2, compare_df['causalml_xgboost_auuc'], w,
                label='causalML — XGBoost (normalized AUUC)',
                color='coral', alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(arm_names, fontsize=11)
    ax.set_ylabel('Normalized AUUC', fontsize=11)
    ax.set_title('AUUC Comparison: Custom CatBoost vs. causalML XGBoost',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    for bar in (*b1, *b2):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f'{bar.get_height():.4f}',
                ha='center', va='bottom', fontsize=8)

    fig.tight_layout()
    img_path = os.path.join(save_dir, 'auuc_comparison_both.png')
    fig.savefig(img_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Side-by-side AUUC comparison:")
    print(f"    {csv_path}")
    print(f"    {img_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Public API  (mirrors train_xlearner signature)
# ──────────────────────────────────────────────────────────────────────────────

def train_xlearner_causalml(
    X: pd.DataFrame,
    y,
    treatment,
    sample_weight=None,
    save_results_dir: str = None,
    psm_confirmed: list = None,
    top_n_importance: int = None,
    ps_weighter=None,
) -> tuple:
    """
    Train the causalML X-Learner uplift model, optionally with two-stage
    feature selection driven by tau-model importance + PSM-confirmed variables.

    Parameters
    ----------
    X                : pd.DataFrame   Boruta-SHAP selected features
    y                : array-like     Continuous outcome (opening_balance)
    treatment        : array-like     Multi-arm treatment IDs (0 = control)
    sample_weight    : array-like or None
        Overlap/ebal weights from Step 2d.  Applied via weighted bootstrap
        resampling to balance Stages 1-3 (mu/tau model fitting).
    save_results_dir : str            If provided, save all outputs here.
    ps_weighter      : PropensityWeighter or None
        Fitted Step 2d weighter.  Its calibrated propensity scores are
        passed as p= to BaseXRegressor (Stages 1 and 2), replacing
        causalML's internal ElasticNet for the tau-blending step.
    psm_confirmed    : list[str]      Variables confirmed by PSM-Leshy
        (predict treatment assignment → likely confounders).  Force-included
        in the final feature set regardless of tau importance rank.
    top_n_importance : int            If set, keep only the top-N features
        by causalML tau-model importance (gain).  PSM-confirmed features are
        added on top, so the final set is top_n ∪ psm_confirmed.
        When None, no importance-based pruning is applied.

    Two-stage behaviour
    -------------------
    When top_n_importance or psm_confirmed is supplied:
      Stage 1 — fit on all X, extract tau-model importance.
      Stage 2 — refit on (top_n_importance features) ∪ psm_confirmed.
    The stage-2 model is returned and used for all downstream steps.

    Returns
    -------
    (XLearnerCausalML, metrics_df)
        XLearnerCausalML : fitted model  (stage-2 if two-stage, else stage-1)
        metrics_df       : pd.DataFrame  arm_id, arm_name, auuc, qini
    """
    two_stage = (top_n_importance is not None) or bool(psm_confirmed)

    print("\n" + "="*60)
    print("CAUSALML X-LEARNER  (BaseXRegressor + XGBoost base learners)")
    if two_stage:
        print("  Mode: TWO-STAGE  (tau importance + PSM-confirmed selection)")
    print("="*60)
    print(f"\n  Samples  : {len(X):,}")
    print(f"  Features : {X.shape[1]}")

    # ── Stage 1 ───────────────────────────────────────────────────────────
    model = XLearnerCausalML()
    model.fit(X, y, treatment, sample_weight=sample_weight, ps_weighter=ps_weighter)

    # ── Optional two-stage feature selection ──────────────────────────────
    if two_stage:
        print(f"\n{'─'*60}")
        print("  FEATURE SELECTION  (tau-model importance, causalML)")
        print(f"{'─'*60}")

        selected_features = X.columns.tolist()   # fallback: all features
        importances       = None

        try:
            importances = model.get_feature_importances()   # tau models only

            top_n = min(
                top_n_importance if top_n_importance is not None else len(importances),
                len(importances),
            )
            top_feats = importances.head(top_n).index.tolist()

            # PSM-confirmed: intersect with available columns, then union
            confirmed_available = [
                f for f in (psm_confirmed or []) if f in X.columns
            ]
            confirmed_new = [f for f in confirmed_available if f not in top_feats]

            selected_features = top_feats + confirmed_new

            print(f"\n  Stage-1 importance (tau models, top {top_n}):")
            for rank, (feat, imp) in enumerate(
                importances.head(top_n).items(), start=1
            ):
                marker = '*' if feat in confirmed_available else ' '
                print(f"    {rank:>2}. {marker} {feat:<45}  gain={imp:.6f}")

            if confirmed_new:
                print(f"\n  PSM-confirmed added (not in top-{top_n}):")
                for f in confirmed_new:
                    print(f"       + {f}")

            print(f"\n  Final feature set: {len(selected_features)} features")

            if save_results_dir:
                os.makedirs(save_results_dir, exist_ok=True)
                imp_df = (
                    importances
                    .to_frame('tau_importance_gain')
                    .reset_index()
                    .rename(columns={'index': 'feature'})
                )
                imp_df['selected']      = imp_df['feature'].isin(selected_features)
                imp_df['psm_confirmed'] = imp_df['feature'].isin(confirmed_available)
                imp_path = os.path.join(save_results_dir,
                                        'causalml_tau_feature_importance.csv')
                imp_df.to_csv(imp_path, index=False)
                print(f"  Importance CSV: {imp_path}")

        except Exception as exc:
            print(f"\n  WARNING  Feature selection failed: {exc}")
            print(f"  Proceeding with all {X.shape[1]} features.")

        # ── Stage 2 ───────────────────────────────────────────────────────
        print(f"\n  Stage 2: refitting on {len(selected_features)} features ...")
        model2 = XLearnerCausalML()
        model2.fit(
            X[selected_features], y, treatment,
            sample_weight=sample_weight, ps_weighter=ps_weighter,
        )
        model = model2
        print(f"  ✓ Stage-2 fit complete")

    # ── Metrics ───────────────────────────────────────────────────────────
    print(f"\n  Computing causalML metrics (AUUC + Qini per arm) ...")
    metrics_df = model.compute_metrics_causalml(
        X[model.feature_names], y, treatment
    )

    print(f"\n  causalML Metrics Summary:")
    for _, row in metrics_df.iterrows():
        print(f"    Arm {int(row['arm_id'])} ({row['arm_name']:<8}):  "
              f"AUUC={row['auuc']:.4f}  Qini={row['qini']:.4f}")

    if save_results_dir:
        os.makedirs(save_results_dir, exist_ok=True)

        metrics_path = os.path.join(save_results_dir, 'causalml_auuc_metrics.csv')
        metrics_df.to_csv(metrics_path, index=False)
        print(f"\n  Metrics CSV saved: {metrics_path}")

        X_model = X[model.feature_names]
        model.plot_per_arm_curves(X_model, y, treatment, save_dir=save_results_dir)
        model.plot_combined_qini(X_model, y, treatment,  save_dir=save_results_dir)
        model.plot_combined_gain(X_model, y, treatment,  save_dir=save_results_dir)
        model.plot_combined_lift(X_model, y, treatment,  save_dir=save_results_dir)
        model.plot_auuc_bar(metrics_df,                  save_dir=save_results_dir)
        model.plot_feature_importances(
            save_dir=save_results_dir, top_n=30,
            psm_confirmed=list(psm_confirmed or []),
        )

    print("="*60 + "\n")
    return model, metrics_df
