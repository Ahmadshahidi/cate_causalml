"""
Main Pipeline — Offer-Only Uplift Modeling with Scenario Analysis
Treatment arms: Control, $100, $400, $500
remail and stipulation are PREDICTORS (not treatment arms).
stipulation is a 5-level categorical; its cost is zero and it is not toggled in scenarios.

Workflow:
  0. Data generation / loading
  1. Step 1 sieve: variance + correlation pruning
  2. Step 2 sieve: Boruta-SHAP feature selection
     (remail and stipulation are included in the predictor pool)
  3. Model 1: X-Learner (3 offer arms vs. control)
  4. Model 2: Attrition / retention prediction
  5. Model 3: Net value optimization — baseline run
  6. Scenario analysis: run each remail scenario,
     predict counterfactual CATEs, and compare portfolio net values
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import time

import config
from src.data_generation import generate_epsilon_data, save_data
from src.feature_selection.step1_initial_pruning import run_initial_pruning
from src.feature_selection.step2_boruta_shap import run_boruta_shap
from src.models.xlearner_causalml import train_xlearner_causalml
from src.feature_selection.step2d_propensity_weighting import run_propensity_weighting
from src.models.attrition_model import train_attrition_model
from src.models.net_value_strategy import NetValueOptimizer
from src.models.model_registry import save_pipeline
from src.evaluation.evaluate_holdout import evaluate_holdout


def _build_feature_spreadsheet(
    X_all,
    pruner,
    boruta_attrition,
    boruta_psm,
    xlearner_model,
    tau_imp_csv,
    save_path,
):
    """
    Build a master CSV listing every original feature and its status across
    all pipeline stages: Step-1 pruning, attrition Boruta, PSM-Leshy, and
    X-Learner two-stage tau-importance selection.

    Columns
    -------
    feature                  : feature name
    step1_status             : kept / removed_low_variance / removed_high_correlation
    attrition_boruta_status  : confirmed / tentative / rejected / not_evaluated
    attrition_model_selected : True/False (in final attrition feature set)
    psm_leshy_status         : confirmed_confounder / tentative_confounder /
                               rejected / not_evaluated
    psm_confounder           : True/False
    xlearner_tau_gain_stage1 : Stage-1 mean tau XGBoost gain (NaN if not ranked)
    xlearner_tau_rank_stage1 : rank by gain (1 = highest, NaN if not ranked)
    xlearner_final_selected  : True/False (in Stage-2 model feature set)
    xlearner_selection_reason: tau_top10 / psm_confirmed / both / '' (not selected)
    """
    all_features = X_all.columns.tolist()

    removed_var  = set(getattr(pruner, 'removed_variance',   []))
    removed_corr = set(getattr(pruner, 'removed_correlation', []))

    def _step1(f):
        if f in removed_var:  return 'removed_low_variance'
        if f in removed_corr: return 'removed_high_correlation'
        return 'kept'

    att_conf = set(boruta_attrition.confirmed_features)
    att_tent = set(boruta_attrition.tentative_features)
    att_rej  = set(boruta_attrition.rejected_features)
    att_sel  = set(boruta_attrition.selected_features)

    def _att(f):
        if f in att_conf: return 'confirmed'
        if f in att_tent: return 'tentative'
        if f in att_rej:  return 'rejected'
        return 'not_evaluated'

    psm_conf = set(boruta_psm.confirmed_features)
    psm_tent = set(boruta_psm.tentative_features)
    psm_rej  = set(boruta_psm.rejected_features)

    def _psm(f):
        if f in psm_conf: return 'confirmed_confounder'
        if f in psm_tent: return 'tentative_confounder'
        if f in psm_rej:  return 'rejected'
        return 'not_evaluated'

    tau_gain_map = {}
    tau_rank_map = {}
    tau_sel_map  = {}
    if os.path.exists(tau_imp_csv):
        tau_df = pd.read_csv(tau_imp_csv)
        for rank, row in enumerate(tau_df.itertuples(index=False), 1):
            f = row.feature
            tau_gain_map[f] = float(row.tau_importance_gain)
            tau_rank_map[f] = rank
            tau_sel_map[f]  = bool(row.selected)

    xl_final = set(xlearner_model.feature_names if xlearner_model else [])

    rows = []
    for f in all_features:
        s1  = _step1(f)
        att = _att(f) if s1 == 'kept' else 'not_evaluated'
        psm = _psm(f) if s1 == 'kept' else 'not_evaluated'

        gain      = tau_gain_map.get(f, float('nan'))
        rank      = tau_rank_map.get(f, float('nan'))
        final_sel = f in xl_final
        in_top    = tau_sel_map.get(f, False)
        is_psm    = f in psm_conf

        if final_sel:
            reason = 'both' if (in_top and is_psm) else ('psm_confirmed' if is_psm else 'tau_top10')
        else:
            reason = ''

        rows.append({
            'feature':                   f,
            'step1_status':              s1,
            'attrition_boruta_status':   att,
            'attrition_model_selected':  f in att_sel,
            'psm_leshy_status':          psm,
            'psm_confounder':            f in psm_conf,
            'xlearner_tau_gain_stage1':  gain,
            'xlearner_tau_rank_stage1':  rank,
            'xlearner_final_selected':   final_sel,
            'xlearner_selection_reason': reason,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(save_path, index=False)
    print(f"  Feature pipeline spreadsheet saved: {save_path}")
    return out_df


def main():
    print("\n" + "="*70)
    print(" "*10 + "INCREMENTAL CAMPAIGN UPLIFT MODELING")
    print(" "*5 + "Offer-Only Treatment  |  remail & stipulation as predictors")
    print(" "*5 + "(stipulation: 5-level categorical, zero cost, not toggled in scenarios)")
    print(" "*10 + f"({len(config.TREATMENT_COMPONENTS)} arms: "
          f"{len(config.TREATMENT_COMPONENTS)-1} offer arms + control)")
    print("="*70 + "\n")

    start_time = time.time()

    # helper ─────────────────────────────────────────────────────────
    def _step_header(title: str, step_num: int, t_ref: float) -> float:
        """Print a step banner and return the current time as a step clock."""
        elapsed_total = time.time() - t_ref
        print(f"\n{'█'*70}")
        print(f"STEP {step_num}: {title}")
        print(f"  (pipeline elapsed: {elapsed_total:.1f}s)")
        print(f"{'█'*70}")
        return time.time()

    def _step_done(title: str, t_step: float) -> None:
        """Print a step completion banner with elapsed time."""
        elapsed = time.time() - t_step
        print(f"\n  ✓ {title} complete  [{elapsed:.1f}s]")
        print(f"{'─'*70}")
    # ─────────────────────────────────────────────────────────────────

    # ================================================================
    # STEP 0: DATA PREPARATION
    # ================================================================
    t_step = _step_header("DATA PREPARATION", 0, start_time)

    data_path = os.path.join(config.DATA_DIR, config.RAW_DATA_FILE)

    if os.path.exists(data_path):
        print(f"\nLoading existing data from {data_path}...")
        df = pd.read_csv(data_path)
        print(f"Loaded {df.shape[0]:,} samples with {df.shape[1]} columns")

        # If the old 13-arm data is present (treatment IDs > 3),
        # regenerate with the new 4-arm design.
        if df['treatment'].max() > 3:
            print("\n⚠  Saved data has old 13-arm design — regenerating ...")
            df = generate_epsilon_data()
            save_data(df)
        elif not {'stipulation', 'remail'}.issubset(df.columns):
            print("\n⚠  Saved data lacks remail/stipulation columns — regenerating ...")
            df = generate_epsilon_data()
            save_data(df)
        elif config.PROSPECT_ID_COL not in df.columns:
            print(f"\n⚠  Saved data lacks '{config.PROSPECT_ID_COL}' column — regenerating ...")
            df = generate_epsilon_data()
            save_data(df)
    else:
        print("\nGenerating synthetic Epsilon-like data ...")
        df = generate_epsilon_data()
        save_data(df)

    # ------------------------------------------------------------------
    # Split columns:
    #   features  = all columns EXCEPT outcomes and 'offer'
    #               → remail and stipulation ARE included as features
    #                 (stipulation as 5-level categorical, zero cost)
    #   outcomes  = opening_balance, on_book_month9, treatment, treatment_name
    #   'offer'   = excluded (it is directly encoded by the treatment arm ID)
    # ------------------------------------------------------------------
    outcome_cols = ['treatment', 'treatment_name', 'opening_balance', 'on_book_month9']
    exclude_cols = outcome_cols + ['offer', config.PROSPECT_ID_COL]

    # Extract row IDs before building feature matrix
    id_col = (df[config.PROSPECT_ID_COL] if config.PROSPECT_ID_COL in df.columns
              else pd.Series(df.index, name=config.PROSPECT_ID_COL))

    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X           = df[feature_cols]
    y_balance   = df['opening_balance']
    y_attrition = df['on_book_month9']
    treatment   = df['treatment']
    offers_col  = df['offer']
    remail_col  = df['remail']
    stip_col    = df['stipulation']

    print(f"\nData Summary:")
    print(f"  Total samples  : {X.shape[0]:,}")
    print(f"  Feature columns: {X.shape[1]}")
    print(f"  Includes remail      in features: {'remail' in X.columns}")
    print(f"  Includes stipulation in features: {'stipulation' in X.columns}")
    print(f"  Outcome 1 (Opening Balance)  : mean ${y_balance.mean():.2f}, "
          f"std ${y_balance.std():.2f}")
    print(f"  Outcome 2 (On-book Month 9)  : {y_attrition.mean():.1%} retention")

    print(f"\n  Treatment Distribution ({len(config.TREATMENT_COMPONENTS)} arms):")
    for arm_id in sorted(config.TREATMENT_COMPONENTS):
        cnt   = (treatment == arm_id).sum()
        pct   = 100 * cnt / len(treatment)
        offer = config.TREATMENT_COMPONENTS[arm_id]
        print(f"    Arm {arm_id}: {config.TREATMENTS[arm_id]:<12}  "
              f"offer=${offer:<5}  {cnt:>5,} ({pct:>5.1f}%)")

    treated_mask = offers_col > 0
    print(f"\n  Remail (treated prospects):")
    print(f"    Remail=1 : {remail_col[treated_mask].sum():,}  "
          f"({100*remail_col[treated_mask].mean():.1f}%)")
    print(f"\n  Stipulation distribution (all prospects):")
    stip_counts = stip_col.value_counts().reindex(config.STIPULATION_LEVELS, fill_value=0)
    for lvl, cnt in stip_counts.items():
        print(f"    {lvl:<12}: {cnt:,}  ({100*cnt/len(stip_col):.1f}%)")

    _step_done("DATA PREPARATION", t_step)

    # ================================================================
    # STEP 1: INITIAL PRUNING
    # ================================================================
    t_step = _step_header("SIEVE STEP 1 — INITIAL PRUNING  (Variance + Correlation)", 1, start_time)

    step1_report_path = os.path.join(config.ATTRITION_MODEL_RESULTS_DIR, 'step1_pruning_report.txt')
    X_step1, pruner = run_initial_pruning(
        X,
        y=y_balance,
        treatment=treatment,
        save_report_path=step1_report_path,
    )
    print(f"\n  Step 1 Complete: {X.shape[1]}  →  {X_step1.shape[1]} features")
    _step_done("INITIAL PRUNING", t_step)

    # ================================================================
    # STEP 2b: BORUTA-SHAP  —  Attrition target  (→ AttritionModel)
    # ================================================================
    t_step = _step_header(
        "SIEVE STEP 2b — BORUTA-SHAP  (Attrition target → AttritionModel)", '2b', start_time)

    step2_attrition_report_path = os.path.join(
        config.ATTRITION_MODEL_RESULTS_DIR, 'step2_boruta_attrition_report.txt')
    X_attrition, boruta_attrition = run_boruta_shap(
        X_step1,
        y=y_attrition,
        task='classification',
        save_report_path=step2_attrition_report_path,
        top_n=getattr(config, 'BORUTA_ATTRITION_TOP_N', None),
        force_include=getattr(config, 'BORUTA_ATTRITION_FORCE_INCLUDE', []),
    )
    print(f"\n  Step 2b Complete (attrition): "
          f"{X_step1.shape[1]}  →  {X_attrition.shape[1]} features")

    for col in ['remail', 'stipulation']:
        print(f"  {col:>12} in attrition features : {col in X_attrition.columns}")

    _step_done("BORUTA-SHAP FEATURE SELECTION (attrition)", t_step)

    # Sieve summary
    print("\n" + "="*70)
    print("FEATURE SELECTION SIEVE SUMMARY")
    print("="*70)
    print(f"  Original features                    : {X.shape[1]:>6}")
    print(f"  After Step 1 (Pruning)               : {X_step1.shape[1]:>6}  "
          f"({100*X_step1.shape[1]/X.shape[1]:.1f}%)")
    print(f"  After Step 2b (Boruta — attrition)   : {X_attrition.shape[1]:>6}  "
          f"({100*X_attrition.shape[1]/X.shape[1]:.1f}%)")
    print(f"  Attrition total reduction            :   "
          f"{100*(1-X_attrition.shape[1]/X.shape[1]):.1f}%")
    print("="*70)

    attrition_features_path = os.path.join(config.ATTRITION_MODEL_RESULTS_DIR, 'attrition_selected_features.txt')
    with open(attrition_features_path, 'w') as f:
        f.write(f"Attrition Selected Features ({len(X_attrition.columns)}):\n")
        f.write("="*60 + "\n\n")
        for feat in sorted(X_attrition.columns):
            f.write(f"  {feat}\n")
    print(f"  Attrition features saved to: {attrition_features_path}")

    # causalML X-Learner uses X_step1 directly — internal two-stage selection
    # (top-10 by tau importance ∪ PSM-confirmed confounders) reduces the feature
    # pool without a separate balance Boruta pass.
    X_step2 = X_step1

    # ================================================================
    # EVAL HOLD-OUT SPLIT  (post-feature-selection, pre-training)
    # ================================================================
    eval_test_size = getattr(config, 'EVAL_TEST_SIZE', 0.0)
    if eval_test_size > 0:
        print(f"\n  Evaluation hold-out split: {eval_test_size:.0%} test "
              f"(stratified on treatment arm)")
        train_idx, test_idx = train_test_split(
            X_step2.index,
            test_size    = eval_test_size,
            stratify     = treatment.loc[X_step2.index],
            random_state = config.RANDOM_SEED,
        )
        print(f"  Train rows: {len(train_idx):,}   Test rows: {len(test_idx):,}")
        _raw_stem     = os.path.splitext(config.RAW_DATA_FILE)[0]
        _holdout_path = os.path.join(config.TESTING_SETS_DIR, f'holdout_{_raw_stem}.csv')
        df.loc[test_idx].to_csv(_holdout_path, index=False)
        print(f"  Holdout CSV saved: {_holdout_path}")
    else:
        train_idx = X_step2.index
        test_idx  = pd.Index([], dtype=X_step2.index.dtype)

    # ================================================================
    # STEP 2c: PSM-LESHY  — confounder discovery for causalML X-Learner
    # ================================================================
    # Run Leshy with treatment as the target (classification task).
    # Confirmed features predict treatment assignment → likely confounders.
    # They are force-included in the causalML X-Learner regardless of what
    # the tau-model importance ranking says.
    # ================================================================
    t_step = _step_header(
        "STEP 2c — PSM-LESHY  (confounder discovery for causalML X-Learner)",
        '2c', start_time)
    print("\n  Task: classify treatment arm from X_step1 features.")
    print("  Confirmed features predict treatment assignment → confounders.")
    print("  These are force-included in the causalML X-Learner feature set.\n")

    step2c_report_path = os.path.join(config.ATTRITION_MODEL_RESULTS_DIR,
                                       'step2c_psm_leshy_report.txt')
    _, boruta_psm = run_boruta_shap(
        X_step2.loc[train_idx],
        y         = treatment.loc[train_idx],
        task      = 'classification',
        save_report_path = step2c_report_path,
        top_n     = None,        # no floor — we want only genuinely confirmed
        force_include = [],
    )
    psm_leshy_confirmed = boruta_psm.confirmed_features

    print(f"\n  PSM-Leshy confirmed confounders ({len(psm_leshy_confirmed)}):")
    for f in psm_leshy_confirmed:
        print(f"    {f}")
    if not psm_leshy_confirmed:
        print("    (none — no feature significantly predicts treatment assignment)")
    print(f"\n  Report saved: {step2c_report_path}")
    boruta_psm.plot_leshy_hitrates(
        save_dir  = config.ATTRITION_MODEL_RESULTS_DIR,
        title     = 'PSM-Leshy Confounder Discovery  (treatment ~ X)',
        file_stem = 'step2c_psm_leshy_hitrates',
    )
    _step_done("PSM-LESHY", t_step)

    # ================================================================
    # STEP 2d: PROPENSITY SCORE + OVERLAP WEIGHTING + ENTROPY BALANCING
    # ================================================================
    # Fits a calibrated logistic regression on the Step-2c confirmed
    # confounders to estimate P(T=t | X) per arm.  Overlap weights
    # concentrate the analysis on the overlap population.  For any arm
    # where the overlap-weighted SMD still exceeds 0.1, entropy balancing
    # (ebal) refines the control-unit weights to achieve near-exact
    # moment balance.  The final combined weights are used in the
    # X-Learner via weighted bootstrap resampling.
    # ================================================================
    t_step = _step_header(
        "STEP 2d — PROPENSITY SCORE + OVERLAP WEIGHTING + ENTROPY BALANCING",
        '2d', start_time)

    X_for_xlearner = X_step2.loc[train_idx]
    y_for_xlearner = y_balance.loc[train_idx]
    t_for_xlearner = treatment.loc[train_idx]

    step2d_report_path = os.path.join(config.ATTRITION_MODEL_RESULTS_DIR, 'step2d_propensity_report.txt')
    ps_weighter = run_propensity_weighting(
        X            = X_for_xlearner,
        treatment    = t_for_xlearner,
        confounders  = psm_leshy_confirmed,
        y            = y_for_xlearner,
        smd_threshold= 0.1,
        save_report_path = step2d_report_path,
    )
    sample_weight_xl = ps_weighter.sample_weights

    # Save SMD summary CSV
    if not ps_weighter.smd_report.empty:
        smd_csv_path = os.path.join(config.ATTRITION_MODEL_RESULTS_DIR, 'step2d_smd_summary.csv')
        ps_weighter.smd_report.to_csv(smd_csv_path, index=False)
        print(f"\n  SMD summary CSV saved: {smd_csv_path}")

        # Print worst SMD per arm
        print("\n  SMD summary (worst 3 confounders per arm after weighting):")
        for arm_id in ps_weighter.arm_ids:
            sub = ps_weighter.smd_report[ps_weighter.smd_report['arm_id'] == arm_id]
            top3 = sub.nlargest(3, 'smd_final')
            arm_name = config.TREATMENTS.get(arm_id, str(arm_id))
            print(f"    Arm {arm_id} ({arm_name}):")
            for _, row in top3.iterrows():
                flag = ' ✗' if row['smd_final'] > 0.1 else ''
                print(f"      {row['feature']:<45} SMD={row['smd_final']:.4f}{flag}")

    ps_weighter.plot_love(save_dir=config.XLEARNER_MODEL_RESULTS_DIR)
    _step_done("PROPENSITY WEIGHTING", t_step)

    # ================================================================
    # MODEL 1: CAUSALML X-LEARNER
    # ================================================================
    # Two-stage feature selection:
    #   Stage 1 → fit on resampled X_step1 (overlap/ebal-weighted),
    #             extract tau-model importance.
    #   Stage 2 → refit on (top-10 by tau gain) ∪ psm_confirmed.
    # The final model is used for all scoring and evaluations.
    # ================================================================

    t_step = _step_header(
        "MODEL 1 — CAUSALML X-LEARNER  (BaseXRegressor + XGBoost)", 3, start_time)

    xlearner_results_dir = config.XLEARNER_MODEL_RESULTS_DIR
    xlearner_causalml_model, causalml_metrics_df = train_xlearner_causalml(
        X                = X_for_xlearner,
        y                = y_for_xlearner,
        treatment        = t_for_xlearner,
        sample_weight    = sample_weight_xl,      # Step 2d overlap/ebal weights
        ps_weighter      = ps_weighter,           # Step 2d calibrated PS → p= blending
        save_results_dir = xlearner_results_dir,
        psm_confirmed    = psm_leshy_confirmed,   # Step 2c confounders → force-include
        top_n_importance = 10,                    # keep top-10 by tau-model gain
    )
    _step_done("CAUSALML X-LEARNER", t_step)

    # Predict CATEs on all rows (train + test) for combined insights
    cates = xlearner_causalml_model.predict_all_cates(X_step2)

    # ================================================================
    # MODEL 2: ATTRITION PREDICTION
    # ================================================================
    t_step = _step_header("MODEL 2 — ATTRITION PREDICTION MODEL", 4, start_time)

    # NOTE: X_attrition uses features selected against the ATTRITION target
    # (on_book_month9) — a separate Boruta-SHAP run from the balance path.
    # Training is restricted to train_idx rows; predictions run on all rows.
    attrition_model = train_attrition_model(
        X                = X_attrition.loc[train_idx],
        y                = y_attrition.loc[train_idx],
        treatment        = treatment.loc[train_idx],
        save_results_dir = config.ATTRITION_MODEL_RESULTS_DIR,
    )

    retention_proba = attrition_model.predict_proba(X_attrition, treatment=treatment)
    retention_df = pd.DataFrame({
        config.PROSPECT_ID_COL:  id_col.values,
        'retention_probability': retention_proba,
        'predicted_on_book':    (retention_proba >= 0.5).astype(int),
    })
    retention_path = os.path.join(config.XLEARNER_MODEL_RESULTS_DIR, 'retention_predictions.csv')
    retention_df.to_csv(retention_path, index=False)
    print(f"\n  Retention predictions saved to: {retention_path}")
    _step_done("ATTRITION PREDICTION MODEL", t_step)

    # ================================================================
    # COMBINED INSIGHTS
    # ================================================================
    t_step = _step_header("COMBINED INSIGHTS: UPLIFT + RETENTION", '4b', start_time)

    insights = pd.DataFrame({
        config.PROSPECT_ID_COL:      id_col.loc[X_step2.index].values,
        'treatment':                 treatment.values,
        'treatment_name':            df['treatment_name'].values,
        'offer':                     offers_col.values,
        'remail':                    remail_col.values,
        'stipulation':               stip_col.values,
        'opening_balance_actual':    y_balance.values,
        'retention_actual':          y_attrition.values,
        'retention_predicted_proba': retention_proba,
    }, index=X_step2.index)

    # Attach baseline CATE columns
    insights = pd.concat([insights, cates], axis=1)

    # Mark train/test split when EVAL_TEST_SIZE > 0
    if eval_test_size > 0:
        insights['split'] = np.where(insights.index.isin(train_idx), 'train', 'test')

    insights_path = os.path.join(config.XLEARNER_MODEL_RESULTS_DIR, 'combined_insights.csv')
    insights.to_csv(insights_path, index=False)
    print(f"\n  Combined insights saved to: {insights_path}")

    # Save separate train/test sub-files when hold-out split is active
    if eval_test_size > 0:
        train_insights_path = os.path.join(config.XLEARNER_MODEL_RESULTS_DIR, 'combined_insights_train.csv')
        test_insights_path  = os.path.join(config.XLEARNER_MODEL_RESULTS_DIR, 'combined_insights_test.csv')
        insights.loc[train_idx].to_csv(train_insights_path, index=False)
        insights.loc[test_idx].to_csv(test_insights_path,  index=False)
        print(f"  Train insights ({len(train_idx):,} rows): {train_insights_path}")
        print(f"  Test  insights ({len(test_idx):,} rows) : {test_insights_path}")

    # Campaign summary by offer arm
    print("\n" + "="*70)
    print("CAMPAIGN PERFORMANCE SUMMARY  (by offer amount)")
    print("="*70)
    summary = insights.groupby('offer').agg(
        n_prospects               = ('opening_balance_actual', 'count'),
        mean_opening_balance      = ('opening_balance_actual', 'mean'),
        std_opening_balance       = ('opening_balance_actual', 'std'),
        mean_retention_actual     = ('retention_actual', 'mean'),
        mean_retention_predicted  = ('retention_predicted_proba', 'mean'),
    ).round(3)
    print(summary.to_string())

    # Campaign summary by stipulation level × remail (treated prospects)
    print("\n" + "="*70)
    print("CAMPAIGN SUMMARY  (by stipulation level × remail — treated only)")
    print("="*70)
    summary2 = insights[insights['offer'] > 0].groupby(['stipulation', 'remail']).agg(
        n_prospects          = ('opening_balance_actual', 'count'),
        mean_opening_balance = ('opening_balance_actual', 'mean'),
        mean_retention       = ('retention_actual', 'mean'),
    ).round(3)
    print(summary2.to_string())
    _step_done("COMBINED INSIGHTS", t_step)

    # ================================================================
    # MODEL 3: CAUSALML NET-UPLIFT ANALYSIS  (Qini + Decile)
    # ================================================================
    t_step = _step_header(
        "MODEL 3 — CAUSALML NET-UPLIFT ANALYSIS  (Qini + Decile strategy)",
        5, start_time)
    print("\nRunning net-uplift optimisation (P(retention) × CATE − cost)")
    print("using causalML XGBoost CATEs.  Qini ranking and decile targeting")
    print("are computed from the optimal per-prospect net lift.\n")

    _, _, _, _, decile_strat_df = xlearner_causalml_model.evaluate_net_uplift(
        X           = X_step2,
        insights_df = insights,
        save_dir    = xlearner_results_dir,
    )
    _step_done("CAUSALML NET-UPLIFT ANALYSIS", t_step)

    # ================================================================
    # HOLDOUT EVALUATION  (causalML net-uplift on held-out test set)
    # ================================================================
    if eval_test_size > 0:
        t_step = _step_header(
            "HOLDOUT — CAUSALML NET-UPLIFT  (out-of-sample test set)",
            '5e', start_time)
        print(f"\n  Running causalML net-uplift on held-out test set "
              f"({len(test_idx):,} rows) ...")
        xlearner_causalml_model.evaluate_net_uplift(
            X             = X_step2.loc[test_idx],
            insights_df   = insights.loc[test_idx],
            save_dir      = config.TESTING_RESULTS_DIR,
            output_subdir = 'net_uplift_holdout',
        )
        print(f"    causalML holdout outputs saved to: "
              f"{os.path.join(config.TESTING_RESULTS_DIR, 'net_uplift_holdout')}/")
        _step_done("CAUSALML HOLDOUT NET-UPLIFT", t_step)

    optimizer = NetValueOptimizer()

    # ================================================================
    # STEP 4: PER-PROSPECT REMAIL OPTIMIZATION
    # ================================================================
    t_step = _step_header("STEP 4 — PER-PROSPECT REMAIL OPTIMIZATION", 6, start_time)
    print("\nCATEs are predicted under both remail=0 and remail=1.  For each")
    print("prospect the (offer arm, remail flag) combination that maximises")
    print("individual net lift is selected.  This strictly dominates any")
    print("global remail policy.\n")

    remail_opt_df = optimizer.run_remail_optimization(
        X_features     = X_step2,
        insights_df    = insights,
        xlearner_model = xlearner_causalml_model,
        save_dir       = config.XLEARNER_MODEL_RESULTS_DIR,
    )
    remail_opt_path = os.path.join(config.XLEARNER_MODEL_RESULTS_DIR, 'remail_optimization_results.csv')
    _step_done("PER-PROSPECT REMAIL OPTIMIZATION", t_step)

    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    elapsed            = time.time() - start_time
    feature_sheet_path = os.path.join(config.ATTRITION_MODEL_RESULTS_DIR, 'feature_pipeline_summary.csv')

    print("\n" + "="*70)
    print("PIPELINE EXECUTION COMPLETE")
    print("="*70)
    print(f"\n  ✓ Total time : {elapsed:.1f}s  ({elapsed/60:.1f} min)")
    print(f"\n  📁 Results  : {config.RESULTS_DIR}")
    print(f"\n  Key outputs:")
    print(f"    Feature selection reports  :")
    print(f"      {step1_report_path}")
    print(f"      {step2_attrition_report_path}  (attrition -> retention model)")
    print(f"      {step2c_report_path}  (PSM-Leshy confounders)")
    print(f"    Feature pipeline spreadsheet : {feature_sheet_path}")
    print(f"    PSM-Leshy confounder chart   : "
          f"{os.path.join(config.ATTRITION_MODEL_RESULTS_DIR, 'step2c_psm_leshy_hitrates.png')}")
    print(f"    X-Learner importance chart   : "
          f"{os.path.join(xlearner_results_dir, 'xlearner_feature_importance.png')}")
    print(f"    Attrition selected features: {attrition_features_path}")
    print(f"    causalML AUUC metrics      : "
          f"{os.path.join(xlearner_results_dir, 'causalml_auuc_metrics.csv')}")
    print(f"    causalML net-uplift outputs: {os.path.join(xlearner_results_dir, 'net_uplift')}/")
    print(f"    Retention predictions      : {retention_path}")
    print(f"    Combined insights          : {insights_path}")
    print(f"    Remail opt. results        : {remail_opt_path}")
    print(f"    Remail comparison chart    : "
          f"{os.path.join(config.XLEARNER_MODEL_RESULTS_DIR, 'remail_optimization_comparison.png')}")
    print(f"    Remail offer dist. chart   : "
          f"{os.path.join(config.XLEARNER_MODEL_RESULTS_DIR, 'remail_offer_distribution.png')}")

    # Print decile strategy winner
    best_decile_row = decile_strat_df.loc[
        decile_strat_df['total_net_lift'].idxmax()
    ]
    print(f"\n{'='*70}")
    print("DECILE TARGETING STRATEGY SUMMARY")
    print(f"{'='*70}")
    for _, row in decile_strat_df.iterrows():
        print(f"  {row['strategy']}")
        print(f"    Mailed         : {int(row['n_prospects_mailed']):,}  "
              f"({row['pct_population_mailed']:.1f}%)")
        print(f"    Total net lift : ${row['total_net_lift']:,.2f}")
        print(f"    Offer cost     : ${row['total_offer_cost']:,.2f}")
        print(f"    Lift / $ spent : ${row['lift_per_dollar_spent']:.4f}")
    print(f"{'='*70}\n")

    # Remail optimization summary
    n_remail   = int((remail_opt_df['optimal_remail_flag'] == 1).sum())
    pct_r      = 100 * n_remail / len(remail_opt_df)
    total_lift = remail_opt_df['optimal_net_lift'].sum()
    print(f"\n{'='*70}")
    print("PER-PROSPECT REMAIL OPTIMIZATION SUMMARY")
    print(f"{'='*70}")
    print(f"  Remail assigned       : {n_remail:,}  ({pct_r:.1f}% of prospects)")
    print(f"  Total portfolio lift  : ${total_lift:,.2f}")
    print(f"  Avg lift / prospect   : ${remail_opt_df['optimal_net_lift'].mean():,.2f}")
    print(f"{'='*70}\n")

    # ================================================================
    # BUSINESS RECOMMENDATIONS
    # ================================================================
    print("\n" + "="*70)
    print("BUSINESS RECOMMENDATIONS  (top-quartile CATE × retention segments)")
    print("="*70)

    for arm_id in sorted(config.TREATMENT_COMPONENTS.keys()):
        cate_col = f'cate_treatment_{arm_id}'
        if cate_col not in insights.columns:
            continue

        high_cate      = insights[cate_col].quantile(0.75)
        high_retention = insights['retention_predicted_proba'].quantile(0.75)

        seg = (
            (insights[cate_col] >= high_cate) &
            (insights['retention_predicted_proba'] >= high_retention)
        )

        offer = config.TREATMENT_COMPONENTS[arm_id]
        print(f"\n  Arm {arm_id}: {config.TREATMENTS[arm_id]}  (offer=${offer})")
        print(f"    Segment size                 : {seg.sum():,} ({100*seg.mean():.1f}%)")
        print(f"    Avg CATE in segment          : ${insights.loc[seg, cate_col].mean():.2f}")
        print(f"    Avg P(retention) in segment  : "
              f"{insights.loc[seg, 'retention_predicted_proba'].mean():.1%}")
        base_cost = config.OFFER_COST_RATE * offer
        print(f"    Base arm cost                : ${base_cost:.2f}")
        print(f"    → Add remail  (+${config.REMAIL_COST:.2f}): "
              f"total ${base_cost + config.REMAIL_COST:.2f}")
        print(f"    (stipulation cost = $0)")

    print("\n" + "="*70 + "\n")

    # ================================================================
    # FEATURE PIPELINE SPREADSHEET
    # ================================================================
    tau_imp_csv = os.path.join(xlearner_results_dir, 'causalml_tau_feature_importance.csv')
    try:
        _build_feature_spreadsheet(
            X_all             = X,
            pruner            = pruner,
            boruta_attrition  = boruta_attrition,
            boruta_psm        = boruta_psm,
            xlearner_model    = xlearner_causalml_model,
            tau_imp_csv       = tau_imp_csv,
            save_path         = feature_sheet_path,
        )
    except Exception as exc:
        print(f"\n  ⚠  Feature spreadsheet failed: {exc}")

    # ================================================================
    # STEP 5: SAVE MODEL PACKAGE  (for handoff / deployment)
    # ================================================================
    t_step = _step_header("STEP 5 — SAVING MODEL PACKAGE  (for handoff / deployment)", 7, start_time)
    print(f"  Serializing all pipeline artefacts to: {config.MODELS_DIR}\n")

    save_pipeline(
        pruner                  = pruner,
        boruta_attrition        = boruta_attrition,
        xlearner_model          = xlearner_causalml_model,
        attrition_model         = attrition_model,
        attrition_feature_names = X_attrition.columns.tolist(),
        save_dir                = config.MODELS_DIR,
    )

    _step_done("SAVE MODEL PACKAGE", t_step)

    # ================================================================
    # STEP 6: TESTING-SET EVALUATION  (all CSVs in data/testing-sets/)
    # ================================================================
    t_step = _step_header(
        "STEP 6 — TESTING-SET EVALUATION  (data/testing-sets/)",
        6, start_time)

    _testing_csvs = sorted(
        f for f in os.listdir(config.TESTING_SETS_DIR)
        if f.lower().endswith('.csv')
    )

    if _testing_csvs:
        print(f"\n  {len(_testing_csvs)} file(s) found in {config.TESTING_SETS_DIR}:")
        for _csv_file in _testing_csvs:
            _file_stem = os.path.splitext(_csv_file)[0]
            _out_dir   = os.path.join(config.TESTING_RESULTS_DIR, _file_stem)
            os.makedirs(_out_dir, exist_ok=True)
            print(f"\n  Evaluating: {_csv_file}  →  {_out_dir}/")
            _df_eval = pd.read_csv(os.path.join(config.TESTING_SETS_DIR, _csv_file))
            _eval_result = evaluate_holdout(
                df_raw     = _df_eval,
                output_dir = _out_dir,
                models_dir = config.MODELS_DIR,
                label      = '',
            )
            _scored   = _eval_result['scored']
            _xl_feats = xlearner_causalml_model.feature_names
            _X_net    = _scored[[f for f in _xl_feats if f in _scored.columns]]
            xlearner_causalml_model.evaluate_net_uplift(
                X             = _X_net,
                insights_df   = _scored,
                save_dir      = _out_dir,
                output_subdir = 'net_uplift',
            )
            print(f"  ✓ {_file_stem} evaluation complete")
    else:
        print(f"\n  No CSV files in {config.TESTING_SETS_DIR} — skipping.")

    _step_done("TESTING-SET EVALUATION", t_step)

    print(f"\n  To score a new prospect file:")
    print(f"    python src/scoring/score_new_data.py \\")
    print(f"        --input  data/new_prospects.csv \\")
    print(f"        --output results/scored_prospects.csv")
    print(f"\n  Model package directory : {config.MODELS_DIR}")
    print(f"    step1_pruner.joblib              — variance + correlation pruner")
    print(f"    step2_boruta_attrition.joblib     — Boruta-SHAP (attrition target)")
    n_offer_arms = len(config.TREATMENT_COMPONENTS) - 1
    print(f"    xlearner_causalml.joblib          — causalML X-Learner CATE models ({n_offer_arms} arms)")
    print(f"    attrition_model.joblib            — CatBoostClassifier retention predictor")
    print(f"    attrition_feature_names.json      — {len(X_attrition.columns)} attrition features")
    print(f"    pipeline_config.json              — cost params, arm map, decile settings")
    print(f"    MANIFEST.txt                      — human-readable package summary")
    print(f"\n  Step 2d outputs:")
    print(f"    {step2d_report_path}")
    smd_csv_path_ref = os.path.join(config.ATTRITION_MODEL_RESULTS_DIR, 'step2d_smd_summary.csv')
    print(f"    {smd_csv_path_ref}")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
