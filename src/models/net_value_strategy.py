"""
Net Lift Strategy for Optimal Offer Assignment — Offer-Only Treatment Design
Offers: $100, $400, $500  + Control

Net Lift per arm = P(on_book) × CATE
                 − OFFER_COST_RATE × offer
                 − REMAIL_COST     × scenario['remail']

Net lift is the *incremental* portfolio value of choosing an offer arm vs
the no-offer control.  It does NOT depend on the (unobserved-in-production)
opening balance baseline — the baseline cancels when we subtract the
control net value from the arm's net value.  By construction the control's
net lift is identically zero, so optimal-arm selection reduces to picking
the arm with the largest non-negative net lift.

remail is toggled via OPTIMIZATION_SCENARIOS in config.py.
stipulation is a 5-level categorical predictor with zero cost; it is not
toggled in scenarios.  For each scenario the model predicts counterfactual
CATEs (remail feature override) and computes scenario-adjusted costs.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import integrate
import os
import sys
import time
try:
    from tqdm import tqdm as _tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config


# ------------------------------------------------------------------
# Arm cost helpers
# ------------------------------------------------------------------

def _arm_base_cost(arm_id: int) -> float:
    """Offer-only base cost for an arm (no remail / stipulation)."""
    offer = config.TREATMENT_COMPONENTS[arm_id]
    return config.OFFER_COST_RATE * offer


def _scenario_extra_cost(scenario: dict) -> float:
    """Additional cost from remail flag in a scenario (stipulation cost is zero)."""
    return config.REMAIL_COST * scenario.get('remail', 0)


def _arm_cost(arm_id: int, scenario: dict = None) -> float:
    """Total arm cost for a given scenario (or base cost if no scenario)."""
    base = _arm_base_cost(arm_id)
    if scenario:
        base += _scenario_extra_cost(scenario)
    return base


class NetValueOptimizer:
    """
    Optimize offer assignment based on net-lift maximization.

    Net Lift = P(retention) × CATE − Cost(arm, scenario)

    Net lift is the incremental portfolio value of an offer relative to
    the no-offer control; the (unobserved-in-production) opening balance
    baseline cancels out.  Control's net lift is identically zero.

    Usage:
        # Single run (observed features / no scenario override):
        optimizer.generate_full_report(insights_df, save_dir=...)

        # Scenario analysis (remail ON / OFF):
        optimizer.run_all_scenarios(X_features, insights_df, xlearner_model, save_dir=...)
    """

    def __init__(self):
        self.results_df = None

    # ------------------------------------------------------------------
    # STEP 1: Net Lift Computation
    # ------------------------------------------------------------------
    def compute_net_lifts(self, df, cate_df=None, scenario=None,
                          retention_col='retention_predicted_proba'):
        """
        Compute net lift for every prospect under every arm.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain retention_predicted_proba and CATE columns.
            Opening-balance baseline is NOT required.
        cate_df : pd.DataFrame, optional
            CATE columns (cate_treatment_{arm_id}).  If None, the columns
            are read from df directly.
        scenario : dict, optional
            {'remail': 0/1}
            When supplied, arm costs include remail charge.
        retention_col : str

        Returns
        -------
        pd.DataFrame  (copy of df with net_lift_arm_{arm_id} columns)
        """
        print("\n" + "="*60)
        if scenario:
            scen_label = ', '.join(f"{k}={v}" for k, v in scenario.items())
            print(f"NET LIFT COMPUTATION  (Scenario: {scen_label})")
        else:
            print("NET LIFT COMPUTATION  (Observed features)")
        print("="*60)

        df = df.copy()
        if cate_df is not None:
            # Merge scenario CATEs in
            for col in cate_df.columns:
                df[col] = cate_df[col].values

        p_ret = df[retention_col]

        for arm_id, offer in config.TREATMENT_COMPONENTS.items():
            if arm_id == 0:
                # Control: no offer, no CATE — net lift is identically zero
                df['net_lift_arm_0'] = 0.0
                print(f"\nArm 0 (Control):  mean lift = $0.00  (by construction)")
            else:
                cate_col = f'cate_treatment_{arm_id}'
                cost     = _arm_cost(arm_id, scenario)
                col      = f'net_lift_arm_{arm_id}'
                df[col]  = p_ret * df[cate_col] - cost

                print(f"\nArm {arm_id}: {config.TREATMENTS[arm_id]}")
                print(f"  Arm cost (incl. scenario) = ${cost:.2f}  |  "
                      f"mean lift = ${df[col].mean():,.2f}")

        print("="*60)
        return df

    # ------------------------------------------------------------------
    # STEP 2: Assign Optimal Arm
    # ------------------------------------------------------------------
    def assign_optimal_offers(self, df):
        """
        For each prospect, choose the arm that maximises net lift.

        Adds columns:
            optimal_offer_arm   : arm ID
            optimal_offer_name  : human-readable label
            optimal_net_lift    : net lift of chosen arm (≥ 0 by construction —
                                  control's net lift is 0, so the optimum is
                                  always at least as good as control)
        """
        print("\n" + "="*60)
        print("OPTIMAL OFFER ASSIGNMENT")
        print("="*60)

        df       = df.copy()
        all_arms = sorted(config.TREATMENT_COMPONENTS.keys())
        lift_cols = [f'net_lift_arm_{a}' for a in all_arms]

        lift_matrix       = df[lift_cols].values
        optimal_indices   = np.argmax(lift_matrix, axis=1)
        optimal_arm_ids   = np.array(all_arms)[optimal_indices]
        optimal_net_lifts = lift_matrix[np.arange(len(df)), optimal_indices]

        df['optimal_offer_arm']  = optimal_arm_ids
        df['optimal_offer_name'] = [config.TREATMENTS[a] for a in optimal_arm_ids]
        df['optimal_net_lift']   = optimal_net_lifts

        print("\nOptimal Offer Distribution:")
        dist = df['optimal_offer_name'].value_counts().sort_index()
        for name, cnt in dist.items():
            pct = 100 * cnt / len(df)
            print(f"  {name}: {cnt:,}  ({pct:.1f}%)")

        print(f"\nNet Lift Summary:")
        print(f"  Total portfolio net lift : ${df['optimal_net_lift'].sum():,.2f}")
        print(f"  Average per prospect     : ${df['optimal_net_lift'].mean():,.2f}")
        print("="*60)

        self.results_df = df
        return df

    # ------------------------------------------------------------------
    # STEP 3: Strategy Benchmarks
    # ------------------------------------------------------------------
    def evaluate_strategy_vs_benchmarks(self, df):
        """
        Compare personalised strategy against benchmarks.

        Under the net-lift formulation control is identically zero, so
        every benchmark's "lift_vs_control" equals its total_net_lift.
        """
        print("\n" + "="*60)
        print("STRATEGY COMPARISON VS. BENCHMARKS")
        print("="*60)

        strategies = []
        lift_cols  = [f'net_lift_arm_{a}' for a in sorted(config.TREATMENT_COMPONENTS)]
        pers_total = df['optimal_net_lift'].sum()

        strategies.append({
            'strategy':                  'Personalized (Net Lift Opt.)',
            'total_net_lift':            pers_total,
            'avg_net_lift_per_prospect': pers_total / len(df),
        })
        strategies.append({
            'strategy':                  'Everyone Control (No Offers)',
            'total_net_lift':            0.0,
            'avg_net_lift_per_prospect': 0.0,
        })

        for arm_id in sorted(config.TREATMENT_COMPONENTS):
            if arm_id == 0:
                continue
            col   = f'net_lift_arm_{arm_id}'
            total = df[col].sum()
            strategies.append({
                'strategy':                  f'Everyone {config.TREATMENTS[arm_id]}',
                'total_net_lift':            total,
                'avg_net_lift_per_prospect': total / len(df),
            })

        random_total = df[lift_cols].mean(axis=1).sum()
        strategies.append({
            'strategy':                  'Random Assignment',
            'total_net_lift':            random_total,
            'avg_net_lift_per_prospect': random_total / len(df),
        })

        comp_df = (pd.DataFrame(strategies)
                   .sort_values('total_net_lift', ascending=False)
                   .reset_index(drop=True))

        print("\n" + comp_df.to_string(index=False))

        single_arm_rows = comp_df[comp_df['strategy'].str.startswith('Everyone $')]
        if not single_arm_rows.empty:
            best_single = single_arm_rows['total_net_lift'].max()
            imp_vs_best = (100 * (pers_total - best_single) / best_single
                            if best_single else 0)

            print(f"\n{'='*60}")
            print("PERSONALIZED STRATEGY PERFORMANCE")
            print(f"{'='*60}")
            print(f"  Improvement vs. Best Single Arm : {imp_vs_best:+.2f}%")
            print(f"  Total portfolio net lift        : ${pers_total:,.2f}")
            print(f"{'='*60}\n")

        return comp_df

    # ------------------------------------------------------------------
    # STEP 4: Qini curve & AUUC for the personalized strategy
    # ------------------------------------------------------------------
    def compute_qini_curve_combined(self, df):
        """
        Cumulative net-lift Qini for the personalized strategy.

        Under net lift, gain-vs-control IS the net lift itself
        (control's net lift is zero by construction).
        """
        df_sorted = df.sort_values('optimal_net_lift', ascending=False).reset_index(drop=True)
        n_total   = len(df_sorted)

        percentiles, qini_values, cum_lift = [], [], []
        for pct in range(0, 101, 1):
            n_targeted = int(n_total * pct / 100)
            if n_targeted == 0:
                percentiles.append(pct); qini_values.append(0); cum_lift.append(0)
                continue
            targeted = df_sorted.iloc[:n_targeted]
            cum      = targeted['optimal_net_lift'].sum()
            percentiles.append(pct)
            qini_values.append(cum)
            cum_lift.append(cum)

        max_gain        = qini_values[-1]
        random_baseline = [max_gain * (p / 100) for p in percentiles]

        return {
            'percentiles':         percentiles,
            'qini':                qini_values,
            'cumulative_net_lift': cum_lift,
            'random':              random_baseline,
            'max_gain':            max_gain,
        }

    def compute_auuc_combined(self, qini_data):
        """AUUC for the personalized strategy."""
        pcts  = np.array(qini_data['percentiles'])
        qvals = np.array(qini_data['qini'])
        rvals = np.array(qini_data['random'])

        auuc      = integrate.trapezoid(qvals, pcts)
        auuc_rand = integrate.trapezoid(rvals, pcts)
        auuc_lift = auuc - auuc_rand
        auuc_norm = (auuc - auuc_rand) / auuc_rand if auuc_rand else 0

        return {
            'AUUC':            auuc,
            'AUUC_random':     auuc_rand,
            'AUUC_lift':       auuc_lift,
            'AUUC_normalized': auuc_norm,
        }

    # ------------------------------------------------------------------
    # PER-PROSPECT REMAIL OPTIMIZATION
    # ------------------------------------------------------------------
    def run_remail_optimization(self, X_features, insights_df, xlearner_model,
                                save_dir=None):
        """
        Per-prospect joint optimization over (offer arm × remail flag).

        For each prospect the (arm, remail) combination that maximises
        individual net lift is selected.  Prospects where the remail CATE
        lift exceeds REMAIL_COST are assigned remail=1; the rest get remail=0.

        This strictly dominates any global remail policy because it achieves
        at least as much net lift as either "everyone gets remail" or
        "nobody does".

        Parameters
        ----------
        X_features : pd.DataFrame
            Feature matrix (same columns as used during fit).
        insights_df : pd.DataFrame
            Must contain retention_predicted_proba.  Opening-balance baseline
            is NOT required.
        xlearner_model : XLearnerUplift
            Fitted X-Learner instance.
        save_dir : str, optional
            Directory for CSV and chart outputs.

        Returns
        -------
        pd.DataFrame
            insights_df enriched with optimal_offer_arm, optimal_remail_flag,
            optimal_offer_name, optimal_net_lift.
        """
        print("\n" + "="*70)
        print("PER-PROSPECT REMAIL OPTIMIZATION")
        print("="*70)

        # 1. Predict CATEs under both remail states
        print("\n  Predicting CATEs under remail=0 ...")
        cates_r0 = xlearner_model.predict_cate_scenario(X_features, {'remail': 0})
        print("  Predicting CATEs under remail=1 ...")
        cates_r1 = xlearner_model.predict_cate_scenario(X_features, {'remail': 1})

        df    = insights_df.copy()
        p_ret = df['retention_predicted_proba'].values

        # 2. Compute net lift for every (arm, remail) combination
        arm_ids = sorted(config.TREATMENT_COMPONENTS.keys())
        combos  = []   # (arm_id, remail_flag, temp_col)

        # Control: no offer, no remail — net lift is zero by construction
        df['_lift_0_r0'] = 0.0
        combos.append((0, 0, '_lift_0_r0'))

        for arm_id in arm_ids:
            if arm_id == 0:
                continue
            offer     = config.TREATMENT_COMPONENTS[arm_id]
            base_cost = config.OFFER_COST_RATE * offer
            cate_col  = f'cate_treatment_{arm_id}'

            # remail = 0
            lift_r0 = p_ret * cates_r0[cate_col].values - base_cost
            col_r0  = f'_lift_{arm_id}_r0'
            df[col_r0] = lift_r0
            combos.append((arm_id, 0, col_r0))

            # remail = 1
            lift_r1 = (p_ret * cates_r1[cate_col].values
                       - base_cost - config.REMAIL_COST)
            col_r1  = f'_lift_{arm_id}_r1'
            df[col_r1] = lift_r1
            combos.append((arm_id, 1, col_r1))

        # 3. Per-prospect argmax over all (arm, remail) combinations
        combo_cols  = [c for _, _, c in combos]
        lift_matrix = df[combo_cols].values
        best_idx    = np.argmax(lift_matrix, axis=1)

        df['optimal_offer_arm']   = [combos[i][0] for i in best_idx]
        df['optimal_remail_flag'] = [combos[i][1] for i in best_idx]
        df['optimal_offer_name']  = [config.TREATMENTS[combos[i][0]]
                                      for i in best_idx]
        df['optimal_net_lift']    = lift_matrix[np.arange(len(df)), best_idx]

        # 4. Benchmark comparisons
        no_r_cols  = [c for aid, rf, c in combos if rf == 0]
        all_r_cols = ['_lift_0_r0'] + [c for aid, rf, c in combos if rf == 1]
        lift_opt        = df['optimal_net_lift'].sum()
        lift_no_remail  = df[no_r_cols].max(axis=1).sum()
        lift_all_remail = df[all_r_cols].max(axis=1).sum()

        n_remail = int((df['optimal_remail_flag'] == 1).sum())
        pct_r    = 100 * n_remail / len(df)

        print(f"\n  Remail assigned to : {n_remail:,} prospects  ({pct_r:.1f}%)")
        print(f"\n  Portfolio net-lift comparison:")
        print(f"    Per-prospect remail opt   : ${lift_opt:,.2f}")
        print(f"    Optimal offer, no remail  : ${lift_no_remail:,.2f}")
        print(f"    Optimal offer, all remail : ${lift_all_remail:,.2f}")
        print(f"    No offer (control)        : $0.00")
        print(f"\n  Gain from per-prospect optimization:")
        print(f"    vs. no remail  : ${lift_opt - lift_no_remail:+,.2f}")
        print(f"    vs. all remail : ${lift_opt - lift_all_remail:+,.2f}")
        print(f"    vs. no offer   : ${lift_opt:+,.2f}")

        print(f"\n  Optimal offer distribution:")
        for arm_id in arm_ids:
            arm_name = config.TREATMENTS[arm_id]
            mask     = df['optimal_offer_arm'] == arm_id
            n_total  = int(mask.sum())
            n_r1     = int(((df['optimal_offer_arm'] == arm_id) &
                             (df['optimal_remail_flag'] == 1)).sum())
            pct      = 100 * n_total / len(df)
            if arm_id == 0:
                print(f"    {arm_name:<12}: {n_total:>6,}  ({pct:>5.1f}%)")
            else:
                print(f"    {arm_name:<12}: {n_total:>6,}  ({pct:>5.1f}%)  "
                      f"[no remail: {n_total - n_r1:,}  |  remail: {n_r1:,}]")

        # Drop internal temp net-lift columns
        df.drop(columns=combo_cols, inplace=True)

        self.results_df = df

        if save_dir:
            csv_path = os.path.join(save_dir, 'remail_optimization_results.csv')
            df.to_csv(csv_path, index=False)
            print(f"\n  Results saved to: {csv_path}")

            self._plot_remail_comparison(
                lift_opt, lift_no_remail, lift_all_remail, 0.0, save_dir)
            self._plot_remail_offer_distribution(df, arm_ids, save_dir)

        return df

    def _plot_remail_comparison(self, lift_opt, lift_no_remail,
                                lift_all_remail, lift_ctrl, save_dir):
        """Bar chart: total portfolio net lift for each remail strategy."""
        fig, ax = plt.subplots(figsize=(10, 5))

        labels = ['Per-Prospect\nRemail Opt.',
                  'No Remail\n(Opt. Offer)',
                  'All Remail\n(Opt. Offer)',
                  'No Offer\n(Control)']
        values = [lift_opt, lift_no_remail, lift_all_remail, lift_ctrl]
        colors = ['#2E86AB', '#A8DADC', '#457B9D', '#E63946']

        bars = ax.bar(labels, [v / 1e6 for v in values], color=colors)
        ax.set_ylabel('Total Portfolio Net Lift ($ millions)', fontsize=11)
        ax.set_title('Per-Prospect Remail Optimization vs. Benchmarks',
                     fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        for bar, v in zip(bars, values):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h,
                    f'${h:.2f}M', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        path = os.path.join(save_dir, 'remail_optimization_comparison.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"  Remail comparison chart saved: {path}")
        plt.close()

    def _plot_remail_offer_distribution(self, df, arm_ids, save_dir):
        """Stacked bar chart: prospects per offer arm, split by remail flag."""
        fig, ax = plt.subplots(figsize=(max(8, len(arm_ids) * 1.8), 5))
        cmap = plt.get_cmap('tab10')

        arm_names = [config.TREATMENTS[a] for a in arm_ids]
        n_r0 = [int(((df['optimal_offer_arm'] == a) &
                      (df['optimal_remail_flag'] == 0)).sum()) for a in arm_ids]
        n_r1 = [int(((df['optimal_offer_arm'] == a) &
                      (df['optimal_remail_flag'] == 1)).sum()) for a in arm_ids]

        x = range(len(arm_ids))
        ax.bar(x, n_r0, label='No Remail', color='#A8DADC')
        ax.bar(x, n_r1, bottom=n_r0, label='Remail', color='#2E86AB')

        ax.set_xticks(x)
        ax.set_xticklabels(arm_names, fontsize=10)
        ax.set_ylabel('Number of Prospects', fontsize=11)
        ax.set_title('Optimal Offer Distribution by Remail Assignment',
                     fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

        for xi, (r0, r1) in enumerate(zip(n_r0, n_r1)):
            total = r0 + r1
            if total > 0:
                ax.text(xi, total, f'{total:,}',
                        ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        path = os.path.join(save_dir, 'remail_offer_distribution.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"  Remail offer distribution chart saved: {path}")
        plt.close()

    # ------------------------------------------------------------------
    # SCENARIO ANALYSIS  (kept for backward compatibility)
    # ------------------------------------------------------------------
    def run_all_scenarios(self, X_features, insights_df, xlearner_model, save_dir=None):
        """
        Run the net-lift optimizer for every scenario defined in
        config.OPTIMIZATION_SCENARIOS and return a comparison table.

        For each scenario:
          1. Predict counterfactual CATEs by overriding remail/stipulation
             in the feature matrix (via XLearnerUplift.predict_cate_scenario).
          2. Compute net lifts using scenario-adjusted arm costs.
          3. Assign optimal offers.
          4. Collect summary metrics.

        Parameters
        ----------
        X_features : pd.DataFrame
            Feature matrix passed to the X-Learner (same columns as fit).
        insights_df : pd.DataFrame
            Must contain retention_predicted_proba.  Opening-balance
            baseline is NOT required.
        xlearner_model : XLearnerUplift
            Already-fitted X-Learner instance.
        save_dir : str, optional
            If provided, saves scenario_comparison.csv and a bar chart.

        Returns
        -------
        pd.DataFrame
            One row per scenario with portfolio-level metrics.
        """
        print("\n" + "="*70)
        print("SCENARIO ANALYSIS  (remail toggle)")
        print("="*70)

        scenario_rows   = []
        scenario_dfs    = {}

        scen_items = list(config.OPTIMIZATION_SCENARIOS.items())
        scen_iter = (
            _tqdm(scen_items, desc='  Scenarios', unit='scenario', ncols=80,
                  bar_format='  {desc}: {percentage:3.0f}%|{bar}| '
                              '{n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
            if _HAS_TQDM else scen_items
        )

        for scen_name, scenario in scen_iter:
            t_scen_start = time.time()
            scen_label = ', '.join(f"{k}={v}" for k, v in scenario.items())
            print(f"\n{'─'*60}")
            print(f"  Scenario: {scen_name}  ({scen_label})")
            print(f"{'─'*60}")

            # 1. Counterfactual CATE predictions under this scenario
            scen_cate_df = xlearner_model.predict_cate_scenario(X_features, scenario)

            # 2. Net lift computation with scenario costs
            df_lift = self.compute_net_lifts(
                insights_df,
                cate_df  = scen_cate_df,
                scenario = scenario,
            )

            # 3. Optimal offer assignment
            df_opt = self.assign_optimal_offers(df_lift)
            scenario_dfs[scen_name] = df_opt

            # 4. Collect metrics  (net-lift framing: ctrl is identically 0)
            total_lift = df_opt['optimal_net_lift'].sum()
            avg_lift   = df_opt['optimal_net_lift'].mean()

            dist = df_opt['optimal_offer_name'].value_counts()

            row = {
                'scenario':                scen_name,
                'remail':                  scenario.get('remail', 0),
                'total_net_lift':          total_lift,
                'avg_net_lift':            avg_lift,
                'extra_cost_per_prospect': _scenario_extra_cost(scenario),
            }
            # Offer share columns
            for arm_id in sorted(config.TREATMENT_COMPONENTS):
                arm_name = config.TREATMENTS[arm_id]
                row[f'pct_{arm_name}'] = 100 * dist.get(arm_name, 0) / len(df_opt)
            scenario_rows.append(row)

        scen_summary = pd.DataFrame(scenario_rows).sort_values(
            'total_net_lift', ascending=False
        ).reset_index(drop=True)

        print("\n" + "="*70)
        print("SCENARIO COMPARISON SUMMARY")
        print("="*70)
        display_cols = ['scenario', 'remail',
                        'total_net_lift', 'avg_net_lift',
                        'extra_cost_per_prospect']
        print(scen_summary[display_cols].to_string(index=False))
        print("\nBest scenario  :", scen_summary.iloc[0]['scenario'])
        print(f"Total net lift : ${scen_summary.iloc[0]['total_net_lift']:,.2f}")
        print("="*70)

        if save_dir:
            # CSV
            csv_path = os.path.join(save_dir, 'scenario_comparison.csv')
            scen_summary.to_csv(csv_path, index=False)
            print(f"\n  Scenario comparison saved to: {csv_path}")

            # Bar chart
            self._plot_scenario_comparison(scen_summary, save_dir)

            # Per-scenario offer distribution chart
            self._plot_scenario_offer_distributions(scenario_dfs, save_dir)

        return scen_summary, scenario_dfs

    # ------------------------------------------------------------------
    # PLOTS
    # ------------------------------------------------------------------
    def _plot_scenario_comparison(self, scen_summary, save_dir):
        """Grouped bar chart: total and average portfolio net lift by scenario."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        cmap = plt.get_cmap('tab10')

        scenarios = scen_summary['scenario'].tolist()
        colors    = [cmap(i) for i in range(len(scenarios))]

        # Panel 1: total net lift
        ax = axes[0]
        bars = ax.bar(scenarios, scen_summary['total_net_lift'] / 1e6, color=colors)
        ax.set_title('Total Portfolio Net Lift by Scenario',
                     fontsize=12, fontweight='bold')
        ax.set_ylabel('Total Net Lift ($ millions)', fontsize=10)
        ax.set_xlabel('Scenario', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=20, ha='right')
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f'${h:.2f}M',
                    ha='center', va='bottom', fontsize=9)

        # Panel 2: average net lift per prospect
        ax = axes[1]
        bars = ax.bar(scenarios, scen_summary['avg_net_lift'], color=colors)
        ax.set_title('Average Net Lift per Prospect by Scenario',
                     fontsize=12, fontweight='bold')
        ax.set_ylabel('Avg. Net Lift ($)', fontsize=10)
        ax.set_xlabel('Scenario', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=20, ha='right')
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f'${h:,.2f}',
                    ha='center', va='bottom', fontsize=9)

        plt.suptitle('Scenario Analysis: remail toggle',
                     fontsize=13, fontweight='bold')
        plt.tight_layout()

        save_path = os.path.join(save_dir, 'scenario_comparison_bar.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Scenario comparison chart saved to: {save_path}")
        plt.close()

    def _plot_scenario_offer_distributions(self, scenario_dfs, save_dir):
        """One pie chart per scenario showing optimal offer mix."""
        n       = len(scenario_dfs)
        fig, axes = plt.subplots(1, n, figsize=(4 * n, 5))
        if n == 1:
            axes = [axes]

        cmap = plt.get_cmap('tab10')
        arm_names = [config.TREATMENTS[a] for a in sorted(config.TREATMENT_COMPONENTS)]

        for ax, (scen_name, df_opt) in zip(axes, scenario_dfs.items()):
            counts = df_opt['optimal_offer_name'].value_counts()
            vals   = [counts.get(n, 0) for n in arm_names]
            colors = [cmap(i) for i in range(len(arm_names))]

            ax.pie(vals, labels=arm_names, autopct='%1.1f%%',
                   colors=colors, startangle=90)
            ax.set_title(scen_name, fontsize=10, fontweight='bold')

        plt.suptitle('Optimal Offer Distribution by Scenario',
                     fontsize=12, fontweight='bold')
        plt.tight_layout()

        save_path = os.path.join(save_dir, 'scenario_offer_distributions.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Scenario offer distribution chart saved to: {save_path}")
        plt.close()

    def plot_qini_curve_combined(self, qini_data, auuc_metrics, save_path=None):
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(qini_data['percentiles'], qini_data['qini'],
                linewidth=2.5, label='Personalized Strategy', color='#2E86AB')
        ax.plot(qini_data['percentiles'], qini_data['random'],
                '--', linewidth=2, label='Random Assignment', color='gray', alpha=0.7)
        ax.fill_between(qini_data['percentiles'],
                        qini_data['qini'], qini_data['random'],
                        where=np.array(qini_data['qini']) >= np.array(qini_data['random']),
                        alpha=0.3, color='#2E86AB', label='AUUC Gain')

        ax.text(0.98, 0.02,
                f"AUUC Lift: ${auuc_metrics['AUUC_lift']:,.0f}\n"
                f"Normalised: {auuc_metrics['AUUC_normalized']:.2f}x",
                transform=ax.transAxes, fontsize=10,
                va='bottom', ha='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_xlabel('% of Population Targeted (by Net Lift)', fontsize=12)
        ax.set_ylabel('Cumulative Net Lift', fontsize=12)
        ax.set_title('Qini Curve: Personalized Multi-Arm Strategy',
                     fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=10)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Qini curve saved to: {save_path}")
        plt.close()

    def plot_cumulative_net_lift(self, qini_data, save_path=None):
        fig, ax = plt.subplots(figsize=(10, 6))
        pcts = qini_data['percentiles']
        cum  = qini_data['cumulative_net_lift']

        ax.plot(pcts, cum, linewidth=2.5, color='#F18F01')
        ax.fill_between(pcts, 0, cum, alpha=0.3, color='#F18F01')
        ax.text(0.98, 0.98, f"Total Portfolio Net Lift: ${cum[-1]:,.0f}",
                transform=ax.transAxes, fontsize=11,
                va='top', ha='right',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        ax.set_xlabel('% of Population Targeted', fontsize=12)
        ax.set_ylabel('Cumulative Net Lift ($)', fontsize=12)
        ax.set_title('Cumulative Net Lift: Personalized Strategy',
                     fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Cumulative net lift saved to: {save_path}")
        plt.close()

    def plot_offer_distribution(self, df, save_path=None):
        """Pie + bar chart of optimal offer arm distribution."""
        counts = df['optimal_offer_name'].value_counts().sort_index()
        n      = len(counts)
        cmap   = plt.get_cmap('tab20')
        colors = [cmap(i % 20) for i in range(n)]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(12, n * 1.5), 6))

        ax1.pie(counts, labels=counts.index, autopct='%1.1f%%',
                colors=colors, startangle=90)
        ax1.set_title('Optimal Offer Distribution', fontsize=12, fontweight='bold')

        ax2.bar(range(n), counts.values, color=colors)
        ax2.set_xticks(range(n))
        ax2.set_xticklabels(counts.index, rotation=30, ha='right', fontsize=9)
        ax2.set_ylabel('Number of Prospects', fontsize=11)
        ax2.set_title('Optimal Offer Counts', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        for i, v in enumerate(counts.values):
            ax2.text(i, v, f'{v:,}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Offer distribution saved to: {save_path}")
        plt.close()

    def plot_strategy_comparison(self, comp_df, save_path=None):
        """Horizontal bar chart for strategy comparison."""
        comp_df = comp_df.head(20)
        colors  = ['#2E86AB' if 'Personalized' in s else '#A8DADC'
                   for s in comp_df['strategy']]

        fig, ax = plt.subplots(figsize=(12, max(6, len(comp_df) * 0.55)))
        ax.barh(comp_df['strategy'],
                comp_df['total_net_lift'] / 1e6,
                color=colors)

        ax.set_xlabel('Total Net Lift ($ Millions)', fontsize=12)
        ax.set_title('Strategy Comparison: Total Portfolio Net Lift',
                     fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        for bar in ax.patches:
            w = bar.get_width()
            ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2,
                    f'${w:.2f}M', va='center', fontsize=8)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Strategy comparison saved to: {save_path}")
        plt.close()

    def plot_net_lift_by_offer(self, df, save_path=None):
        """Box plots: net-lift distribution by assigned arm."""
        offers = sorted(df['optimal_offer_name'].unique())
        n      = len(offers)
        cmap   = plt.get_cmap('tab20')
        data   = [df[df['optimal_offer_name'] == o]['optimal_net_lift'].values
                  for o in offers]

        fig, ax = plt.subplots(figsize=(max(8, n * 2), 6))
        bp = ax.boxplot(data, labels=offers, patch_artist=True)
        for patch, i in zip(bp['boxes'], range(n)):
            patch.set_facecolor(cmap(i % 20))
            patch.set_alpha(0.6)

        ax.set_xlabel('Optimal Arm', fontsize=12)
        ax.set_ylabel('Net Lift ($)', fontsize=12)
        ax.set_title('Net Lift Distribution by Assigned Arm',
                     fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=9)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Net-lift boxplot saved to: {save_path}")
        plt.close()

    # ------------------------------------------------------------------
    # DECILE TARGETING STRATEGY
    # ------------------------------------------------------------------
    def evaluate_decile_targeting_strategy(self, df, n_deciles=10, top_n_deciles=3,
                                           save_dir=None):
        """
        Decile all prospects by their ``optimal_net_lift`` score, then
        compare two mailing strategies:

        Strategy A — "Offer Everyone":
            Every prospect receives the offer assigned by the personalised
            net-lift optimiser (current pipeline behaviour).

        Strategy B — "Top-{top_n_deciles} Decile Targeting":
            Only prospects in the highest ``top_n_deciles`` deciles (e.g.
            top 30% when top_n_deciles=3 out of 10) are mailed an offer.
            The rest are treated as control (arm 0 — no offer, no cost,
            net lift = 0).

        Parameters
        ----------
        df : pd.DataFrame
            Output of ``assign_optimal_offers()``.  Must contain:
            ``optimal_net_lift``, ``optimal_offer_name``.
        n_deciles : int
            Number of deciles to create (default 10).
        top_n_deciles : int
            Number of top deciles that receive offers (default 3).
        save_dir : str, optional
            If provided, saves CSV and PNG outputs here.

        Returns
        -------
        (strategy_comparison_df, decile_breakdown_df)
        """
        print("\n" + "="*70)
        print(f"DECILE TARGETING STRATEGY  (top {top_n_deciles} of {n_deciles} deciles mailed)")
        print("="*70)

        df = df.copy()

        # ── Assign decile labels (1 = lowest score, n_deciles = highest) ──
        # Jitter breaks ties (e.g. many rows at lift=0) so qcut always gets n_deciles bins.
        _rng   = np.random.default_rng(42)
        _score = df['optimal_net_lift'].values.astype(float)
        _std   = float(np.nanstd(_score))
        if not np.isfinite(_std) or _std == 0:
            _std = max(1.0, float(np.nanmax(np.abs(_score)) or 1.0))
        _jitter = _rng.uniform(-1, 1, size=len(_score)) * _std * 1e-6
        df['decile'] = pd.qcut(
            _score + _jitter,
            q=n_deciles,
            labels=list(range(1, n_deciles + 1)),
            duplicates='drop',
        ).astype(int)

        top_decile_threshold = n_deciles - top_n_deciles   # e.g. 7 for top-3 of 10
        df['in_target_deciles'] = df['decile'] > top_decile_threshold

        print(f"\n  Decile cut-off  : decile > {top_decile_threshold}  "
              f"(deciles {top_decile_threshold + 1}–{n_deciles})")
        print(f"  Prospects mailed: {df['in_target_deciles'].sum():,}  "
              f"({100 * df['in_target_deciles'].mean():.1f}%)")
        print(f"  Prospects held  : {(~df['in_target_deciles']).sum():,}  "
              f"({100 * (~df['in_target_deciles']).mean():.1f}%)")

        # ── Per-decile breakdown ──────────────────────────────────────────
        # Offer cost for Strategy A (everyone): base arm cost (no remail/stip overhead
        # — those are scenario-level; here we use the base offer cost only)
        def _lookup_arm_cost(arm_name):
            for arm_id, label in config.TREATMENTS.items():
                if label == arm_name:
                    return _arm_base_cost(arm_id)
            return 0.0

        df['_offer_cost_everyone'] = df['optimal_offer_name'].apply(_lookup_arm_cost)

        decile_rows = []
        for d in range(1, n_deciles + 1):
            mask = df['decile'] == d
            sub  = df[mask]
            is_targeted = d > top_decile_threshold

            # Strategy A — everyone gets optimal offer
            lift_a = sub['optimal_net_lift'].sum()
            cost_a = sub['_offer_cost_everyone'].sum()

            # Strategy B — targeted prospects get optimal offer;
            # others fall back to control (net lift = 0, cost = 0)
            if is_targeted:
                lift_b = sub['optimal_net_lift'].sum()
                cost_b = sub['_offer_cost_everyone'].sum()
            else:
                lift_b = 0.0
                cost_b = 0.0

            decile_rows.append({
                'decile':                      d,
                'n_prospects':                 len(sub),
                'mailed_in_targeting':         is_targeted,
                'total_lift_offer_everyone':   lift_a,
                'avg_lift_offer_everyone':     lift_a / len(sub) if len(sub) else 0,
                'total_cost_offer_everyone':   cost_a,
                'total_lift_top3_targeting':   lift_b,
                'avg_lift_top3_targeting':     lift_b / len(sub) if len(sub) else 0,
                'total_cost_top3_targeting':   cost_b,
            })

        decile_df = pd.DataFrame(decile_rows)

        print("\n" + "="*70)
        print("DECILE BREAKDOWN")
        print("="*70)
        display_cols = ['decile', 'n_prospects', 'mailed_in_targeting',
                        'avg_lift_offer_everyone', 'avg_lift_top3_targeting',
                        'total_cost_offer_everyone', 'total_cost_top3_targeting']
        print(decile_df[display_cols].to_string(index=False))

        # ── Portfolio-level strategy comparison ───────────────────────────
        # Under net-lift framing: control's net lift is identically zero, so
        # "lift_vs_control" simplifies to total_net_lift.

        # Strategy A: everyone gets personalised offer
        total_lift_a = df['optimal_net_lift'].sum()
        total_cost_a = df['_offer_cost_everyone'].sum()
        n_mailed_a   = len(df)

        # Strategy B: only top-N deciles mailed (rest fall back to control → lift 0)
        targeted_mask = df['in_target_deciles']
        total_lift_b  = df.loc[targeted_mask, 'optimal_net_lift'].sum()
        total_cost_b  = df.loc[targeted_mask, '_offer_cost_everyone'].sum()
        n_mailed_b    = targeted_mask.sum()

        strategies = [
            {
                'strategy':                       f'Offer Everyone (100% mailed)',
                'n_prospects_mailed':             n_mailed_a,
                'pct_population_mailed':          100.0,
                'total_net_lift':                 total_lift_a,
                'avg_net_lift_per_prospect':      total_lift_a / len(df),
                'avg_lift_per_mailed_prospect':   total_lift_a / n_mailed_a,
                'total_offer_cost':               total_cost_a,
                'cost_per_mailed_prospect':       total_cost_a / n_mailed_a if n_mailed_a else 0,
                'lift_per_dollar_spent':          total_lift_a / total_cost_a if total_cost_a else 0,
            },
            {
                'strategy':                       f'Top-{top_n_deciles} Decile Targeting ({100*top_n_deciles/n_deciles:.0f}% mailed)',
                'n_prospects_mailed':             n_mailed_b,
                'pct_population_mailed':          100 * n_mailed_b / len(df),
                'total_net_lift':                 total_lift_b,
                'avg_net_lift_per_prospect':      total_lift_b / len(df),
                'avg_lift_per_mailed_prospect':   total_lift_b / n_mailed_b if n_mailed_b else 0,
                'total_offer_cost':               total_cost_b,
                'cost_per_mailed_prospect':       total_cost_b / n_mailed_b if n_mailed_b else 0,
                'lift_per_dollar_spent':          total_lift_b / total_cost_b if total_cost_b else 0,
            },
        ]

        strat_df = pd.DataFrame(strategies)

        print("\n" + "="*70)
        print("STRATEGY COMPARISON  (Offer Everyone  vs.  Decile Targeting)")
        print("="*70)
        for _, row in strat_df.iterrows():
            print(f"\n  {row['strategy']}")
            print(f"    Prospects mailed          : {int(row['n_prospects_mailed']):,}  "
                  f"({row['pct_population_mailed']:.1f}%)")
            print(f"    Total net lift            : ${row['total_net_lift']:,.2f}")
            print(f"    Avg lift / all prospects  : ${row['avg_net_lift_per_prospect']:,.2f}")
            print(f"    Avg lift / mailed prospect: ${row['avg_lift_per_mailed_prospect']:,.2f}")
            print(f"    Total offer cost          : ${row['total_offer_cost']:,.2f}")
            print(f"    Cost / mailed prospect    : ${row['cost_per_mailed_prospect']:,.2f}")
            print(f"    Lift per $ spent          : ${row['lift_per_dollar_spent']:.4f}")

        # Incremental diff
        lift_diff  = total_lift_b - total_lift_a
        cost_saved = total_cost_a - total_cost_b
        print(f"\n  ── Incremental Impact of Switching to Decile Targeting ──")
        print(f"    Net-lift change    : ${lift_diff:+,.2f}")
        print(f"    Cost saved         : ${cost_saved:+,.2f}")
        print("="*70)

        if save_dir:
            # CSV outputs
            strat_path  = os.path.join(save_dir, 'decile_strategy_comparison.csv')
            decile_path = os.path.join(save_dir, 'decile_distribution.csv')
            strat_df.to_csv(strat_path,  index=False)
            decile_df.to_csv(decile_path, index=False)
            print(f"\n  Strategy comparison CSV : {strat_path}")
            print(f"  Decile breakdown CSV    : {decile_path}")

            # Plots
            self._plot_decile_distribution(decile_df, top_n_deciles, n_deciles, save_dir)
            self._plot_decile_strategy_comparison(strat_df, decile_df,
                                                   top_n_deciles, n_deciles, save_dir)

        return strat_df, decile_df

    def _plot_decile_distribution(self, decile_df, top_n_deciles, n_deciles, save_dir):
        """Bar chart of average net lift per decile, top deciles highlighted."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        deciles = decile_df['decile'].tolist()
        colors_a = [
            '#2E86AB' if d > (n_deciles - top_n_deciles) else '#A8DADC'
            for d in deciles
        ]

        # Panel 1: avg net lift per decile (Offer Everyone)
        ax = axes[0]
        bars = ax.bar(deciles, decile_df['avg_lift_offer_everyone'], color=colors_a)
        ax.set_xlabel('Decile (1=lowest score, 10=highest)', fontsize=11)
        ax.set_ylabel('Average Net Lift per Prospect ($)', fontsize=11)
        ax.set_title('Average Net Lift by Decile\n(Offer Everyone)',
                     fontsize=12, fontweight='bold')
        ax.set_xticks(deciles)
        ax.grid(True, alpha=0.3, axis='y')
        # Shade / label top deciles
        cutoff = n_deciles - top_n_deciles
        ax.axvline(x=cutoff + 0.5, color='red', linestyle='--', linewidth=1.5,
                   label=f'Top-{top_n_deciles} cut-off')
        ax.legend(fontsize=9)
        for bar, val in zip(bars, decile_df['avg_lift_offer_everyone']):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f'${val:,.0f}',
                    ha='center', va='bottom', fontsize=7.5, rotation=45)

        # Panel 2: prospect count per decile
        ax = axes[1]
        colors_b = [
            '#F18F01' if d > (n_deciles - top_n_deciles) else '#FFD6A5'
            for d in deciles
        ]
        bars2 = ax.bar(deciles, decile_df['n_prospects'], color=colors_b)
        ax.set_xlabel('Decile', fontsize=11)
        ax.set_ylabel('Number of Prospects', fontsize=11)
        ax.set_title('Prospect Count by Decile\n(with Top-3 highlighted)',
                     fontsize=12, fontweight='bold')
        ax.set_xticks(deciles)
        ax.grid(True, alpha=0.3, axis='y')
        ax.axvline(x=cutoff + 0.5, color='red', linestyle='--', linewidth=1.5,
                   label=f'Top-{top_n_deciles} cut-off')
        ax.legend(fontsize=9)
        for bar, val in zip(bars2, decile_df['n_prospects']):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f'{val:,}',
                    ha='center', va='bottom', fontsize=8)

        plt.suptitle(
            f'Decile Distribution  —  highlights = top {top_n_deciles} deciles mailed',
            fontsize=13, fontweight='bold')
        plt.tight_layout()

        save_path = os.path.join(save_dir, 'decile_distribution.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Decile distribution chart : {save_path}")
        plt.close()

    def _plot_decile_strategy_comparison(self, strat_df, decile_df,
                                          top_n_deciles, n_deciles, save_dir):
        """Three-panel comparison: total net lift, total cost, lift-per-$ spent."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes_flat = axes.flatten()

        labels  = strat_df['strategy'].tolist()
        colors  = ['#2E86AB', '#F18F01']

        metrics = [
            ('total_net_lift',         'Total Portfolio Net Lift ($)',       'Total Net Lift'),
            ('total_offer_cost',       'Total Offer Cost ($)',                'Total Offer Cost'),
            ('avg_lift_per_mailed_prospect',
                                       'Avg. Net Lift / Mailed Prospect ($)', 'Avg. Lift per Mailed'),
            ('lift_per_dollar_spent',  'Lift per $ of Offer Cost',            'Lift per $'),
        ]

        for ax, (col, ylabel, title) in zip(axes_flat, metrics):
            vals = strat_df[col].tolist()
            bars = ax.bar(range(len(labels)), vals, color=colors)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, fontsize=9, rotation=10, ha='right')
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(title, fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            for bar, v in zip(bars, vals):
                fmt = f'${v:,.2f}' if col != 'lift_per_dollar_spent' else f'${v:.4f}'
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        fmt,
                        ha='center', va='bottom', fontsize=9)

        # Overlay decile curve on the "Total Net Lift" panel (panel 0)
        ax0   = axes_flat[0]
        ax0_r = ax0.twinx()
        cutoff = n_deciles - top_n_deciles
        cum_lift_everyone  = decile_df.sort_values('decile', ascending=False)[
            'total_lift_offer_everyone'].cumsum().values
        cum_lift_targeting = decile_df.sort_values('decile', ascending=False)[
            'total_lift_top3_targeting'].cumsum().values
        x_ticks = list(range(1, n_deciles + 1))
        ax0_r.plot(x_ticks, cum_lift_everyone[::-1],
                   'o--', color='steelblue', linewidth=1.5, markersize=4,
                   label='Cumul. lift — Everyone', alpha=0.8)
        ax0_r.plot(x_ticks, cum_lift_targeting[::-1],
                   's--', color='darkorange', linewidth=1.5, markersize=4,
                   label='Cumul. lift — Targeting', alpha=0.8)
        ax0_r.set_ylabel('Cumulative Net Lift (from top decile)', fontsize=8)
        ax0_r.legend(fontsize=7, loc='lower right')

        plt.suptitle(
            'Strategy Performance Comparison\n'
            f'"Offer Everyone"  vs.  "Top-{top_n_deciles} Decile Targeting"',
            fontsize=13, fontweight='bold')
        plt.tight_layout()

        save_path = os.path.join(save_dir, 'decile_vs_everyone_comparison.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Strategy comparison chart : {save_path}")
        plt.close()

    # ------------------------------------------------------------------
    # OUTCOME-VALIDATED QINI  (Radcliffe 2007 formula, binary w)
    # ------------------------------------------------------------------
    def compute_qini_combined_wgt(
        self,
        df,
        outcome_col='opening_balance_actual',
        treatment_col='treatment',
        score_col='optimal_net_lift',
        offer_col='optimal_offer_arm',
        n_steps=200,
    ):
        """
        Outcome-validated Qini curve for the combined personalized strategy.

        Restricted to the subset where the recommended offer (offer_col) matches
        the actual offer received (treatment_col).  This isolates customers who
        were randomised into exactly the arm the model would have prescribed,
        giving a cleaner causal comparison.

        Ranking signal : score_col  (predicted optimal_net_lift, descending)
        Treatment      : binary  w = 1{actual treatment arm != 0}
        Outcome        : outcome_col  (actual opening_balance)

        Uses the Radcliffe (2007) Qini formula at each cutoff k:

            Q(k) = [ Σ(y | w=1, top-k)  −  Σ(y | w=0, top-k) × (N_T / N_C) ] / N

        The random baseline is a straight line from (0, 0) to (100, Q(N)).
        AUUC is computed with scipy.integrate.trapezoid.

        Parameters
        ----------
        df            : pd.DataFrame  must contain outcome_col, treatment_col,
                        score_col, offer_col (populated after assign_optimal_offers)
        outcome_col   : actual outcome column  (default 'opening_balance_actual')
        treatment_col : actual treatment arm column  (default 'treatment')
        score_col     : predicted ranking signal  (default 'optimal_net_lift')
        offer_col     : recommended offer arm column  (default 'optimal_offer_arm')
        n_steps       : number of percentile steps in the output curve

        Returns
        -------
        dict with keys: percentiles, qini, random, auuc, auuc_random,
                        auuc_lift, auuc_normalized, N, N_T, N_C, N_matched
        """
        for col in [outcome_col, treatment_col, score_col, offer_col]:
            if col not in df.columns:
                raise ValueError(
                    f"compute_qini_combined_wgt: column '{col}' not found.")

        # Keep only rows where the model's recommended arm == actual arm received
        N_total = len(df)
        df = df[df[offer_col] == df[treatment_col]].copy()
        N_matched = len(df)
        if N_matched == 0:
            raise ValueError(
                "compute_qini_combined_wgt: no rows remain after filtering "
                f"to {offer_col} == {treatment_col}.")
        print(f"  [qini_wgt] matched subset: {N_matched:,} / {N_total:,} rows "
              f"({N_matched / N_total * 100:.1f}%)")

        w = (df[treatment_col].values != 0).astype(float)  # binary: any arm → 1
        y = df[outcome_col].values.astype(float)
        s = df[score_col].values.astype(float)

        N   = len(y)
        N_T = int(w.sum())
        N_C = N - N_T

        if N_T == 0:
            raise ValueError(
                "compute_qini_combined_wgt: need at least one treated unit.")

        no_control = (N_C == 0)
        if no_control:
            print("  [qini_wgt] WARNING: no control units in matched subset — "
                  "control contribution set to 0 (treated-only Qini).")

        # Sort descending by predicted score
        order  = np.argsort(-s)
        w_sort = w[order]
        y_sort = y[order]

        # Cumulative y sums along sorted order
        cum_yt = np.cumsum(y_sort * w_sort)        # Σ y for treated in top-k
        cum_yc = np.cumsum(y_sort * (1 - w_sort))  # Σ y for control in top-k

        # Radcliffe Qini at every row k = 1…N
        if no_control:
            q_all = cum_yt / N          # control term = 0; treated-only Qini
        else:
            q_all = (cum_yt - cum_yc * (N_T / N_C)) / N
        pct_all = np.arange(1, N + 1) / N * 100.0

        # Subsample to n_steps evenly-spaced points; always anchor at 0
        idx  = np.round(np.linspace(0, N - 1, n_steps)).astype(int)
        pcts = np.concatenate([[0.0], pct_all[idx]])
        qini = np.concatenate([[0.0], q_all[idx]])

        # Random baseline: linear from (0, 0) → (100, Q(N))
        q_total = float(q_all[-1])
        random  = q_total * pcts / 100.0

        auuc      = float(integrate.trapezoid(qini,   pcts))
        auuc_rand = float(integrate.trapezoid(random, pcts))
        auuc_lift = auuc - auuc_rand
        auuc_norm = auuc_lift / abs(auuc_rand) if auuc_rand != 0 else 0.0

        return {
            'percentiles':     pcts.tolist(),
            'qini':            qini.tolist(),
            'random':          random.tolist(),
            'auuc':            auuc,
            'auuc_random':     auuc_rand,
            'auuc_lift':       auuc_lift,
            'auuc_normalized': auuc_norm,
            'N':          int(N),
            'N_T':        N_T,
            'N_C':        N_C,
            'N_matched':  N_matched,
            'no_control': no_control,
        }

    def plot_qini_combined_wgt(self, qini_data, save_path=None):
        """
        Plot the outcome-validated Qini curve from compute_qini_combined_wgt().

        Blue curve = actual-outcome Qini ranked by predicted net lift.
        Gray dashed = random-assignment baseline.
        Blue shading = area where model beats random (AUUC gain).
        Red shading = area where model falls below random (AUUC loss).
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        pcts   = qini_data['percentiles']
        qini   = np.array(qini_data['qini'])
        random = np.array(qini_data['random'])

        ax.plot(pcts, qini,
                linewidth=2.5, color='#2E86AB',
                label='Personalized strategy (actual outcomes)')
        ax.plot(pcts, random,
                '--', linewidth=2, color='gray', alpha=0.7,
                label='Random assignment')

        ax.fill_between(pcts, qini, random,
                        where=qini >= random,
                        alpha=0.25, color='#2E86AB', label='AUUC gain')
        ax.fill_between(pcts, qini, random,
                        where=qini < random,
                        alpha=0.20, color='red',    label='AUUC loss')

        ax.text(
            0.98, 0.03,
            f"AUUC lift      : ${qini_data['auuc_lift']:,.0f}\n"
            f"Normalised AUUC: {qini_data['auuc_normalized']:.4f}\n"
            f"N matched={qini_data['N_matched']:,}  "
            f"treated={qini_data['N_T']:,}  "
            f"control={qini_data['N_C']:,}"
            + ("\n⚠ no control matches — control baseline = 0"
               if qini_data.get('no_control') else ""),
            transform=ax.transAxes, fontsize=9,
            va='bottom', ha='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
        )

        ax.set_xlabel('% of population targeted (ranked by predicted net lift)',
                      fontsize=11)
        ax.set_ylabel('Outcome-validated Qini  [Radcliffe 2007]', fontsize=11)
        ax.set_title(
            'Weighted Qini — actual outcomes vs. predicted ranking\n'
            'w = any non-control arm  |  y = actual opening balance',
            fontsize=12, fontweight='bold',
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=10)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Weighted Qini curve saved: {save_path}")
        plt.close()

    # ------------------------------------------------------------------
    # FULL REPORT  (baseline: observed features / no scenario override)
    # ------------------------------------------------------------------
    def generate_full_report(self, df, save_dir, cate_df=None, scenario=None):
        """
        Run the complete net value optimisation pipeline and save all outputs.

        Parameters
        ----------
        df       : combined insights DataFrame
        save_dir : output directory
        cate_df  : optional pre-computed scenario CATE DataFrame
        scenario : optional scenario dict for cost computation

        Returns
        -------
        (results_df, comparison_df, qini_data, auuc_metrics)
        """
        df          = self.compute_net_lifts(df, cate_df=cate_df, scenario=scenario)
        df          = self.assign_optimal_offers(df)
        comp_df     = self.evaluate_strategy_vs_benchmarks(df)
        qini_data   = self.compute_qini_curve_combined(df)
        auuc_metrics = self.compute_auuc_combined(qini_data)

        print("\n" + "="*60)
        print("AUUC METRICS  (Personalized Strategy — predicted net lift)")
        print("="*60)
        print(f"  AUUC              : ${auuc_metrics['AUUC']:,.2f}")
        print(f"  AUUC (Random)     : ${auuc_metrics['AUUC_random']:,.2f}")
        print(f"  AUUC Lift         : ${auuc_metrics['AUUC_lift']:,.2f}")
        print(f"  Normalised AUUC   : {auuc_metrics['AUUC_normalized']:.2f}x")
        print("="*60 + "\n")

        # --- Outcome-validated Qini (requires actual outcome + treatment cols) ---
        outcome_col_wgt = next(
            (c for c in ('opening_balance_actual', 'opening_balance')
             if c in df.columns),
            None,
        )
        wgt_qini_data = None
        if outcome_col_wgt and 'treatment' in df.columns:
            try:
                wgt_qini_data = self.compute_qini_combined_wgt(
                    df,
                    outcome_col   = outcome_col_wgt,
                    treatment_col = 'treatment',
                    score_col     = 'optimal_net_lift',
                )
                print("="*60)
                print("AUUC METRICS  (Outcome-validated Qini — actual outcomes)")
                print("="*60)
                print(f"  AUUC Lift       : ${wgt_qini_data['auuc_lift']:,.2f}")
                print(f"  Normalised AUUC : {wgt_qini_data['auuc_normalized']:.4f}")
                print(f"  N={wgt_qini_data['N']:,}  "
                      f"treated={wgt_qini_data['N_T']:,}  "
                      f"control={wgt_qini_data['N_C']:,}")
                print("="*60 + "\n")
            except Exception as exc:
                print(f"  ⚠  Outcome-validated Qini failed: {exc}")

        # --- Plots ---
        self.plot_qini_curve_combined(
            qini_data, auuc_metrics,
            save_path=os.path.join(save_dir, 'personalized_qini_curve.png'))

        self.plot_cumulative_net_lift(
            qini_data,
            save_path=os.path.join(save_dir, 'personalized_cumulative_net_lift.png'))

        self.plot_offer_distribution(
            df,
            save_path=os.path.join(save_dir, 'optimal_offer_distribution.png'))

        self.plot_strategy_comparison(
            comp_df,
            save_path=os.path.join(save_dir, 'strategy_comparison_bar.png'))

        self.plot_net_lift_by_offer(
            df,
            save_path=os.path.join(save_dir, 'net_lift_by_offer_boxplot.png'))

        if wgt_qini_data is not None:
            self.plot_qini_combined_wgt(
                wgt_qini_data,
                save_path=os.path.join(save_dir, 'personalized_qini_wgt_curve.png'),
            )

        # --- CSV outputs ---
        df.to_csv(os.path.join(save_dir, 'net_lift_strategy_results.csv'), index=False)
        comp_df.to_csv(os.path.join(save_dir, 'strategy_comparison.csv'), index=False)
        pd.DataFrame([auuc_metrics]).to_csv(
            os.path.join(save_dir, 'personalized_auuc_metrics.csv'), index=False)

        if wgt_qini_data is not None:
            pd.DataFrame({
                'percentile': wgt_qini_data['percentiles'],
                'qini':       wgt_qini_data['qini'],
                'random':     wgt_qini_data['random'],
            }).to_csv(
                os.path.join(save_dir, 'personalized_qini_wgt.csv'), index=False)
            pd.DataFrame([{
                'auuc':            wgt_qini_data['auuc'],
                'auuc_random':     wgt_qini_data['auuc_random'],
                'auuc_lift':       wgt_qini_data['auuc_lift'],
                'auuc_normalized': wgt_qini_data['auuc_normalized'],
                'N':               wgt_qini_data['N'],
                'N_T':             wgt_qini_data['N_T'],
                'N_C':             wgt_qini_data['N_C'],
            }]).to_csv(
                os.path.join(save_dir, 'personalized_qini_wgt_metrics.csv'),
                index=False)

        print("  Net-lift strategy CSV files saved.")
        return df, comp_df, qini_data, auuc_metrics


def optimize_offers(combined_insights_df, save_results_dir=None,
                    cate_df=None, scenario=None):
    """
    Convenience wrapper for the full net-lift optimisation (baseline run).

    Returns
    -------
    (NetValueOptimizer, results_df, comp_df, qini_data, auuc_metrics)
    """
    optimizer = NetValueOptimizer()
    results_df, comp_df, qini_data, auuc_metrics = optimizer.generate_full_report(
        combined_insights_df,
        save_dir  = save_results_dir or '.',
        cate_df   = cate_df,
        scenario  = scenario,
    )
    return optimizer, results_df, comp_df, qini_data, auuc_metrics


if __name__ == "__main__":
    print("Run pipeline.py to test the full net-lift workflow")
