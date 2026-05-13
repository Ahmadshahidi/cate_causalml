# causalML Net-Uplift: Methodology for Combined-Treatment Qini Curves and Ranking

## Overview

This document describes, step by step, how the pipeline computes the **net-uplift score**, ranks prospects, and produces the **Qini curve** and **decile targeting chart** using the causalML X-Learner.  
All of this is performed by `XLearnerCausalML.evaluate_net_uplift()` in `src/models/xlearner_causalml.py`, which delegates the optimisation logic to `NetValueOptimizer` in `src/models/net_value_strategy.py`.

The key distinction from a raw CATE Qini is that prospects are **not** ranked by predicted treatment effect alone. They are ranked by **net uplift** — the incremental dollar value after accounting for the probability of retention and the cost of the offer. This makes the ranking directly actionable: it answers "who is worth mailing?" rather than "who responds most strongly?"

---

## Step 1 — CATE Prediction (causalML X-Learner)

**Code:** `XLearnerCausalML.predict_all_cates(X)`  
**File:** `src/models/xlearner_causalml.py`

The causalML model (`BaseXRegressor` with XGBoost base learners) is trained separately per arm using the standard X-Learner procedure:

1. Fit outcome models µ₀(x) and µₖ(x) on the control and treated units for each arm k.
2. Compute imputed treatment effects (pseudo-outcomes):
   - For treated units: D̂ₜ = y − µ₀(x)
   - For control units: D̂_c = µₖ(x) − y
3. Fit CATE models τₜ(x) and τ_c(x) on D̂ₜ and D̂_c respectively.
4. Blend: τ(x) = e(x) · τ_c(x) + (1 − e(x)) · τₜ(x), where e(x) is the propensity score.

At prediction time, `predict_all_cates` returns one CATE column per non-control arm:

```
cate_treatment_1   (arm 1 → $100 offer)
cate_treatment_2   (arm 2 → $400 offer)
cate_treatment_3   (arm 3 → $500 offer)
cate_treatment_4   (arm 4 → $1000 offer)
```

Each value is the **Conditional Average Treatment Effect** for that prospect under that arm: the expected incremental increase in opening balance if the prospect receives the offer, compared to receiving no offer (control).

If `LOG_TRANSFORM_TARGET = True` in config, the model is trained on `log1p(y)` and predictions are back-transformed via `expm1()` before being returned, so CATEs are always on the **dollar scale**.

---

## Step 2 — Net-Uplift Computation

**Code:** `NetValueOptimizer.compute_net_lifts(df, cate_df=...)`  
**File:** `src/models/net_value_strategy.py`

The causalML CATEs replace the custom CatBoost CATEs in the insights DataFrame before any calculation. The net-uplift formula for arm k and prospect i is:

```
net_lift(i, k) = P(retention | i)  ×  CATE(i, k)  −  cost(k)
```

Where:

- **P(retention | i)** = `retention_predicted_proba` from the separately-trained attrition model. This scales the CATE by the probability the prospect will actually be on-book to generate the predicted balance lift.
- **CATE(i, k)** = causalML-predicted incremental opening balance for prospect i under arm k.
- **cost(k)** = `OFFER_COST_RATE × offer_amount_k` (from `config.py`)
  - Arm 1 ($100 offer): cost = 0.60 × 100 = **$60.00**
  - Arm 2 ($400 offer): cost = 0.60 × 400 = **$240.00**
  - Arm 3 ($500 offer): cost = 0.60 × 500 = **$300.00**
  - Arm 4 ($1000 offer): cost = 0.60 × 1000 = **$600.00**

**Control arm (arm 0):** net lift is identically **0** by construction. There is no offer and no CATE, so the incremental value over not mailing is zero. This is the reference point — any arm with a positive net lift beats the no-offer baseline.

**Why the baseline cancels:** Net lift is the difference between an arm's portfolio value and the control's portfolio value. The prospect's unobserved baseline balance (what they would hold regardless of any offer) is present in both and cancels out. The optimiser never needs to observe or predict the absolute opening balance.

After this step each prospect has four new columns:

```
net_lift_arm_0   (always 0.0)
net_lift_arm_1
net_lift_arm_2
net_lift_arm_3
net_lift_arm_4
```

---

## Step 3 — Optimal Arm Assignment

**Code:** `NetValueOptimizer.assign_optimal_offers(df)`  
**File:** `src/models/net_value_strategy.py`

For each prospect, the arm that maximises net lift is selected:

```
optimal_offer_arm(i) = argmax_k  net_lift(i, k)
```

Because control's net lift is 0 and all arms are included in the argmax, the optimal assignment is **always at least as good as mailing no one**. Prospects whose best offer arm still yields negative net lift are assigned to control.

Three columns are added:

| Column | Content |
|---|---|
| `optimal_offer_arm` | Integer arm ID (0 = Control, 1–4 = offer arms) |
| `optimal_offer_name` | Human label ("Control", "$100", "$400", …) |
| `optimal_net_lift` | Net lift of the chosen arm for that prospect |

---

## Step 4 — Qini Curve (Net-Uplift Ranking)

**Code:** `NetValueOptimizer.compute_qini_curve_combined(df)`  
**File:** `src/models/net_value_strategy.py`

The Qini curve answers: *"If I mail only the top X% of prospects, how much cumulative net lift do I capture?"*

### Construction

1. Sort all prospects by `optimal_net_lift` descending (highest-value first).
2. For each targeting percentile p ∈ {0, 1, 2, …, 100}:
   - Let n = ⌊N × p / 100⌋ be the number of prospects mailed.
   - Compute `Q(p) = Σ optimal_net_lift` over the top-n prospects.
3. Build the random baseline: `R(p) = Q(100) × p / 100`. This is the expected cumulative lift if prospects were mailed in **random** order (i.e., a straight line from 0 to total lift).

The curve data returned:

```python
{
    'percentiles':         [0, 1, 2, ..., 100],
    'qini':                [Q(0), Q(1), ..., Q(100)],     # model curve
    'cumulative_net_lift': same as 'qini',
    'random':              [R(0), R(1), ..., R(100)],     # random baseline
    'max_gain':            Q(100),                        # total portfolio net lift
}
```

### Why this is "combined"

Each prospect contributes their **optimal net lift** — the result of picking the best arm for that individual. The curve therefore reflects the combined multi-arm strategy, not any single arm in isolation. It measures how well the causalML model's net-uplift score ranks prospects for the personalised offer.

---

## Step 5 — AUUC (Area Under the Uplift Curve)

**Code:** `NetValueOptimizer.compute_auuc_combined(qini_data)`  
**File:** `src/models/net_value_strategy.py`

The AUUC summarises the Qini curve as a single number using the trapezoidal rule:

```
AUUC        = ∫₀¹⁰⁰ Q(p) dp       (trapezoidal, percentile scale)
AUUC_random = ∫₀¹⁰⁰ R(p) dp       = Q(100) × 50   (area of a right triangle)
AUUC_lift   = AUUC − AUUC_random   (how much better than random)
AUUC_norm   = AUUC_lift / AUUC_random
```

`AUUC_norm` is the headline metric:
- `0.0` = model performs identically to random mailing order
- `> 0` = model correctly puts higher-value prospects earlier
- Larger is better; practically useful values depend on the data but values above 0.10 indicate meaningful lift

Units of `AUUC` and `AUUC_lift` are **$ × percentage-points** (dollar-weighted cumulative lift integrated over targeting rates).

---

## Step 6 — Decile Targeting Strategy

**Code:** `NetValueOptimizer.evaluate_decile_targeting_strategy(df, n_deciles=10, top_n_deciles=3)`  
**File:** `src/models/net_value_strategy.py`

Prospects are ranked into 10 equal-sized deciles by `optimal_net_lift` (1 = lowest score, 10 = highest). Two mailing strategies are then compared head-to-head:

| Strategy | Who gets mailed | Net-lift accounting |
|---|---|---|
| **A — Offer Everyone** | All N prospects receive their optimal offer | Full `optimal_net_lift` for all rows |
| **B — Top-3 Decile Targeting** | Only the top 3 deciles (~30%) receive their optimal offer | `optimal_net_lift` for top-3 deciles; 0 for the rest |

**Tie-breaking:** A tiny random jitter proportional to 10⁻⁶ × std(score) is added before `pd.qcut` to prevent equal-valued prospects (common at net lift = 0, i.e., control-assigned rows) from causing degenerate bin boundaries.

For each decile the output records:
- Number of prospects
- Average and total net lift under both strategies
- Total offer cost under both strategies
- Lift per dollar spent

**Portfolio-level comparison metrics:**

| Metric | Description |
|---|---|
| `total_net_lift` | Sum of net lifts over mailed prospects |
| `avg_net_lift_per_prospect` | Total lift / N (entire population) |
| `avg_lift_per_mailed_prospect` | Total lift / n_mailed |
| `total_offer_cost` | Sum of arm base costs for mailed prospects |
| `lift_per_dollar_spent` | total_net_lift / total_offer_cost |

---

## Pipeline Invocation

`evaluate_net_uplift()` is called twice from `pipeline.py`:

### Full dataset

```python
xlearner_causalml_model.evaluate_net_uplift(
    X           = X_step2,          # all N prospects, Boruta-selected features
    insights_df = insights,         # has retention_predicted_proba + actual CATEs
    save_dir    = causalml_results_dir,   # results/causalml/
    output_subdir = 'net_uplift',         # → results/causalml/net_uplift/
)
```

### Held-out test set (when `EVAL_TEST_SIZE > 0`)

```python
xlearner_causalml_model.evaluate_net_uplift(
    X             = X_step2.loc[test_idx],    # held-out rows only
    insights_df   = insights.loc[test_idx],   # held-out insights
    save_dir      = causalml_results_dir,
    output_subdir = 'net_uplift_holdout',     # → results/causalml/net_uplift_holdout/
)
```

The holdout run is fully **out-of-sample**: the causalML model was trained exclusively on `train_idx` rows, so CATEs on `test_idx` are unseen-data predictions. This makes the holdout Qini curve and AUUC an honest estimate of deployment performance.

---

## Output Files

Both runs produce the same set of files in their respective output directories:

| File | Contents |
|---|---|
| `personalized_qini_curve.png` | Qini curve (net-uplift model vs random baseline), with AUUC annotation |
| `personalized_cumulative_net_lift.png` | Cumulative net lift vs % population targeted |
| `optimal_offer_distribution.png` | Pie + bar chart of how prospects are split across arms |
| `strategy_comparison_bar.png` | Horizontal bar: personalised strategy vs single-arm benchmarks |
| `net_lift_by_offer_boxplot.png` | Box plots of net-lift distribution within each assigned arm |
| `decile_distribution.png` | Average net lift per decile + prospect count, with top-3 highlighted |
| `decile_vs_everyone_comparison.png` | Strategy A vs B across total lift, cost, lift/$ |
| `net_lift_strategy_results.csv` | Full per-prospect output (CATEs, net lifts, optimal arm) |
| `strategy_comparison.csv` | Portfolio-level benchmark table |
| `personalized_auuc_metrics.csv` | AUUC, AUUC_random, AUUC_lift, AUUC_normalized |
| `decile_strategy_comparison.csv` | Strategy A vs B summary |
| `decile_distribution.csv` | Per-decile breakdown table |

---

## What the causalML Qini measures vs the per-arm Qini

The pipeline also produces **per-arm Qini curves** via `plot_per_arm_curves()` and `plot_combined_qini()`. Those curves evaluate the raw CATE score for one arm at a time — they answer "does a higher predicted CATE for arm k correctly identify prospects who actually responded more strongly to arm k?"

The **net-uplift Qini** documented here is different in three ways:

1. **Multi-arm:** every prospect is assigned to their best arm; no single-arm assumption.
2. **Cost-adjusted:** the ranking already deducts the offer cost, so prospects only rank highly if the incremental balance lift outweighs what the offer costs.
3. **Retention-weighted:** the CATE is scaled by P(retention), so a high CATE for a prospect unlikely to stay on-book does not translate to a high rank.

The net-uplift Qini therefore measures the quality of the **full personalisation and prioritisation strategy**, not merely the discrimination power of the CATE model.
