"""
Model Registry — Save & Load Pipeline Artefacts (causalML project)

Saves the trained causalML pipeline to ``config.MODELS_DIR`` for inference.

Artefacts written
-----------------
  step1_pruner.joblib            — InitialPruning  (variance + correlation filter)
  step2_boruta_attrition.joblib  — BorutaSHAP  (attrition target → retention features)
  xlearner_causalml.joblib       — XLearnerCausalML  (XGBoost CATE models, N arms)
  attrition_model.joblib         — AttritionModel  (CatBoostClassifier wrapper)
  attrition_feature_names.json   — ordered list of features for AttritionModel
  pipeline_config.json           — cost params, arm map, decile settings (snapshot)
  MANIFEST.txt                   — human-readable package summary

Usage
-----
  from src.models.model_registry import save_pipeline
  save_pipeline(pruner, boruta_attrition, xlearner_model, attrition_model,
                attrition_feature_names=..., save_dir=...)

  from src.models.model_registry import load_pipeline
  pkg = load_pipeline()
  # pkg keys: 'pruner', 'boruta_attrition', 'xlearner', 'attrition',
  #           'attrition_feature_names', 'config'
"""

import os
import sys
import json
import datetime
import joblib

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config


# ------------------------------------------------------------------
# File-name constants (single source of truth)
# ------------------------------------------------------------------
_PRUNER_FILE            = 'step1_pruner.joblib'
_BORUTA_ATTRITION_FILE  = 'step2_boruta_attrition.joblib'
_XLEARNER_FILE          = 'xlearner_causalml.joblib'
_ATTRITION_FILE         = 'attrition_model.joblib'
_ATTRITION_FEAT_FILE    = 'attrition_feature_names.json'
_CONFIG_FILE            = 'pipeline_config.json'
_MANIFEST_FILE          = 'MANIFEST.txt'


# ------------------------------------------------------------------
# SAVE
# ------------------------------------------------------------------
def save_pipeline(pruner,
                  boruta_attrition,
                  xlearner_model,
                  attrition_model,
                  attrition_feature_names=None,
                  save_dir=None):
    """
    Serialize all causalML pipeline artefacts to ``save_dir``.

    Parameters
    ----------
    pruner                  : InitialPruning
        Fitted Step-1 pruner (variance + correlation filter).
    boruta_attrition        : BorutaSHAP
        Fitted Step-2b selector run against the ATTRITION target.
    xlearner_model          : XLearnerCausalML
        Fitted causalML X-Learner (XGBoost base learners, all arms).
    attrition_model         : AttritionModel
        Fitted binary retention classifier (CatBoostClassifier).
    attrition_feature_names : list[str], optional
        Feature columns for the AttritionModel.
        Falls back to ``boruta_attrition.selected_features``.
    save_dir                : str, optional
        Target directory.  Defaults to ``config.MODELS_DIR``.

    Returns
    -------
    str  — absolute path of the directory where artefacts were saved.
    """
    save_dir = save_dir or config.MODELS_DIR
    os.makedirs(save_dir, exist_ok=True)

    print("\n" + "="*70)
    print("SAVING MODEL PACKAGE  (for handoff / deployment)")
    print("="*70)

    # ── 1. Feature selection objects ───────────────────────────────
    pruner_path = os.path.join(save_dir, _PRUNER_FILE)
    joblib.dump(pruner, pruner_path)
    print(f"\n  ✓ Step-1 pruner               → {pruner_path}")

    boruta_att_path = os.path.join(save_dir, _BORUTA_ATTRITION_FILE)
    joblib.dump(boruta_attrition, boruta_att_path)
    print(f"  ✓ Step-2b Boruta (attrition)  → {boruta_att_path}")

    # ── 2. Predictive models ───────────────────────────────────────
    xlearner_path = os.path.join(save_dir, _XLEARNER_FILE)
    joblib.dump(xlearner_model, xlearner_path)
    print(f"  ✓ causalML X-Learner          → {xlearner_path}")

    attrition_path = os.path.join(save_dir, _ATTRITION_FILE)
    joblib.dump(attrition_model, attrition_path)
    print(f"  ✓ Attrition model             → {attrition_path}")

    # ── 3. Feature name lists ──────────────────────────────────────
    if attrition_feature_names is None:
        attrition_feature_names = (
            boruta_attrition.selected_features
            if hasattr(boruta_attrition, 'selected_features') and boruta_attrition.selected_features
            else attrition_model.feature_names
        )
    att_feat_path = os.path.join(save_dir, _ATTRITION_FEAT_FILE)
    with open(att_feat_path, 'w') as fh:
        json.dump(attrition_feature_names, fh, indent=2)
    print(f"  ✓ Attrition features ({len(attrition_feature_names)})  → {att_feat_path}")

    # X-Learner feature names are stored on the model object itself
    xlearner_feat_path = os.path.join(save_dir, 'xlearner_feature_names.json')
    with open(xlearner_feat_path, 'w') as fh:
        json.dump(xlearner_model.feature_names, fh, indent=2)
    print(f"  ✓ causalML features ({len(xlearner_model.feature_names)})  → {xlearner_feat_path}")

    # ── 4. Config snapshot ─────────────────────────────────────────
    cfg_snapshot = {
        'saved_at':                datetime.datetime.now().isoformat(),
        'random_seed':             config.RANDOM_SEED,
        'treatment_components':    {str(k): v for k, v in config.TREATMENT_COMPONENTS.items()},
        'treatments':              {str(k): v for k, v in config.TREATMENTS.items()},
        'offer_amounts':           config.OFFER_AMOUNTS,
        'offer_cost_rate':         config.OFFER_COST_RATE,
        'remail_cost':             config.REMAIL_COST,
        'n_deciles':               config.N_DECILES,
        'top_n_deciles':           config.TOP_N_DECILES,
        'catboost_classifier':     config.CATBOOST_CLASSIFIER_PARAMS,
        'variance_threshold':      config.VARIANCE_THRESHOLD,
        'correlation_threshold':   config.CORRELATION_THRESHOLD,
        'boruta_n_trials':                config.BORUTA_N_TRIALS,
        'boruta_percentile':              config.BORUTA_PERCENTILE,
        'boruta_attrition_top_n':         getattr(config, 'BORUTA_ATTRITION_TOP_N', None),
        'boruta_attrition_force_include': getattr(config, 'BORUTA_ATTRITION_FORCE_INCLUDE', []),
        'n_xlearner_features':            len(xlearner_model.feature_names),
        'n_attrition_features':           len(attrition_feature_names),
    }
    cfg_path = os.path.join(save_dir, _CONFIG_FILE)
    with open(cfg_path, 'w') as fh:
        json.dump(cfg_snapshot, fh, indent=2)
    print(f"  ✓ Config snapshot             → {cfg_path}")

    # ── 5. Human-readable manifest ─────────────────────────────────
    _write_manifest(save_dir, pruner, boruta_attrition,
                    xlearner_model, attrition_model,
                    attrition_feature_names, cfg_snapshot)

    print(f"\n{'='*70}")
    print(f"  Model package saved to  : {save_dir}")
    print(f"  To score new data run   : python src/scoring/score_new_data.py "
          f"--input <prospects.csv> --output <scored.csv>")
    print(f"{'='*70}\n")

    return save_dir


# ------------------------------------------------------------------
# LOAD
# ------------------------------------------------------------------
def load_pipeline(save_dir=None):
    """
    Deserialize all causalML pipeline artefacts from ``save_dir``.

    Returns
    -------
    dict with keys:
        'pruner'                  : InitialPruning
        'boruta_attrition'        : BorutaSHAP  (attrition target)
        'xlearner'                : XLearnerCausalML
        'attrition'               : AttritionModel
        'attrition_feature_names' : list[str]
        'config'                  : dict  (pipeline_config.json snapshot)
    """
    save_dir = save_dir or config.MODELS_DIR

    print("\n" + "="*70)
    print("LOADING SAVED MODEL PACKAGE  (causalML)")
    print("="*70)
    print(f"\n  Package directory: {save_dir}\n")

    def _load(filename, label):
        path = os.path.join(save_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Artefact not found: {path}\n"
                f"Run pipeline.py first to train and save the models."
            )
        obj = joblib.load(path)
        print(f"  ✓ Loaded {label:<35} ← {path}")
        return obj

    pruner           = _load(_PRUNER_FILE,           'Step-1 pruner')
    boruta_attrition = _load(_BORUTA_ATTRITION_FILE, 'Step-2b Boruta (attrition)')
    xlearner         = _load(_XLEARNER_FILE,         'causalML X-Learner')
    attrition        = _load(_ATTRITION_FILE,        'Attrition model')

    att_feat_path = os.path.join(save_dir, _ATTRITION_FEAT_FILE)
    with open(att_feat_path) as fh:
        attrition_feature_names = json.load(fh)
    print(f"  ✓ Attrition features ({len(attrition_feature_names)} cols)")

    cfg_path = os.path.join(save_dir, _CONFIG_FILE)
    with open(cfg_path) as fh:
        cfg_snapshot = json.load(fh)
    print(f"  ✓ Config snapshot (saved {cfg_snapshot.get('saved_at', 'unknown')})")

    print(f"\n{'='*70}\n")

    return {
        'pruner':                  pruner,
        'boruta_attrition':        boruta_attrition,
        'xlearner':                xlearner,
        'attrition':               attrition,
        'attrition_feature_names': attrition_feature_names,
        'config':                  cfg_snapshot,
    }


# ------------------------------------------------------------------
# Internal helper
# ------------------------------------------------------------------
def _write_manifest(save_dir, pruner, boruta_attrition,
                    xlearner_model, attrition_model,
                    attrition_feature_names, cfg):
    """Write a human-readable MANIFEST.txt to save_dir."""
    lines = [
        "=" * 70,
        "CAUSALML UPLIFT PIPELINE — MODEL PACKAGE MANIFEST",
        "=" * 70,
        f"Generated  : {cfg['saved_at']}",
        f"Directory  : {save_dir}",
        "",
        "─" * 70,
        "FEATURE SELECTION",
        "─" * 70,
        "  Step 1: Variance + correlation pruning (shared pool)",
        "  Step 2b: Boruta-SHAP against attrition target → AttritionModel features",
        "  Step 2c: PSM-Leshy (confounder discovery) → force-included in X-Learner",
        "  X-Learner: two-stage internal selection (top-10 tau importance ∪ PSM-confirmed)",
        f"             {cfg['n_xlearner_features']} features selected for final model",
        f"  Attrition: {cfg['n_attrition_features']} features",
        "",
        "─" * 70,
        "ARTEFACTS",
        "─" * 70,
    ]

    n_att_accepted = (len(boruta_attrition.selected_features)
                      if hasattr(boruta_attrition, 'selected_features')
                      and boruta_attrition.selected_features
                      else len(attrition_feature_names))

    artefacts = [
        (_PRUNER_FILE,
         'Step-1 Pruner',
         f"Variance threshold={cfg['variance_threshold']}, "
         f"Correlation threshold={cfg['correlation_threshold']}",
         f"Removed (variance): {len(pruner.removed_variance)}, "
         f"(correlation): {len(pruner.removed_correlation)}"),

        (_BORUTA_ATTRITION_FILE,
         'Step-2b Boruta (Attrition target)',
         f"n_trials={cfg['boruta_n_trials']}, percentile={cfg['boruta_percentile']}",
         f"Features selected: {n_att_accepted}  → {_ATTRITION_FEAT_FILE}"),

        (_XLEARNER_FILE,
         'causalML X-Learner (XGBoost)',
         f"Arms: {list(xlearner_model.arm_ids)}",
         f"Selected features: {cfg['n_xlearner_features']} "
         f"(tau-importance top-10 ∪ PSM-confirmed)"),

        (_ATTRITION_FILE,
         'Attrition Model (CatBoostClassifier)',
         'Predicts P(on-book at month 9)',
         f"Attrition feature set: {len(attrition_feature_names)} features"),

        (_ATTRITION_FEAT_FILE,
         'Attrition Feature Name List',
         f'{len(attrition_feature_names)} features for AttritionModel', ''),

        (_CONFIG_FILE,
         'Config Snapshot',
         'Cost params, arm map, decile settings at training time', ''),
    ]

    for fname, label, desc, detail in artefacts:
        lines.append(f"\n  {label}")
        lines.append(f"    File    : {fname}")
        lines.append(f"    Details : {desc}")
        if detail:
            lines.append(f"            : {detail}")

    lines += [
        "",
        "─" * 70,
        "TREATMENT / OFFER DESIGN",
        "─" * 70,
    ]
    for arm_id, offer in cfg['treatment_components'].items():
        label = cfg['treatments'][arm_id]
        lines.append(f"  Arm {arm_id}: {label:<10}  offer=${offer}")

    lines += [
        "",
        "─" * 70,
        "COST PARAMETERS",
        "─" * 70,
        f"  Offer cost rate  : {cfg['offer_cost_rate']} (× offer $)",
        f"  Remail cost      : ${cfg['remail_cost']} per prospect",
        "  Stipulation cost : $0 (zero)",
        "",
        "─" * 70,
        "DECILE TARGETING",
        "─" * 70,
        f"  Total deciles    : {cfg['n_deciles']}",
        f"  Top deciles mailed: {cfg['top_n_deciles']}  "
        f"(~{100 * cfg['top_n_deciles'] / cfg['n_deciles']:.0f}% of population)",
        "",
        "─" * 70,
        "HOW TO SCORE NEW DATA",
        "─" * 70,
        "  python src/scoring/score_new_data.py \\",
        "      --input  path/to/new_prospects.csv \\",
        "      --output path/to/scored_prospects.csv",
        "",
        "  Output columns:",
        "    cate_treatment_1/2/3  — CATE (uplift) per offer arm (causalML)",
        "    retention_probability — P(on-book at month 9)",
        "    net_lift_arm_0/1/2/3  — net lift per arm  (arm 0 = 0 by construction)",
        "    optimal_offer_arm     — best arm ID",
        "    optimal_offer_name    — e.g. '$400'",
        "    optimal_net_lift      — net lift of best arm",
        "    decile                — 1 (lowest) to 10 (highest)",
        "    mail_flag             — 1 = top-3 decile → send letter",
        "=" * 70,
    ]

    manifest_path = os.path.join(save_dir, _MANIFEST_FILE)
    with open(manifest_path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f"  ✓ Manifest                    → {manifest_path}")
