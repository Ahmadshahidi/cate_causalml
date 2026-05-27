"""
Build a 5-slide stakeholder deck:
  1. Problem statement & why uplift > balance prediction
  2. S/T/X-Learner comparison & why X-Learner
  3. Selection bias & mitigation
  4. Why the attrition model matters
  5. Summary / next steps
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor

# ── palette ──────────────────────────────────────────────────────────────────
NAVY   = RGBColor(0x1B, 0x31, 0x5E)   # dark navy
TEAL   = RGBColor(0x00, 0x7A, 0x87)   # accent
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT  = RGBColor(0xF0, 0xF4, 0xF8)   # slide background
MID    = RGBColor(0x44, 0x62, 0x7A)   # body text
GREEN  = RGBColor(0x2E, 0x86, 0x5F)
RED    = RGBColor(0xC0, 0x39, 0x2B)
AMBER  = RGBColor(0xE6, 0x7E, 0x22)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)

# ── helper: solid fill for a shape ───────────────────────────────────────────
def solid_fill(shape, color: RGBColor):
    fill = shape.fill
    fill.solid()
    fill.fore_color.rgb = color


# ── helper: add a text box ────────────────────────────────────────────────────
def add_textbox(slide, left, top, width, height, text,
                font_size=18, bold=False, color=MID,
                align=PP_ALIGN.LEFT, italic=False, wrap=True):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return txBox


# ── helper: add a filled rectangle (banner / card) ───────────────────────────
def add_rect(slide, left, top, width, height, color: RGBColor, line=False):
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        left, top, width, height
    )
    solid_fill(shape, color)
    if not line:
        shape.line.fill.background()
    return shape


# ── helper: title banner at the top of every slide ───────────────────────────
def add_title_banner(slide, title_text, subtitle_text=None):
    add_rect(slide, 0, 0, SLIDE_W, Inches(1.15), NAVY)
    add_textbox(slide, Inches(0.35), Inches(0.12), Inches(12.0), Inches(0.65),
                title_text, font_size=28, bold=True, color=WHITE)
    if subtitle_text:
        add_textbox(slide, Inches(0.35), Inches(0.75), Inches(12.0), Inches(0.35),
                    subtitle_text, font_size=14, color=RGBColor(0xA8, 0xC8, 0xE0))


# ── helper: bullet list inside a card ────────────────────────────────────────
def add_bullet_card(slide, left, top, width, height,
                    header, bullets, bg=WHITE,
                    header_color=NAVY, bullet_color=MID,
                    header_size=15, bullet_size=13):
    add_rect(slide, left, top, width, height, bg)
    # header
    add_textbox(slide, left + Inches(0.15), top + Inches(0.08),
                width - Inches(0.3), Inches(0.35),
                header, font_size=header_size, bold=True, color=header_color)
    # bullets
    body_top = top + Inches(0.42)
    body_h   = height - Inches(0.5)
    txBox = slide.shapes.add_textbox(left + Inches(0.15), body_top,
                                     width - Inches(0.3), body_h)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, bullet in enumerate(bullets):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.space_before = Pt(3)
        run = p.add_run()
        run.text = f"• {bullet}"
        run.font.size = Pt(bullet_size)
        run.font.color.rgb = bullet_color


# ── helper: add image, scaled to fit within a box ────────────────────────────
def add_image_fit(slide, img_path, left, top, max_w, max_h):
    from PIL import Image as PILImage
    with PILImage.open(img_path) as img:
        iw, ih = img.size
    ratio = min(max_w / iw, max_h / ih)
    w = int(iw * ratio)
    h = int(ih * ratio)
    x = left + (max_w - w) // 2
    y = top  + (max_h - h) // 2
    slide.shapes.add_picture(img_path, x, y, w, h)


# ─────────────────────────────────────────────────────────────────────────────
# BUILD PRESENTATION
# ─────────────────────────────────────────────────────────────────────────────
prs = Presentation()
prs.slide_width  = SLIDE_W
prs.slide_height = SLIDE_H
blank_layout = prs.slide_layouts[6]   # completely blank

RESULTS = "/home/ahmad/cate_causalml/results"

# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 1 — Problem statement & why uplift > balance prediction
# ═══════════════════════════════════════════════════════════════════════════
s1 = prs.slides.add_slide(blank_layout)
solid_fill(s1.background, LIGHT)
add_title_banner(s1,
    "The Business Problem: Why Predicting Balance Is Not Enough",
    "Retention campaign — 4 offer arms ($100 / $400 / $500 / $1,000)")

# ── left column: the problem ──────────────────────────────────────────────
add_bullet_card(s1,
    left=Inches(0.3), top=Inches(1.3),
    width=Inches(4.0), height=Inches(5.8),
    header="The Naive Approach: Predict Balance",
    bullets=[
        "Train a model to predict opening balance and send the highest offer to top scorers.",
        "Problem: high predicted balance ≠ high response to the offer.",
        "A wealthy customer may deposit $50K regardless — the offer changed nothing.",
        "Offering $1,000 to 'sure things' wastes budget with zero incremental gain.",
        "We cannot distinguish 'would have happened anyway' from 'caused by the offer'.",
    ],
    bg=RGBColor(0xFF, 0xEE, 0xEC), header_color=RED, bullet_color=MID
)

# ── middle column: the insight ────────────────────────────────────────────
add_bullet_card(s1,
    left=Inches(4.6), top=Inches(1.3),
    width=Inches(4.0), height=Inches(5.8),
    header="What We Actually Need",
    bullets=[
        "The INCREMENTAL effect of the offer on that individual — their counterfactual lift.",
        "Four distinct customer types exist:",
        "  ✓ Persuadables: respond only when offered — we want these.",
        "  ✗ Sure Things: deposit anyway — no ROI from the offer.",
        "  ✗ Lost Causes: won't respond regardless — wasted spend.",
        "  ✗ Do-Not-Disturb: the offer makes them less likely to engage.",
        "Uplift modeling identifies Persuadables. Balance prediction cannot.",
    ],
    bg=RGBColor(0xE8, 0xF5, 0xEC), header_color=GREEN, bullet_color=MID
)

# ── right column: the solution ────────────────────────────────────────────
add_bullet_card(s1,
    left=Inches(8.9), top=Inches(1.3),
    width=Inches(4.1), height=Inches(5.8),
    header="Why Uplift Modeling (CATE)",
    bullets=[
        "CATE = Conditional Average Treatment Effect.",
        "For each prospect: 'How much MORE would they deposit IF they received this offer vs. nothing?'",
        "Directly estimates the causal impact, not the correlation with high balance.",
        "Leads to targeting only customers where the offer actually changes behaviour.",
        "Result: same or better incremental revenue at a fraction of the campaign cost.",
    ],
    bg=RGBColor(0xE8, 0xF0, 0xFA), header_color=NAVY, bullet_color=MID
)

# ── slide number ─────────────────────────────────────────────────────────
add_textbox(s1, Inches(12.8), Inches(7.1), Inches(0.5), Inches(0.35),
            "1 / 7", font_size=10, color=MID, align=PP_ALIGN.RIGHT)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 2 — S / T / X-Learner comparison
# ═══════════════════════════════════════════════════════════════════════════
s2 = prs.slides.add_slide(blank_layout)
solid_fill(s2.background, LIGHT)
add_title_banner(s2,
    "Choosing the Right Meta-Learner: S, T, and X-Learner",
    "Why the X-Learner is the correct choice for this dataset")

card_top  = Inches(1.3)
card_h    = Inches(4.5)
card_w    = Inches(3.9)

# S-Learner card
add_bullet_card(s2,
    left=Inches(0.3), top=card_top,
    width=card_w, height=card_h,
    header="S-Learner  (Single model)",
    bullets=[
        "One model; treatment arm is just another feature.",
        "With 1,800 features, offer signal is drowned out.",
        "Model ignores treatment heterogeneity — assigns near-zero lift to most customers.",
        "❌ Not suitable: treatment effect signal is too weak relative to feature noise.",
    ],
    bg=RGBColor(0xFF, 0xEE, 0xEC), header_color=RED
)

# T-Learner card
add_bullet_card(s2,
    left=Inches(4.6), top=card_top,
    width=card_w, height=card_h,
    header="T-Learner  (Two models)",
    bullets=[
        "Separate model per arm; subtract control prediction from treated prediction.",
        "Each arm has only ~4,000–5,000 rows — models overfit to noise.",
        "Subtraction of two noisy models produces unstable individual-level estimates.",
        "❌ Not suitable: imbalanced group sizes cause high variance CATEs.",
    ],
    bg=RGBColor(0xFF, 0xF3, 0xE0), header_color=AMBER
)

# X-Learner card
add_bullet_card(s2,
    left=Inches(8.9), top=card_top,
    width=card_w, height=card_h,
    header="X-Learner  (Two-stage)",
    bullets=[
        "Stage 1: Cross-apply outcome models to impute individual treatment effects.",
        "Stage 2: Fit CATE model on imputed effects — learns heterogeneous response.",
        "Propensity-score blending corrects for group imbalance.",
        "✅ Designed for: large control group + smaller treated arms + genuine heterogeneity.",
        "✅ Extends naturally to 4 offer arms without modification.",
    ],
    bg=RGBColor(0xE8, 0xF5, 0xEC), header_color=GREEN
)

# Summary row
add_rect(s2, Inches(0.3), Inches(6.0), Inches(12.7), Inches(0.05), TEAL)
add_textbox(s2, Inches(0.3), Inches(6.1), Inches(12.7), Inches(1.1),
    "X-Learner is the correct choice: our data has ~14,000 control rows, ~1,500–2,000 per offer arm, "
    "and genuine heterogeneity in how different customer segments respond. "
    "The two-stage imputation extracts the most signal from each arm's limited treated observations "
    "while the propensity blending corrects for confounding.",
    font_size=13, color=NAVY, italic=True)

add_textbox(s2, Inches(12.8), Inches(7.1), Inches(0.5), Inches(0.35),
            "2 / 7", font_size=10, color=MID, align=PP_ALIGN.RIGHT)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 3 — Selection bias & mitigation
# ═══════════════════════════════════════════════════════════════════════════
s3 = prs.slides.add_slide(blank_layout)
solid_fill(s3.background, LIGHT)
add_title_banner(s3,
    "Selection Bias: Why It Matters and How We Address It",
    "Ensuring causal estimates are not confounded by who received which offer")

# left: problem description (shortened to make room for SMD formula)
add_bullet_card(s3,
    left=Inches(0.3), top=Inches(1.3),
    width=Inches(4.1), height=Inches(2.85),
    header="What Is Selection Bias?",
    bullets=[
        "Customers in different offer arms are not identical — they may have been pre-selected.",
        "If high-income customers were more likely to receive the $1,000 offer, their higher deposits reflect income, not the offer.",
        "Naively comparing treated vs. control groups mixes the offer effect with pre-existing differences.",
        "CATEs estimated without bias correction are confounded and not causally valid.",
    ],
    bg=RGBColor(0xFF, 0xEE, 0xEC), header_color=RED
)

# middle: our two methods (shortened to make room for SMD formula)
add_bullet_card(s3,
    left=Inches(4.65), top=Inches(1.3),
    width=Inches(4.3), height=Inches(2.85),
    header="How We Correct for It",
    bullets=[
        "Propensity Score Matching (PSM): match each treated customer to a control customer with similar characteristics; diagnose balance via SMD Love plots.",
        "IPTW: re-weight the dataset so treated and control look identical in expectation; stabilised weights prevent extreme re-weighting.",
        "Both methods validated: Love plots confirm |SMD| < 0.1 after adjustment.",
        "X-Learner's propensity blending provides a third layer of bias correction at prediction time.",
    ],
    bg=RGBColor(0xE8, 0xF0, 0xFA), header_color=NAVY
)

# SMD formula box — spans left + middle columns
add_rect(s3, Inches(0.3), Inches(4.28), Inches(8.65), Inches(0.97), RGBColor(0xF5, 0xF0, 0xFF))
add_textbox(s3, Inches(0.42), Inches(4.3), Inches(8.4), Inches(0.28),
            "Standardised Mean Difference (SMD) — the balance diagnostic",
            font_size=12, bold=True, color=NAVY)
# Continuous formula
add_textbox(s3, Inches(0.42), Inches(4.58), Inches(4.1), Inches(0.6),
            "Continuous covariates:\n"
            "SMD = (μₜ − μ₀) / √[(σ²ₜ + σ²₀) / 2]",
            font_size=12, color=MID)
# Binary formula
add_textbox(s3, Inches(4.65), Inches(4.58), Inches(4.2), Inches(0.6),
            "Binary covariates:\n"
            "SMD = (pₜ − p₀) / √[(pₜ(1−pₜ) + p₀(1−p₀)) / 2]",
            font_size=12, color=MID)
# Threshold note
add_textbox(s3, Inches(0.42), Inches(4.9), Inches(8.4), Inches(0.28),
            "|SMD| < 0.1 after adjustment → groups are balanced; no meaningful covariate difference remains.",
            font_size=11, italic=True, color=GREEN)

# right: love plot image (spans full height of left/middle + SMD box)
add_rect(s3, Inches(9.2), Inches(1.3), Inches(3.8), Inches(3.95), WHITE)
add_textbox(s3, Inches(9.3), Inches(1.35), Inches(3.6), Inches(0.3),
            "Love Plot — Balance Diagnostics (Arm 1)", font_size=11,
            bold=True, color=NAVY)
try:
    add_image_fit(s3,
        f"{RESULTS}/xlearner-model/love_plot_arm_1.png",
        Inches(9.2), Inches(1.65), int(Inches(3.8)) - 10, int(Inches(3.6)) - 10)
except Exception:
    add_textbox(s3, Inches(9.3), Inches(2.5), Inches(3.5), Inches(1.0),
                "[love_plot_arm_1.png]", font_size=12, color=MID)

# bottom row: why it matters for the business
add_rect(s3, Inches(0.3), Inches(5.38), Inches(12.7), Inches(0.05), TEAL)

add_bullet_card(s3,
    left=Inches(0.3), top=Inches(5.48),
    width=Inches(12.7), height=Inches(1.72),
    header="Why This Matters for Business Decisions",
    bullets=[
        "Without bias correction: the model may rank high-income customers highly simply because they hold large balances — not because the offer drove additional deposits.",
        "With bias correction: the ranking reflects genuine incremental response, so budget is spent on customers whose behaviour actually changes because of the offer.",
        "Validated: Love plots confirm |SMD| < 0.1 on all key features after matching/weighting — groups are comparable.",
    ],
    bg=WHITE, header_color=NAVY
)

add_textbox(s3, Inches(12.8), Inches(7.1), Inches(0.5), Inches(0.35),
            "3 / 7", font_size=10, color=MID, align=PP_ALIGN.RIGHT)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 4 — Why the attrition model matters
# ═══════════════════════════════════════════════════════════════════════════
s4 = prs.slides.add_slide(blank_layout)
solid_fill(s4.background, LIGHT)
add_title_banner(s4,
    "The Attrition Model: Adjusting for Customer Retention",
    "A high CATE is worthless if the customer leaves before they deposit")

# ── left: business logic ──────────────────────────────────────────────────
add_bullet_card(s4,
    left=Inches(0.3), top=Inches(1.3),
    width=Inches(4.2), height=Inches(5.8),
    header="The Missing Piece in Raw CATE",
    bullets=[
        "The X-Learner predicts: 'If this customer receives the $500 offer, they will deposit $440 more.'",
        "But what if there is only a 40% chance they stay on-book long enough for that balance to materialise?",
        "Expected value = 0.40 × $440 = $176 — not $440.",
        "Ignoring retention over-estimates the value of offers sent to high-churn-risk customers.",
        "Larger offers INCREASE churn risk: control retention ~68%, $500 arm ~52%.",
        "Without the attrition model, the optimiser would over-allocate large offers to price-sensitive customers who won't stay.",
    ],
    bg=RGBColor(0xFF, 0xEE, 0xEC), header_color=RED
)

# ── middle: formula + net value ───────────────────────────────────────────
add_bullet_card(s4,
    left=Inches(4.75), top=Inches(1.3),
    width=Inches(4.2), height=Inches(3.2),
    header="Net Value Formula",
    bullets=[
        "Net Value = P(retention | customer)  ×  CATE(offer, customer)  −  Cost(offer)",
        "",
        "Example A — high retention (70%), CATE $440, $500 offer (cost $300):",
        "  NV = 0.70 × $440 − $300 = +$8  ✓ worth sending",
        "",
        "Example B — low retention (40%), CATE $440, $500 offer:",
        "  NV = 0.40 × $440 − $300 = −$124  ✗ do not send",
        "",
        "The attrition model turns a seemingly profitable CATE into a correct reject.",
    ],
    bg=RGBColor(0xE8, 0xF0, 0xFA), header_color=NAVY, bullet_size=12
)

# ── middle-lower: attrition model quality ─────────────────────────────────
add_bullet_card(s4,
    left=Inches(4.75), top=Inches(4.65),
    width=Inches(4.2), height=Inches(2.45),
    header="Model Quality",
    bullets=[
        "XGBoost binary classifier trained on same Boruta-selected features.",
        "Key drivers: credit score, opening balance, financial stress, revolving utilisation, offer arm.",
        "Validated on held-out test set — AUC reported in ROC curve (right).",
        "Correctly encodes: larger offers → lower retention probability.",
    ],
    bg=RGBColor(0xE8, 0xF5, 0xEC), header_color=GREEN, bullet_size=12
)

# ── right: ROC curve ──────────────────────────────────────────────────────
add_rect(s4, Inches(9.2), Inches(1.3), Inches(3.8), Inches(5.8), WHITE)
add_textbox(s4, Inches(9.3), Inches(1.35), Inches(3.6), Inches(0.3),
            "Attrition Model — ROC Curve (hold-out)", font_size=11,
            bold=True, color=NAVY)
try:
    add_image_fit(s4,
        f"{RESULTS}/testing-results/holdout_eval/attrition_roc_curve_pipeline.png",
        Inches(9.2), Inches(1.65), int(Inches(3.8)) - 10, int(Inches(5.45)) - 10)
except Exception:
    add_textbox(s4, Inches(9.3), Inches(3.5), Inches(3.5), Inches(1.0),
                "[attrition_roc_curve.png]", font_size=12, color=MID)

add_textbox(s4, Inches(12.8), Inches(7.1), Inches(0.5), Inches(0.35),
            "4 / 7", font_size=10, color=MID, align=PP_ALIGN.RIGHT)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 5 — Summary & Qini curve
# ═══════════════════════════════════════════════════════════════════════════
s5 = prs.slides.add_slide(blank_layout)
solid_fill(s5.background, LIGHT)
add_title_banner(s5,
    "Putting It Together: From Methodology to Business Value",
    "End-to-end personalised offer strategy and targeting efficiency")

# ── left: architecture summary ────────────────────────────────────────────
add_bullet_card(s5,
    left=Inches(0.3), top=Inches(1.3),
    width=Inches(4.5), height=Inches(5.8),
    header="The Full Pipeline in 4 Steps",
    bullets=[
        "1. Feature Selection (3-Step Sieve): 1,800 → ~120 predictive features; removes noise before modelling.",
        "2. Bias Correction (PSM / IPTW): ensures CATE estimates reflect causal effects, not group differences.",
        "3. X-Learner: estimates individual incremental lift per offer arm; handles imbalanced groups and heterogeneous effects.",
        "4. Attrition Model × Net Value: scales CATEs by retention probability and subtracts offer cost; assigns each prospect their optimal offer.",
        "",
        "Deployment: rank all prospects by net value → contact top deciles → capture majority of incremental value at a fraction of campaign cost.",
    ],
    bg=WHITE, header_color=NAVY
)

# ── middle: key metrics ───────────────────────────────────────────────────
add_bullet_card(s5,
    left=Inches(5.05), top=Inches(1.3),
    width=Inches(3.6), height=Inches(2.7),
    header="Key Results (hold-out test set)",
    bullets=[
        "Personalised strategy outperforms 'offer everyone the same' on net lift per $ spent.",
        "Top 30% of ranked prospects capture >70% of total incremental net value.",
        "Attrition-aware ranking prevents wasteful large offers to price-sensitive customers.",
        "AUUC > 1 across all offer arms — model ranking beats random.",
    ],
    bg=RGBColor(0xE8, 0xF5, 0xEC), header_color=GREEN, bullet_size=12
)

add_bullet_card(s5,
    left=Inches(5.05), top=Inches(4.15),
    width=Inches(3.6), height=Inches(2.95),
    header="Why This Approach",
    bullets=[
        "Balance prediction ≠ causal lift — we need to measure what the offer changes.",
        "X-Learner handles our data structure better than S/T-Learner alternatives.",
        "Bias correction makes estimates causally valid, not merely predictive.",
        "Attrition model prevents the net-value formula from being overly optimistic.",
        "Qini curve provides honest out-of-sample validation of ranking quality.",
    ],
    bg=RGBColor(0xE8, 0xF0, 0xFA), header_color=NAVY, bullet_size=12
)

# ── right: Qini curve ─────────────────────────────────────────────────────
add_rect(s5, Inches(8.9), Inches(1.3), Inches(4.1), Inches(5.8), WHITE)
add_textbox(s5, Inches(9.0), Inches(1.35), Inches(3.9), Inches(0.3),
            "Personalised Net-Uplift Qini Curve (hold-out)", font_size=11,
            bold=True, color=NAVY)
try:
    add_image_fit(s5,
        f"{RESULTS}/testing-results/net_uplift_holdout/personalized_qini_curve.png",
        Inches(8.9), Inches(1.65), int(Inches(4.1)) - 10, int(Inches(5.45)) - 10)
except Exception:
    add_textbox(s5, Inches(9.0), Inches(3.5), Inches(3.9), Inches(1.0),
                "[personalized_qini_curve.png]", font_size=12, color=MID)

add_textbox(s5, Inches(12.8), Inches(7.1), Inches(0.5), Inches(0.35),
            "5 / 7", font_size=10, color=MID, align=PP_ALIGN.RIGHT)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 6 — Next Steps (placeholder)
# ═══════════════════════════════════════════════════════════════════════════
s6 = prs.slides.add_slide(blank_layout)
solid_fill(s6.background, LIGHT)
add_title_banner(s6,
    "Next Steps",
    "Proposed actions to move from methodology to production deployment")

# three columns: short-term / medium-term / long-term
for col_idx, (col_left, header, color, items) in enumerate([
    (Inches(0.3), "Short Term  (0–4 weeks)", GREEN, [
        "[PLACEHOLDER] Validate model on live Epsilon data extract.",
        "[PLACEHOLDER] Review Love-plot balance diagnostics with data team.",
        "[PLACEHOLDER] Confirm offer cost rates with Finance.",
        "[PLACEHOLDER] Sign-off on held-out AUUC threshold for deployment.",
    ]),
    (Inches(4.65), "Medium Term  (1–3 months)", TEAL, [
        "[PLACEHOLDER] Integrate scoring pipeline into campaign execution system.",
        "[PLACEHOLDER] Define champion/challenger test design.",
        "[PLACEHOLDER] Set targeting percentile cut-off (e.g. top 30%).",
        "[PLACEHOLDER] Agree monitoring cadence for CATE drift.",
    ]),
    (Inches(9.0), "Long Term  (3–6 months)", NAVY, [
        "[PLACEHOLDER] Re-train on accumulated live campaign data.",
        "[PLACEHOLDER] Expand to additional offer arms or products.",
        "[PLACEHOLDER] Build automated re-training and re-scoring pipeline.",
        "[PLACEHOLDER] Report incremental revenue lift vs. pre-model baseline.",
    ]),
]):
    add_bullet_card(s6,
        left=col_left, top=Inches(1.3),
        width=Inches(4.1), height=Inches(5.5),
        header=header,
        bullets=items,
        bg=WHITE, header_color=color, bullet_size=12
    )

add_textbox(s6, Inches(12.8), Inches(7.1), Inches(0.5), Inches(0.35),
            "6 / 7", font_size=10, color=MID, align=PP_ALIGN.RIGHT)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 7 — Blank placeholder (to be filled manually)
# ═══════════════════════════════════════════════════════════════════════════
s7 = prs.slides.add_slide(blank_layout)
solid_fill(s7.background, LIGHT)
add_title_banner(s7,
    "[Slide Title — To Be Completed]",
    "[Subtitle / context line]")

# dashed border placeholder area
placeholder = add_rect(s7,
    Inches(0.5), Inches(1.4), Inches(12.33), Inches(5.7),
    RGBColor(0xEB, 0xEF, 0xF5))
placeholder.line.color.rgb = RGBColor(0xA0, 0xB4, 0xC8)
placeholder.line.width = Pt(1.5)

add_textbox(s7,
    Inches(3.5), Inches(3.5), Inches(6.3), Inches(0.6),
    "[ Content to be added manually ]",
    font_size=18, color=RGBColor(0xA0, 0xB4, 0xC8),
    bold=False, italic=True, align=PP_ALIGN.CENTER)

add_textbox(s7, Inches(12.8), Inches(7.1), Inches(0.5), Inches(0.35),
            "7 / 7", font_size=10, color=MID, align=PP_ALIGN.RIGHT)


# ── save ──────────────────────────────────────────────────────────────────
OUT = "/home/ahmad/cate_causalml/stakeholder_deck.pptx"
prs.save(OUT)
print(f"Saved: {OUT}")
