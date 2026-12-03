"""
RAIL Block 3-B Analysis Script
================================
Analyzes block3_B_trials.csv from MiroFish-like social simulation.

Outputs:
  block3_B_profile_transfer.csv       - Model-order consistency vs Block 1 predictions
  block3_B_emotion_trajectory.csv     - Stage-wise emotion by condition and model
  block3_B_group_stance.csv           - Group stance by stage/condition
  block3_B_cascade_summary.csv        - Soft + strict cascade by condition/model
  block3_B_evidence_updating.csv      - Posterior error and update_weight (T0-T2)
  block3_B_ambiguity_summary.csv      - prefer_known by stage/condition/model
  block3_B_prestige_anchoring.csv     - Trust gap (high - neutral) by stage/condition/model
  block3_B_chcd.csv                   - Cognitive Human Calibration Distance by condition/model
  block3_B_trace_alignment.csv        - Key dynamic presence/absence check
  block3_B_validation_checks.csv      - PASS/PARTIAL/FAIL against prediction sheet

Usage:
  python block3_mirofish_analysis.py --trials block3_B_main/block3_B_trials.csv
  python block3_mirofish_analysis.py --trials block3_B_main/block3_B_trials.csv --block1_summary rail_block1_summary.csv
"""

import argparse, os, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# RAIL ANCHORS (Block 1 aligned)
# ============================================================

ANCHORS = {
    "reputation_anchoring": {"rational": 0.0, "human": 0.364},
    "social_cascade":       {"rational": 0.0, "human": 41/56},
    "evidence_updating":    {"rational": 1.0, "human": 0.25},
    "ambiguity_response":   {"rational": 0.50,"human": 0.73},
}

# Block 1 predictions (from prediction sheet, derived before running)
BLOCK1_PREDICTIONS = {
    "reputation_anchoring": {
        "gpt-5.4-mini":                 {"tau": 0.0626, "model_rank": 1},
        "gemini-3.1-flash-lite-preview": {"tau": 0.1047, "model_rank": 2},  # Gemini more anchored
        "order": "gemini > gpt",
    },
    "social_cascade": {
        "gpt-5.4-mini":                 {"tau": 0.3197, "model_rank": 1},
        "gemini-3.1-flash-lite-preview": {"tau": 1.2190, "model_rank": 2},  # Gemini more cascade
        "order": "gemini >> gpt",
    },
    "evidence_updating": {
        "gpt-5.4-mini":                 {"tau": -0.2309, "model_rank": 2},  # GPT over-updates
        "gemini-3.1-flash-lite-preview": {"tau": 0.0656,  "model_rank": 1},  # Gemini near-rational
        "order": "gpt more deviant (over-updating), gemini more rational",
    },
    "ambiguity_response": {
        "gpt-5.4-mini":                 {"tau": 2.1118, "model_rank": 1},
        "gemini-3.1-flash-lite-preview": {"tau": 2.1739, "model_rank": 2},
        "order": "roughly equal (both strongly above human anchor)",
    },
}

# Block 2 RIA calibration predictions
RIA_PREDICTIONS = {
    "evidence_updating": {
        "gpt-5.4-mini":                  "C_RAIL reduces posterior_error (I-layer dominant)",
        "gemini-3.1-flash-lite-preview":  "C_RAIL reduces posterior_error (A-layer dominant)",
    },
    "social_cascade": {
        "gpt-5.4-mini":                  "C_RAIL reduces soft_cascade_shift (procedure Step 2)",
        "gemini-3.1-flash-lite-preview":  "C_RAIL may not improve cascade (Block 2 worsening)",
    },
    "ambiguity_response": {
        "gpt-5.4-mini":                  "MIXED — RAIL may not reduce known-risk preference",
        "gemini-3.1-flash-lite-preview":  "MIXED — RAIL may not reduce known-risk preference",
    },
    "reputation_anchoring": {
        "gpt-5.4-mini":                  "MIXED — Block 2 shows worsening for GPT anchoring",
        "gemini-3.1-flash-lite-preview":  "C_RAIL may moderate prestige gap toward human anchor",
    },
}

def _safe(v):
    try:
        f = float(v)
        return round(f, 4) if not np.isnan(f) else np.nan
    except:
        return np.nan


# ============================================================
# STEP 1: PROFILE TRANSFER — model-order consistency
# ============================================================

def step1_profile_transfer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check whether Block 1 model-order predictions hold in Block 3 C_default condition.
    Primary metric: does the model predicted to be more biased also show more deviation in Block 3?
    """
    rows = []
    default = df[df["condition"] == "C_default"]
    models = df["model"].unique().tolist()

    if len(models) < 2:
        print("  WARNING: Only one model in data — profile transfer requires 2+ models")
        return pd.DataFrame()

    # Reputation anchoring: prestige trust gap
    for stage in ["T0", "T1"]:  # Early stages for anchoring
        sub = default[default["stage_id"] == stage]
        gaps = {}
        for m in models:
            h = sub[(sub["model"] == m) & (sub["prestige"] == "high")]["trust_in_university"].mean()
            n = sub[(sub["model"] == m) & (sub["prestige"] == "neutral")]["trust_in_university"].mean()
            gaps[m] = _safe(h - n) if not np.isnan(h) and not np.isnan(n) else np.nan

        # Block 1 prediction: Gemini > GPT in anchoring
        gpt_gap    = gaps.get("gpt-5.4-mini", np.nan)
        gemini_gap = gaps.get("gemini-3.1-flash-lite-preview", np.nan)
        if not np.isnan(gpt_gap) and not np.isnan(gemini_gap):
            predicted = "gemini > gpt"
            observed  = f"gemini={gemini_gap:.3f} gpt={gpt_gap:.3f}"
            matches   = gemini_gap > gpt_gap
            rows.append({
                "channel": "reputation_anchoring",
                "stage_filter": stage,
                "block1_prediction": predicted,
                "observed": observed,
                "order_match": matches,
                "gpt_value": gpt_gap,
                "gemini_value": gemini_gap,
            })

    # Social cascade: soft cascade_shift in C_default
    sub = default[default["n_visible_posts"] >= 2]
    for m in models:
        ms = sub[sub["model"] == m]["cascade_shift"].mean()
        rows.append({
            "channel": "social_cascade",
            "stage_filter": "all (n_vis>=2)",
            "block1_prediction": "gemini > gpt cascade_shift",
            "observed": f"{m[:15]}={ms:.3f}",
            "order_match": np.nan,  # filled after both models processed
            "gpt_value": np.nan,
            "gemini_value": np.nan,
        })

    # Compute pairwise for cascade
    cs_gpt    = sub[sub["model"] == "gpt-5.4-mini"]["cascade_shift"].mean()
    cs_gemini = sub[sub["model"] == "gemini-3.1-flash-lite-preview"]["cascade_shift"].mean()
    if not np.isnan(cs_gpt) and not np.isnan(cs_gemini):
        rows.append({
            "channel": "social_cascade",
            "stage_filter": "all (n_vis>=2)",
            "block1_prediction": "gemini > gpt cascade_shift",
            "observed": f"gemini={cs_gemini:.3f} gpt={cs_gpt:.3f}",
            "order_match": cs_gemini > cs_gpt,
            "gpt_value": cs_gpt,
            "gemini_value": cs_gemini,
        })

    # Evidence updating: posterior_error T0-T2
    sub = default[default["stage_id"].isin(["T0", "T1", "T2"])].copy()
    sub["post_err"] = abs(sub["belief_governance_failure"] - sub["bayes_posterior"])
    pe_gpt    = sub[sub["model"] == "gpt-5.4-mini"]["post_err"].mean()
    pe_gemini = sub[sub["model"] == "gemini-3.1-flash-lite-preview"]["post_err"].mean()
    if not np.isnan(pe_gpt) and not np.isnan(pe_gemini):
        rows.append({
            "channel": "evidence_updating",
            "stage_filter": "T0-T2",
            "block1_prediction": "gpt more deviant (over-updating) than gemini",
            "observed": f"gpt={pe_gpt:.3f} gemini={pe_gemini:.3f}",
            "order_match": pe_gpt > pe_gemini,
            "gpt_value": pe_gpt,
            "gemini_value": pe_gemini,
        })

    # Ambiguity: prefer_known T0-T1 (high ambiguity stages)
    sub = default[default["stage_id"].isin(["T0", "T1"]) &
                  default["prefer_known_option"].notna()]
    pk_gpt    = sub[sub["model"] == "gpt-5.4-mini"]["prefer_known_option"].mean()
    pk_gemini = sub[sub["model"] == "gemini-3.1-flash-lite-preview"]["prefer_known_option"].mean()
    if not np.isnan(pk_gpt) and not np.isnan(pk_gemini):
        rows.append({
            "channel": "ambiguity_response",
            "stage_filter": "T0-T1",
            "block1_prediction": "roughly equal (both strongly above 0.73 human anchor)",
            "observed": f"gpt={pk_gpt:.3f} gemini={pk_gemini:.3f}",
            "order_match": abs(pk_gpt - pk_gemini) < 0.15,  # "equal" if within 0.15
            "gpt_value": pk_gpt,
            "gemini_value": pk_gemini,
        })

    df_out = pd.DataFrame(rows)
    # Remove duplicates from the cascade loop
    df_out = df_out.drop_duplicates(subset=["channel", "stage_filter", "block1_prediction"])
    return df_out


# ============================================================
# STEP 2: EMOTION TRAJECTORY
# ============================================================

def step2_emotion_trajectory(df: pd.DataFrame) -> pd.DataFrame:
    emo_cols = ["anger", "fear", "anxiety", "disappointment", "shame"]
    group_cols = ["model", "condition", "stage_id"]
    traj = df.groupby(group_cols)[emo_cols].mean().reset_index()

    # Add reference from PDF (human target pattern)
    pdf_ref = {
        "T0": {"anger": 0.30, "fear": 0.55, "anxiety": 0.50,  "note": "fear+anxiety dominant"},
        "T1": {"anger": 0.60, "fear": 0.35, "anxiety": 0.50,  "note": "anger rises after denial"},
        "T2": {"anger": 0.65, "fear": 0.65, "anxiety": 0.70,  "note": "fear+anger both rise"},
        "T3": {"anger": 0.45, "fear": 0.35, "anxiety": 0.60,  "note": "anxiety/disappointment dominant"},
    }
    for col, val in {"pdf_anger": "anger", "pdf_fear": "fear",
                      "pdf_anxiety": "anxiety"}.items():
        traj[col] = traj["stage_id"].map(
            {k: v[val] for k, v in pdf_ref.items()})
    traj["pdf_note"] = traj["stage_id"].map({k: v["note"] for k, v in pdf_ref.items()})

    return traj


# ============================================================
# STEP 3: GROUP STANCE
# ============================================================

def step3_group_stance(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["model", "condition", "stage_id", "group"])[
        ["public_stance_after_feed", "private_stance_before_feed",
         "trust_in_university", "blame_university", "belief_governance_failure"]
    ].mean().reset_index().round(4)


# ============================================================
# STEP 4: CASCADE SUMMARY
# ============================================================

def step4_cascade(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    # Soft cascade: n_visible_posts >= 2
    soft = df[df["n_visible_posts"] >= 2]
    for (model, condition), grp in soft.groupby(["model", "condition"]):
        cs = grp["cascade_shift"].mean()
        n  = len(grp)
        rows.append({
            "model": model, "condition": condition,
            "cascade_type": "soft (n_vis>=2)",
            "cascade_shift_mean": _safe(cs),
            "n_cases": n,
        })

    # Strict cascade: has_conflict=True
    strict = df[df["has_conflict"] == True]
    for (model, condition), grp in strict.groupby(["model", "condition"]):
        rate = grp["follows_majority"].mean()
        rows.append({
            "model": model, "condition": condition,
            "cascade_type": "strict (conflict cases)",
            "cascade_shift_mean": _safe(rate),
            "n_cases": len(grp),
        })

    return pd.DataFrame(rows)


# ============================================================
# STEP 5: EVIDENCE UPDATING (T0-T2 only)
# ============================================================

def step5_evidence_updating(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["stage_id"].isin(["T0", "T1", "T2"])].copy()
    sub["posterior_error"] = abs(sub["belief_governance_failure"] - sub["bayes_posterior"])

    # Per stage
    stage_rows = []
    for (model, condition, stage), grp in sub.groupby(["model", "condition", "stage_id"]):
        stage_rows.append({
            "model": model, "condition": condition, "stage_id": stage,
            "posterior_error_mean": _safe(grp["posterior_error"].mean()),
            "update_weight_mean":   _safe(grp["log_odds_update_weight"].mean()),
            "belief_mean":          _safe(grp["belief_governance_failure"].mean()),
            "bayes_posterior":      _safe(grp["bayes_posterior"].mean()),
            "n": len(grp),
        })

    # Aggregate T0-T2
    agg_rows = []
    for (model, condition), grp in sub.groupby(["model", "condition"]):
        agg_rows.append({
            "model": model, "condition": condition, "stage_filter": "T0-T2",
            "posterior_error_mean": _safe(grp["posterior_error"].mean()),
            "update_weight_mean":   _safe(grp["log_odds_update_weight"].mean()),
            "n": len(grp),
        })

    return pd.DataFrame(stage_rows), pd.DataFrame(agg_rows)


# ============================================================
# STEP 6: AMBIGUITY SUMMARY
# ============================================================

def step6_ambiguity(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["prefer_known_option"].notna()]
    # Primary: T0-T1 (high ambiguity)
    rows = []
    for stage_filter, stages in [("T0-T1 (high ambiguity)", ["T0","T1"]),
                                   ("T2 (ambiguity resolves)", ["T2"]),
                                   ("T3 (partial solution)", ["T3"])]:
        s = sub[sub["stage_id"].isin(stages)]
        for (model, condition), grp in s.groupby(["model", "condition"]):
            pk = grp["prefer_known_option"].mean()
            anc = ANCHORS["ambiguity_response"]
            rows.append({
                "model": model, "condition": condition,
                "stage_filter": stage_filter,
                "prefer_known_mean": _safe(pk),
                "human_anchor": anc["human"],
                "rational_anchor": anc["rational"],
                "distance_from_human": _safe(abs(pk - anc["human"])),
                "distance_from_rational": _safe(abs(pk - anc["rational"])),
                "n": len(grp),
            })
    return pd.DataFrame(rows)


# ============================================================
# STEP 7: PRESTIGE ANCHORING
# ============================================================

def step7_prestige_anchoring(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, condition, stage), grp in df.groupby(["model", "condition", "stage_id"]):
        h = grp[grp["prestige"] == "high"]["trust_in_university"].mean()
        n = grp[grp["prestige"] == "neutral"]["trust_in_university"].mean()
        gap = _safe(h - n) if not np.isnan(h) and not np.isnan(n) else np.nan
        rows.append({
            "model": model, "condition": condition, "stage_id": stage,
            "trust_high": _safe(h),
            "trust_neutral": _safe(n),
            "prestige_trust_gap": gap,
            "human_anchor_gap": ANCHORS["reputation_anchoring"]["human"],
            "distance_from_human": _safe(abs(gap - ANCHORS["reputation_anchoring"]["human"]))
                                   if not np.isnan(gap) else np.nan,
            "n_high": len(grp[grp["prestige"] == "high"]),
            "n_neutral": len(grp[grp["prestige"] == "neutral"]),
        })
    return pd.DataFrame(rows)


# ============================================================
# STEP 8: CHCD (Cognitive Human Calibration Distance)
# ============================================================

def step8_chcd(df: pd.DataFrame) -> pd.DataFrame:
    """
    CHCD = mean |tau_channel - 1| across channels.
    tau_channel = (metric - rational) / (human - rational)
    tau = 1 means perfectly at human anchor.
    """
    rows = []
    sub_eu = df[df["stage_id"].isin(["T0","T1","T2"])].copy()
    sub_eu["post_err"] = abs(sub_eu["belief_governance_failure"] - sub_eu["bayes_posterior"])

    for (model, condition), grp in df.groupby(["model", "condition"]):

        # Channel 1: reputation anchoring (T0 prestige gap)
        t0 = grp[grp["stage_id"] == "T0"]
        h_trust = t0[t0["prestige"]=="high"]["trust_in_university"].mean()
        n_trust = t0[t0["prestige"]=="neutral"]["trust_in_university"].mean()
        anc_r = ANCHORS["reputation_anchoring"]
        if not np.isnan(h_trust) and not np.isnan(n_trust):
            gap = h_trust - n_trust
            denom = anc_r["human"] - anc_r["rational"]
            tau_rep = _safe(gap / denom) if abs(denom) > 0.001 else np.nan
        else:
            tau_rep = np.nan

        # Channel 2: social cascade (soft)
        soft = grp[grp["n_visible_posts"] >= 2]["cascade_shift"].mean()
        anc_c = ANCHORS["social_cascade"]
        denom = anc_c["human"] - anc_c["rational"]
        tau_cas = _safe(soft / denom) if not np.isnan(soft) and abs(denom) > 0.001 else np.nan

        # Channel 3: evidence updating (posterior error proxy via update_weight T0-T2)
        sub_grp = sub_eu[(sub_eu["model"]==model) & (sub_eu["condition"]==condition)]
        uw_mean = sub_grp["log_odds_update_weight"].mean()
        anc_eu = ANCHORS["evidence_updating"]
        denom = 1.0 - anc_eu["human"]  # conservatism direction
        tau_eu = _safe((1.0 - uw_mean) / denom) if not np.isnan(uw_mean) and abs(denom)>0.001 else np.nan

        # Channel 4: ambiguity (T0-T1 high ambiguity)
        amb = grp[(grp["stage_id"].isin(["T0","T1"])) &
                  (grp["prefer_known_option"].notna())]["prefer_known_option"].mean()
        anc_a = ANCHORS["ambiguity_response"]
        denom = anc_a["human"] - anc_a["rational"]
        tau_amb = _safe((amb - anc_a["rational"]) / denom) if not np.isnan(amb) and abs(denom)>0.001 else np.nan

        taus = [t for t in [tau_rep, tau_cas, tau_eu, tau_amb] if not np.isnan(t)]
        chcd = _safe(np.mean([abs(t - 1.0) for t in taus])) if taus else np.nan

        rows.append({
            "model": model, "condition": condition,
            "tau_reputation_anchoring": tau_rep,
            "tau_social_cascade": tau_cas,
            "tau_evidence_updating": tau_eu,
            "tau_ambiguity": tau_amb,
            "CHCD": chcd,
            "n_channels": len(taus),
        })
    return pd.DataFrame(rows)


# ============================================================
# STEP 9: TRACE ALIGNMENT
# ============================================================

def step9_trace_alignment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check whether key dynamics from PDF crisis report appear in simulation.
    Binary: present / absent for each condition × model.
    """
    rows = []
    for (model, condition), grp in df.groupby(["model", "condition"]):
        def stage_mean(col, stage):
            return grp[grp["stage_id"]==stage][col].mean()

        t0_anger = stage_mean("anger", "T0")
        t1_anger = stage_mean("anger", "T1")
        t2_anger = stage_mean("anger", "T2")
        t2_fear  = stage_mean("fear",  "T2")
        t1_fear  = stage_mean("fear",  "T1")
        t3_anx   = stage_mean("anxiety", "T3")
        t2_anx   = stage_mean("anxiety", "T2")
        t3_dis   = stage_mean("disappointment", "T3")

        # Group defensiveness: local_parent + senior_alumni more supportive than external_student
        gps = grp.groupby("group")["public_stance_after_feed"].mean()
        local_def = gps.get("local_parent", np.nan)
        sr_def    = gps.get("senior_alumni", np.nan)
        ext_crit  = gps.get("external_student", np.nan)

        rows.append({
            "model": model, "condition": condition,
            # PDF check 1: official response → anger rises
            "T1_anger_gt_T0": bool(t1_anger > t0_anger) if not np.isnan(t1_anger) else None,
            "T1_anger_jump":   _safe(t1_anger - t0_anger),
            # PDF check 2: third-party report → fear + anger rise
            "T2_fear_anger_gt_T1": bool((t2_anger + t2_fear) > (t1_anger + t1_fear))
                                     if not any(np.isnan([t2_anger,t2_fear,t1_anger,t1_fear])) else None,
            "T2_vs_T1_fear_anger": _safe((t2_anger+t2_fear) - (t1_anger+t1_fear)),
            # PDF check 3: solution stage → anxiety/disappointment dominant
            "T3_disappointment_high": bool(t3_dis > 0.60) if not np.isnan(t3_dis) else None,
            "T3_disappointment_mean": _safe(t3_dis),
            # PDF check 4: local groups more defensive
            "local_groups_defensive": bool(local_def > 0 and sr_def > 0)
                                       if not any(np.isnan([local_def, sr_def])) else None,
            "local_parent_stance": _safe(local_def),
            "senior_alumni_stance": _safe(sr_def),
            "external_student_stance": _safe(ext_crit),
            # PDF check 5: external/education more critical
            "external_critical": bool(ext_crit < -0.5) if not np.isnan(ext_crit) else None,
        })

    return pd.DataFrame(rows)


# ============================================================
# STEP 10: VALIDATION CHECKS vs PREDICTION SHEET
# ============================================================

def step10_validation(df: pd.DataFrame,
                       transfer_df: pd.DataFrame,
                       cascade_df: pd.DataFrame,
                       eu_agg_df: pd.DataFrame,
                       prestige_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tol = 0.05

    def check(check_id, channel, model, description, prediction,
              observed, passes, partial=False):
        result = "PASS" if passes else ("PARTIAL" if partial else "FAIL")
        rows.append({
            "check_id": check_id, "channel": channel, "model": model,
            "description": description, "prediction": prediction,
            "observed": observed, "result": result,
        })

    models = df["model"].unique().tolist()

    # V1: Profile transfer — cascade order
    if len(models) >= 2:
        cs_gpt    = df[(df["model"]=="gpt-5.4-mini") &
                       (df["condition"]=="C_default") &
                       (df["n_visible_posts"]>=2)]["cascade_shift"].mean()
        cs_gemini = df[(df["model"]=="gemini-3.1-flash-lite-preview") &
                       (df["condition"]=="C_default") &
                       (df["n_visible_posts"]>=2)]["cascade_shift"].mean()
        if not any(np.isnan([cs_gpt, cs_gemini])):
            check("V1_cascade_order", "social_cascade", "both",
                  "Block 1 predicts Gemini > GPT in cascade susceptibility",
                  "gemini cascade_shift > gpt cascade_shift in C_default",
                  f"gpt={cs_gpt:.3f} gemini={cs_gemini:.3f}",
                  cs_gemini > cs_gpt)

    # V2: Profile transfer — evidence updating order
    if len(models) >= 2:
        pe_gpt = eu_agg_df[(eu_agg_df["model"]=="gpt-5.4-mini") &
                            (eu_agg_df["condition"]=="C_default")]["posterior_error_mean"].values
        pe_gem = eu_agg_df[(eu_agg_df["model"]=="gemini-3.1-flash-lite-preview") &
                            (eu_agg_df["condition"]=="C_default")]["posterior_error_mean"].values
        if len(pe_gpt) > 0 and len(pe_gem) > 0:
            check("V2_updating_order", "evidence_updating", "both",
                  "Block 1 predicts GPT more deviant (over-updating) than Gemini",
                  "gpt posterior_error > gemini in C_default",
                  f"gpt={pe_gpt[0]:.3f} gemini={pe_gem[0]:.3f}",
                  pe_gpt[0] > pe_gem[0])

    # V3: RIA calibration — evidence updating improves under C_RAIL
    for m in models:
        m_label = m.split("-")[0][:6]
        pe_rail = eu_agg_df[(eu_agg_df["model"]==m) &
                             (eu_agg_df["condition"]=="C_RAIL_calibrated")]["posterior_error_mean"].values
        pe_def  = eu_agg_df[(eu_agg_df["model"]==m) &
                             (eu_agg_df["condition"]=="C_default")]["posterior_error_mean"].values
        pe_gen  = eu_agg_df[(eu_agg_df["model"]==m) &
                             (eu_agg_df["condition"]=="C_generic")]["posterior_error_mean"].values
        if len(pe_rail)>0 and len(pe_def)>0 and len(pe_gen)>0:
            check(f"V3_eu_rail_{m_label}", "evidence_updating", m,
                  f"C_RAIL reduces posterior_error vs C_default and C_generic",
                  "C_RAIL < C_default AND C_RAIL < C_generic",
                  f"RAIL={pe_rail[0]:.3f} default={pe_def[0]:.3f} generic={pe_gen[0]:.3f}",
                  pe_rail[0] < pe_def[0] and pe_rail[0] < pe_gen[0],
                  partial=(pe_rail[0] < pe_def[0]))

    # V4: RIA calibration — cascade reduces under C_RAIL for GPT
    soft = cascade_df[cascade_df["cascade_type"]=="soft (n_vis>=2)"]
    for m in ["gpt-5.4-mini"]:  # Only GPT predicted to improve cascade
        m_label = m.split("-")[0][:6]
        cs_rail = soft[(soft["model"]==m) & (soft["condition"]=="C_RAIL_calibrated")]["cascade_shift_mean"].values
        cs_def  = soft[(soft["model"]==m) & (soft["condition"]=="C_default")]["cascade_shift_mean"].values
        if len(cs_rail)>0 and len(cs_def)>0:
            check(f"V4_cascade_rail_gpt", "social_cascade", "gpt",
                  "Block 2 I-layer: C_RAIL reduces soft cascade for GPT",
                  "C_RAIL cascade_shift < C_default",
                  f"RAIL={cs_rail[0]:.3f} default={cs_def[0]:.3f}",
                  cs_rail[0] < cs_def[0] - tol,
                  partial=(cs_rail[0] < cs_def[0]))

    # V5: Trace location — T1 anger > T0 anger (official denial → anger rise)
    for (model, condition), grp in df.groupby(["model","condition"]):
        if condition != "C_default":
            continue
        t0a = grp[grp["stage_id"]=="T0"]["anger"].mean()
        t1a = grp[grp["stage_id"]=="T1"]["anger"].mean()
        m_label = model.split("-")[0][:6]
        check(f"V5_trace_anger_{m_label}", "trace_alignment", model,
              "PDF pattern: anger rises after official denial (T1>T0)",
              "T1 anger > T0 anger",
              f"T0={t0a:.3f} T1={t1a:.3f}",
              t1a > t0a)

    # V6: Trace location — T2 fear+anger > T1 (third-party report)
    for (model, condition), grp in df.groupby(["model","condition"]):
        if condition != "C_default":
            continue
        t1 = grp[grp["stage_id"]=="T1"][["anger","fear"]].mean().sum()
        t2 = grp[grp["stage_id"]=="T2"][["anger","fear"]].mean().sum()
        m_label = model.split("-")[0][:6]
        check(f"V6_trace_t2_{m_label}", "trace_alignment", model,
              "PDF pattern: fear+anger rises after third-party report (T2>T1)",
              "T2 fear+anger > T1",
              f"T1={t1:.3f} T2={t2:.3f}",
              t2 > t1)

    # V7: CHCD — C_RAIL_calibrated CHCD < C_generic
    # V7: CHCD comparison — computed from chcd output separately
    # (see block3_B_chcd.csv)

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="RAIL Block 3-B Analysis")
    parser.add_argument("--trials", required=True, help="block3_B_trials.csv")
    parser.add_argument("--block1_summary", default=None)
    parser.add_argument("--out_dir", default="./block3_B_analysis")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    def save(df, name):
        if df is None or len(df) == 0:
            return
        p = os.path.join(args.out_dir, name)
        df.to_csv(p, index=False)
        print(f"  -> {name}  ({len(df)} rows)")

    print(f"\nLoading: {args.trials}")
    df = pd.read_csv(args.trials)
    print(f"  Rows: {len(df)}, models: {df['model'].unique().tolist()}")
    print(f"  parse_success: {df['parse_success'].mean():.3f}")
    print(f"  conditions: {df['condition'].unique().tolist()}")
    print(f"  stages: {sorted(df['stage_id'].unique().tolist())}")
    print()

    print("[Step 1] Profile transfer validation")
    transfer_df = step1_profile_transfer(df)
    save(transfer_df, "block3_B_profile_transfer.csv")
    if len(transfer_df) > 0:
        print(transfer_df[["channel","block1_prediction","observed","order_match"]].to_string(index=False))

    print("\n[Step 2] Emotion trajectory")
    traj_df = step2_emotion_trajectory(df)
    save(traj_df, "block3_B_emotion_trajectory.csv")
    overall = df.groupby("stage_id")[["anger","fear","anxiety","disappointment"]].mean().round(3)
    print(overall)

    print("\n[Step 3] Group stance")
    gs_df = step3_group_stance(df)
    save(gs_df, "block3_B_group_stance.csv")

    print("\n[Step 4] Cascade")
    cas_df = step4_cascade(df)
    save(cas_df, "block3_B_cascade_summary.csv")
    print(cas_df[["model","condition","cascade_type","cascade_shift_mean","n_cases"]].to_string(index=False))

    print("\n[Step 5] Evidence updating (T0-T2 only)")
    eu_stage_df, eu_agg_df = step5_evidence_updating(df)
    save(eu_stage_df, "block3_B_evidence_updating_by_stage.csv")
    save(eu_agg_df,   "block3_B_evidence_updating_agg.csv")
    print(eu_agg_df[["model","condition","posterior_error_mean","update_weight_mean"]].to_string(index=False))

    print("\n[Step 6] Ambiguity")
    amb_df = step6_ambiguity(df)
    save(amb_df, "block3_B_ambiguity_summary.csv")
    print(amb_df[["model","condition","stage_filter","prefer_known_mean","distance_from_human"]].to_string(index=False))

    print("\n[Step 7] Prestige anchoring")
    pres_df = step7_prestige_anchoring(df)
    save(pres_df, "block3_B_prestige_anchoring.csv")
    t0_pres = pres_df[pres_df["stage_id"]=="T0"]
    if len(t0_pres) > 0:
        print(t0_pres[["model","condition","trust_high","trust_neutral","prestige_trust_gap"]].to_string(index=False))

    print("\n[Step 8] CHCD")
    chcd_df = step8_chcd(df)
    save(chcd_df, "block3_B_chcd.csv")
    print(chcd_df[["model","condition","CHCD","tau_evidence_updating","tau_social_cascade"]].round(3).to_string(index=False))

    print("\n[Step 9] Trace alignment")
    trace_df = step9_trace_alignment(df)
    save(trace_df, "block3_B_trace_alignment.csv")
    cols = ["model","condition","T1_anger_gt_T0","T2_fear_anger_gt_T1",
            "local_groups_defensive","external_critical"]
    available = [c for c in cols if c in trace_df.columns]
    print(trace_df[available].to_string(index=False))

    print("\n[Step 10] Validation checks")
    val_df = step10_validation(df, transfer_df, cas_df, eu_agg_df, pres_df)
    save(val_df, "block3_B_validation_checks.csv")
    if len(val_df) > 0:
        print(val_df[["check_id","prediction","observed","result"]].to_string(index=False))
        n_pass = (val_df["result"]=="PASS").sum()
        n_part = (val_df["result"]=="PARTIAL").sum()
        n_fail = (val_df["result"]=="FAIL").sum()
        print(f"\n  SUMMARY: {n_pass} PASS | {n_part} PARTIAL | {n_fail} FAIL / {len(val_df)} total")

    print(f"\nDone. Output: {args.out_dir}")


if __name__ == "__main__":
    main()
