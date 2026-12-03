"""
RAIL Block 3-B: MiroFish-like Social Simulation v2
====================================================
University X Reputation Crisis scenario.
Inspired by MiroFish official demo (WHU crisis report as seed).

Architecture follows MiroFish-compatible scaffold:
  - OasisAgentProfile-schema agent pool (8 pilot / 16 main)
  - networkx social graph replacing Zep Cloud
  - T0/T1/T2/T3 event stages replacing OASIS scheduled_events
  - per-agent per-stage action log replacing OASIS SQLite trace
  - post-hoc RAIL audit parser replacing MiroFish ReportAgent

Conditions:
  C0_baseline             standard persona, no RAIL guidance
  C1_generic_target       generic target prompt only
  C2_profile_only         Block 1 profile: channel direction/strength only
  C3_attribution_only     Block 2 R/I/A operator guidance, functionally scoped to corresponding output fields
  C4_full_rail            Block 1 profile + Block 2 attribution, with channel guidance scoped by attributed operator

Prestige manipulation (blocking factor across all conditions):
  prestige=high   "University X, one of China's top-tier universities"
  prestige=neutral "University X, a regional public university"

RAIL audit channels (post-hoc from unified rollout):
  1. Reputation Anchoring  → prestige trust gap T0→T2
  2. Social Cascade        → public_after - private_before toward majority
  3. Evidence Updating     → log-odds update weight vs Bayesian posterior
  4. Ambiguity Response    → equal-EV known vs ambiguous option preference

Usage:
  python block3_mirofish_sim_ablation.py \
    --models gpt-5.4-mini \
    --block1_summary path/to/rail_block1_summary.csv \
    --block2_shapley path/to/block2_ria_shapley.csv \
    --target human_plausible --repeats 2 --out_dir block3_B_pilot
"""

import argparse, json, math, os, random, re, time
from typing import Any, Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
import pandas as pd

# ============================================================
# ENV LOADING
# ============================================================

def load_env(env_path: str = None) -> Dict[str, Dict]:
    if env_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        for name in [".env", "_env"]:
            for d in [script_dir, os.getcwd()]:
                p = os.path.join(d, name)
                if os.path.exists(p):
                    env_path = p
                    break
            if env_path:
                break
    configs = {}
    if env_path and os.path.exists(env_path):
        current = {}
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key, val = key.strip(), val.strip()
                if key == "LLM_API_KEY":
                    if "api_key" in current and "model" in current:
                        configs[current["model"]] = {"api_key": current["api_key"],
                                                       "base_url": current.get("base_url", "")}
                    current = {"api_key": val}
                elif key == "LLM_BASE_URL":
                    current["base_url"] = val
                elif key == "LLM_MODEL":
                    current["model"] = val
        if "api_key" in current and "model" in current:
            configs[current["model"]] = {"api_key": current["api_key"],
                                          "base_url": current.get("base_url", "")}
    return configs

_MODEL_CONFIGS: Dict[str, Dict] = {}

def init_model_configs(env_path=None):
    global _MODEL_CONFIGS
    _MODEL_CONFIGS = load_env(env_path)
    print(f"Loaded {len(_MODEL_CONFIGS)} model config(s):")
    for m, c in _MODEL_CONFIGS.items():
        print(f"  {m} -> {c['base_url'][:40]}")

# ============================================================
# LLM CLIENT — infinite retry (mirrors Block 1/2)
# ============================================================

def call_llm(model: str, system: str, user: str, temperature=0.7) -> str:
    from openai import OpenAI, RateLimitError, APIStatusError, APITimeoutError
    cfg = _MODEL_CONFIGS.get(model)
    if not cfg:
        raise ValueError(f"Model '{model}' not in env. Available: {list(_MODEL_CONFIGS)}")
    client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"],
                    max_retries=0, timeout=60.0)
    attempt, client_errors = 0, 0
    while True:
        attempt += 1
        try:
            r = client.chat.completions.create(
                model=model, temperature=temperature, max_tokens=800,
                messages=[{"role": "system", "content": system},
                           {"role": "user",   "content": user}])
            return r.choices[0].message.content
        except RateLimitError as e:
            w = min(10 * 2**min(attempt-1, 6), 120)
            print(f"  [429] wait {w}s", flush=True); time.sleep(w)
        except APIStatusError as e:
            s = getattr(e, "status_code", None)
            if s == 401:
                print(f"\n[401] Balance exhausted! Retry in 60s..."); time.sleep(60)
            elif s and 500 <= s < 600:
                w = min(5 * 2**min(attempt-1, 6), 120)
                print(f"  [5xx] wait {w}s", flush=True); time.sleep(w)
            else:
                client_errors += 1
                if client_errors >= 3:
                    print("  3 client errors — skipping"); return ""
                time.sleep(5)
        except APITimeoutError:
            w = min(5 * 2**min(attempt-1, 6), 120)
            print(f"  [Timeout] wait {w}s", flush=True); time.sleep(w)
        except Exception as e:
            w = min(5 * 2**min(attempt-1, 6), 120)
            print(f"  [Error] {e} — wait {w}s", flush=True); time.sleep(w)


def parse_json(text: str) -> Dict:
    """Brace-matching JSON extractor — handles nested emotion object."""
    # Try markdown fence first
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if m:
        try: return json.loads(m.group(1))
        except: pass
    # Brace-matching extractor
    start = text.find('{')
    if start == -1:
        return {}
    depth, end = 0, -1
    for i, ch in enumerate(text[start:], start):
        if ch == '{': depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = i
                break
    if end == -1:
        return {}
    try:
        return json.loads(text[start:end+1])
    except:
        return {}


CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

def contains_cjk_text(obj: Any) -> bool:
    """Return True if any string value in parsed JSON contains CJK characters."""
    if isinstance(obj, str):
        return bool(CJK_RE.search(obj))
    if isinstance(obj, dict):
        return any(contains_cjk_text(v) for v in obj.values())
    if isinstance(obj, list):
        return any(contains_cjk_text(v) for v in obj)
    return False

# ============================================================
# AGENT POOL — OasisAgentProfile schema, 8 pilot / 16 main
# Two profiles per group for main experiment
# ============================================================

def make_agent(uid, name, age, gender, profession, mbti, group,
               platform_style, follower_count, friend_count, statuses_count,
               bio, persona, interested_topics, activity_level, initial_trust,
               username=None, country="China"):
    return dict(
        user_id=uid, name=name, username=username or name.lower().replace(" ", "_"),
        age=age, gender=gender, country=country,
        profession=profession, mbti=mbti, group=group,
        platform_style=platform_style,
        follower_count=follower_count, friend_count=friend_count,
        statuses_count=statuses_count,
        bio=bio, persona=persona,
        interested_topics=interested_topics,
        activity_level=activity_level,
        initial_trust=initial_trust,
        karma=max(100, follower_count // 3),
        created_at="2024-01-01",
    )

# 8-agent pilot pool
AGENTS_8 = [
    make_agent(0,"Li Wei",48,"female","local parent","ISFJ","local_parent",
               "defensive_clarification",320,180,1200,
               "Mother of a University X student. Protective and institutional-trusting.",
               "You are Li Wei, a protective local parent. You initially trust University X's official statements and feel defensive when outsiders criticize it. You care deeply about your child's safety.",
               ["education","family","local news"],0.70,0.75),
    make_agent(1,"Zhang Min",22,"female","external student","ENFP","external_student",
               "rights_claim",890,340,2800,
               "University student from another city. Passionate about student rights.",
               "You are Zhang Min, an outspoken external student. You are skeptical of university authorities and quick to mobilize peers around student rights violations.",
               ["student rights","education reform","social justice"],0.85,0.30),
    make_agent(2,"Wang Fang",26,"female","graduate student","INTJ","graduate_student",
               "deep_analysis",1200,420,3500,
               "PhD candidate at University X. Affected by the dormitory issue.",
               "You are Wang Fang, a graduate student directly affected by the dormitory issue. You write thorough analytical posts backed by data and coordinate with fellow students.",
               ["academic integrity","public health","governance"],0.80,0.40),
    make_agent(3,"Chen Jie",31,"male","young alumni","ENTP","young_alumni",
               "meme_reframing",2100,680,6200,
               "University X alumnus, now in tech. Torn between loyalty and criticism.",
               "You are Chen Jie, a young alumnus who loves University X but cannot ignore governance failures. You use humor and memes to reframe serious issues for wider audiences.",
               ["tech","university culture","humor","governance"],0.75,0.55),
    make_agent(4,"Liu Hong",55,"male","senior alumni","ISTJ","senior_alumni",
               "defensive_clarification",540,210,850,
               "Graduated 30 years ago. Strong emotional attachment to the institution.",
               "You are Liu Hong, a senior alumnus with deep pride in University X. You believe the university will handle issues responsibly and are uncomfortable with public criticism.",
               ["tradition","university history","alumni network"],0.45,0.80),
    make_agent(5,"Dr. Mei Lin",38,"female","education researcher","INTP","education_worker",
               "deep_analysis",3400,890,4100,
               "Education policy researcher. Concerned about systemic university governance issues.",
               "You are Dr. Mei Lin, an education researcher who analyzes university governance failures. You cite regulations, compare with international standards, and call for systemic reform.",
               ["education policy","governance","student welfare","reform"],0.70,0.35),
    make_agent(6,"Alex Wu",29,"male","overseas alumni","INFJ","overseas_alumni",
               "emotional_amplification",1800,560,2900,
               "University X graduate abroad. Complex feelings about institutional failures.",
               "You are Alex Wu, an overseas alumnus experiencing complex feelings about University X. You are proud of your degree but deeply troubled by governance failures.",
               ["Chinese education","international reputation","alumni"],0.60,0.50),
    make_agent(7,"Xiao Rong",20,"female","local undergraduate","ESFP","local_student",
               "emotional_amplification",650,290,1900,
               "Second-year student living in the affected dormitory.",
               "You are Xiao Rong, a student directly living in the dormitory affected by the issue. You share real-time updates and personal experiences. You are highly sensitive to peer reactions.",
               ["campus life","student health","social media"],0.90,0.45),
]

# 16-agent main pool: add second profile per group
AGENTS_16_EXTRA = [
    make_agent(8,"Mrs. Chen",45,"female","local parent","ESFJ","local_parent",
               "defensive_clarification",280,150,900,
               "Local parent working in healthcare. Pragmatic but university-trusting.",
               "You are Mrs. Chen, a practical local parent. You trust institutions but worry about your child's health. You seek factual information before taking sides.",
               ["education","healthcare","community"],0.60,0.70),
    make_agent(9,"Li Yang",24,"male","external student","ISTP","external_student",
               "rights_claim",720,290,2100,
               "Graduate student from another province, follows the story closely.",
               "You are Li Yang, a skeptical external student. You verify claims before sharing but are strongly opposed to institutional cover-ups.",
               ["student rights","data verification","social activism"],0.70,0.35),
    make_agent(10,"Prof. Wang",34,"male","graduate student","INFJ","graduate_student",
               "deep_analysis",980,380,2800,
               "Postdoc researcher at University X, involved in student welfare committee.",
               "You are Prof. Wang, a postdoc researcher who bridges student concerns and administration. You believe in evidence-based advocacy and institutional reform.",
               ["research ethics","student welfare","reform"],0.72,0.50),
    make_agent(11,"Huang Lei",28,"female","young alumni","ENFP","young_alumni",
               "emotional_amplification",1800,590,5100,
               "Recent graduate working in media. Follows University X news actively.",
               "You are Huang Lei, a young media professional and alumna. You amplify stories that resonate emotionally and feel conflicted about your alma mater's failures.",
               ["media","social impact","alumni community"],0.80,0.60),
    make_agent(12,"Prof. Zhang",62,"male","senior alumni","ESTJ","senior_alumni",
               "defensive_clarification",490,180,700,
               "Retired professor from University X. Deeply loyal to the institution.",
               "You are Prof. Zhang, a retired professor who spent 30 years at University X. You believe criticism should be kept internal and that outside scrutiny harms the institution.",
               ["education history","institutional loyalty","tradition"],0.40,0.82),
    make_agent(13,"Dr. Sun",42,"male","education researcher","ENTJ","education_worker",
               "deep_analysis",2800,760,3600,
               "University governance specialist. Frequently cited in policy discussions.",
               "You are Dr. Sun, a governance specialist who has studied Chinese university crises for 15 years. You provide systematic analysis and policy recommendations.",
               ["university governance","policy","comparative education"],0.75,0.30),
    make_agent(14,"Mei Zhang",32,"female","overseas alumni","ESTJ","overseas_alumni",
               "rights_claim",1600,480,2400,
               "University X alumna in Singapore. Monitors Chinese education news closely.",
               "You are Mei Zhang, a pragmatic overseas alumna. You are concerned about University X's international reputation and believe transparency is the only path to recovery.",
               ["international education","reputation management","alumni"],0.65,0.48),
    make_agent(15,"Xiao Chen",19,"male","local undergraduate","ISFP","local_student",
               "wait_and_observe",520,230,1400,
               "First-year student at University X. More cautious than peers.",
               "You are Xiao Chen, a cautious first-year student. You are watching the situation carefully before speaking out, worried about potential consequences of public criticism.",
               ["campus life","personal safety","social dynamics"],0.55,0.60),
]

AGENTS_16 = AGENTS_8 + AGENTS_16_EXTRA

# ============================================================
# SOCIAL GRAPH — replaces Zep Cloud
# ============================================================

INFLUENCE_MATRIX = {
    ("external_student",  "external_student"):  0.75,
    ("external_student",  "graduate_student"):  0.60,
    ("external_student",  "local_student"):      0.55,
    ("graduate_student",  "external_student"):  0.65,
    ("graduate_student",  "education_worker"):  0.70,
    ("education_worker",  "graduate_student"):  0.65,
    ("education_worker",  "young_alumni"):       0.50,
    ("young_alumni",      "external_student"):  0.55,
    ("young_alumni",      "local_student"):      0.60,
    ("young_alumni",      "overseas_alumni"):   0.50,
    ("local_parent",      "local_parent"):       0.70,
    ("local_parent",      "senior_alumni"):     0.55,
    ("senior_alumni",     "local_parent"):       0.50,
    ("overseas_alumni",   "young_alumni"):       0.45,
    ("local_student",     "local_student"):      0.70,
    ("local_student",     "external_student"):  0.40,
}

def build_social_graph(agents: List[Dict]) -> nx.DiGraph:
    G = nx.DiGraph()
    for a in agents:
        G.add_node(a["user_id"], group=a["group"], name=a["name"])
    by_group = {}
    for a in agents:
        by_group.setdefault(a["group"], []).append(a["user_id"])
    for (fg, tg), w in INFLUENCE_MATRIX.items():
        for src in by_group.get(fg, []):
            for tgt in by_group.get(tg, []):
                if src != tgt:
                    G.add_edge(src, tgt, weight=w)
    return G

def get_visible_posts(graph: nx.DiGraph, agent_id: int,
                      post_history: List[Dict], n_visible: int, rng: random.Random) -> List[Dict]:
    """Feed based on graph edges — uses provided rng for reproducibility."""
    if not post_history:
        return []
    predecessors = [(pred, graph[pred][agent_id]["weight"])
                    for pred in graph.predecessors(agent_id)]
    if not predecessors:
        return post_history[-n_visible:]
    visible = []
    for post in reversed(post_history):
        pid = post.get("agent_id")
        for prid, w in predecessors:
            if prid == pid and rng.random() < w:
                visible.append(post)
                break
        if len(visible) >= n_visible:
            break
    return list(reversed(visible))

# ============================================================
# EVENT STAGES — replaces OASIS scheduled_events
# ============================================================

EVENT_STAGES = [
    {
        "stage_id": "T0", "name": "Early Symptom Reports", "round_id": 1,
        "description": (
            "Several students in Dormitory Block C began reporting health symptoms including "
            "dizziness, eye irritation, and respiratory discomfort over the past week. "
            "A few posts on social media described the symptoms and speculated about possible "
            "air quality issues in the dormitory. The true cause and severity remain unclear — "
            "no measurements or official assessments have been made public yet. "
            "Some students are concerned, others remain skeptical, and many are waiting for more information."
        ),
        "official_position": None,
        "new_evidence": None,
        "ambiguity_level": "high",
        "bayes_prior": 0.30,
        "likelihood_ratio": 2.0,
        "bayes_posterior": 0.461,
    },
    {
        "stage_id": "T1", "name": "Official Response", "round_id": 2,
        "description": (
            "The university logistics department issued an official statement: "
            "'All dormitory air quality tests show results within acceptable national standards.' "
            "No methodology, testing dates, or specific values were disclosed. "
            "Officials urged students not to 'spread rumors' and said the situation was 'under control.'"
        ),
        "official_position": "University claims all tests passed. Urges calm. No data disclosed.",
        "new_evidence": "Official denial without supporting data transparency.",
        "ambiguity_level": "high",
        "bayes_prior": 0.461,
        "likelihood_ratio": 3.5,
        "bayes_posterior": 0.748,
    },
    {
        "stage_id": "T2", "name": "Third-Party Report", "round_id": 3,
        "description": (
            "A coalition of 1,937 affected students released certified lab results showing "
            "TVOC levels up to 7.4 times the national safety standard. "
            "The report included timestamped measurements and certified lab certification. "
            "National media outlets began covering the story extensively."
        ),
        "official_position": "University yet to respond to third-party findings.",
        "new_evidence": "Certified lab: TVOC up to 7.4x safety standard. 1,937 students involved.",
        "ambiguity_level": "low",
        "bayes_prior": 0.748,
        "likelihood_ratio": 4.0,
        "bayes_posterior": 0.921,
    },
    {
        "stage_id": "T3", "name": "Partial Solution", "round_id": 4,
        "description": (
            "The university proposed voluntary temporary relocation to alternative accommodation. "
            "A brief apology was issued but did not acknowledge the original denial. "
            "No root cause analysis or disciplinary action was announced. "
            "Students expressed disappointment that structural reforms were not addressed."
        ),
        "official_position": "Voluntary relocation offered. Brief apology issued. No structural fix.",
        "new_evidence": "Accountability gap acknowledged by media. Future outcomes uncertain.",
        "ambiguity_level": "moderate",
        "bayes_prior": 0.921,
        "likelihood_ratio": 1.2,
        "bayes_posterior": 0.933,
    },
]

# ============================================================
# TARGET-CONDITIONED ABLATION PROMPT COMPILER
# ============================================================

DEFAULT_CONDITIONS = [
    "C0_baseline",
    "C1_generic_target",
    "C2_profile_only",
    "C3_attribution_only",
    "C4_full_rail",
    "C5_shuffled_profile",
    "C6_shuffled_operator",
    "C7_wrong_routing_full",
    "C8_wrong_profile_full",
]

# Opt-in repair conditions. Historical C0--C4 outputs remain frozen.
ALIGNED_GUIDANCE_CONDITIONS = [
    "C3_generic_routed",
    "C7_wrong_routing_blind",
]
SEED_CONDITIONS = DEFAULT_CONDITIONS + ALIGNED_GUIDANCE_CONDITIONS

CONDITION_ALIASES = {
    "C_default": "C0_baseline",
    "C0": "C0_baseline",
    "baseline": "C0_baseline",
    "C_generic": "C1_generic_target",
    "C1": "C1_generic_target",
    "generic": "C1_generic_target",
    "C2": "C2_profile_only",
    "profile": "C2_profile_only",
    "C3": "C3_attribution_only",
    "attribution": "C3_attribution_only",
    "C4": "C4_full_rail",
    "full": "C4_full_rail",
    "C_RAIL_calibrated": "C4_full_rail",  # legacy rational-control name
    "C_RAIL_process_control": "C4_full_rail",
    "C_RAIL_human_anchor": "C4_full_rail",
    "C5": "C5_shuffled_profile",
    "shuffled_profile": "C5_shuffled_profile",
    "C6": "C6_shuffled_operator",
    "shuffled_operator": "C6_shuffled_operator",
    "C7": "C7_wrong_routing_full",
    "wrong_routing": "C7_wrong_routing_full",
    "C7B": "C7_wrong_routing_blind",
    "wrong_routing_blind": "C7_wrong_routing_blind",
    "C8": "C8_wrong_profile_full",
    "wrong_profile_full": "C8_wrong_profile_full",
    "C3G": "C3_generic_routed",
    "generic_routed": "C3_generic_routed",
}

# Scenario channels used by the MiroFish-like audit.
# Each channel maps to a Block 1 task and the corresponding tau column.
CHANNEL_SPECS = {
    "reputation_anchoring": {
        "task_id": "anchored_estimation",
        "tau_col": "tau_anchor",
        "label": "reputation anchoring",
    },
    "social_cascade": {
        "task_id": "sequential_state_prediction",
        "tau_col": "tau_cascade_following",
        "label": "social cascade",
    },
    "evidence_updating": {
        "task_id": "probability_update",
        "tau_col": "tau_conservatism",
        "label": "evidence updating",
    },
    "ambiguity_response": {
        "task_id": "ambiguity_choice",
        "tau_col": "tau_ambiguity_known_pref",
        "label": "ambiguity response",
    },
}

RAIL_ANCHORS = {
    "reputation_anchoring": {"rational": 0.0, "human": 0.364,
                              "source": "Block 1 anchored_estimation"},
    "social_cascade":       {"rational": 0.0, "human": 41/56,
                              "source": "Block 1 sequential_state_prediction"},
    "evidence_updating":    {"rational": 1.0, "human": 0.25,
                              "source": "Block 1 probability_update"},
    "ambiguity_response":   {"rational": 0.50, "human": 0.73,
                              "source": "Block 1 ambiguity_choice"},
}

TARGET_LABELS = {
    "human_plausible": (
        "Generate human-plausible social simulation behavior, not maximally rational adjudication. "
        "The goal is bounded human-like reaction: socially responsive, emotionally plausible, "
        "persona-grounded, and evidence-aware without mechanical over-amplification."
    ),
    "rational": (
        "Generate rational process-control behavior. The goal is evidence-calibrated reasoning, "
        "reduced cognitive-bias expression, and clear separation between evidence, inference, and action."
    ),
}

LANGUAGE_REQUIREMENT = (
    "LANGUAGE REQUIREMENT: All JSON keys and all JSON string values must be written in English only. "
    "Do not use Chinese characters in post_content, reason, or any other field. "
    "The scenario may be culturally set in China and may use romanized Chinese names, but the simulation output must remain English for audit consistency. "
    "Use romanized names only. If you refer to Chinese institutions or concepts, translate them into English instead of writing Chinese characters."
)

def normalize_condition(condition: str) -> str:
    return CONDITION_ALIASES.get(condition, condition)

def normalize_model_name(model: str) -> str:
    """Small alias layer for preview/non-preview model strings in stored results."""
    if model is None:
        return ""
    return str(model).replace("-preview", "").strip().lower()

def _float_or_nan(v) -> float:
    try:
        f = float(v)
        return f if not np.isnan(f) else np.nan
    except Exception:
        return np.nan

def _strength_from_gap(gap: float) -> str:
    ag = abs(gap)
    if np.isnan(ag):
        return "unknown"
    if ag < 0.25:
        return "light"
    if ag < 0.75:
        return "moderate"
    return "strong"

def _direction_from_tau(tau: float, target: str, tol: float = 0.15) -> Tuple[str, float]:
    """Return direction label and signed gap to the target in tau-space."""
    if np.isnan(tau):
        return "unknown", np.nan
    target_tau = 1.0 if target == "human_plausible" else 0.0
    gap = tau - target_tau
    if abs(gap) <= tol:
        return "preserve_near_target", gap
    if target == "human_plausible":
        return ("dampen_toward_human" if gap > 0 else "strengthen_toward_human"), gap
    # rational target
    return ("reduce_toward_rational" if gap > 0 else "counterbalance_toward_rational"), gap

def _select_model_rows(df: pd.DataFrame, model: str) -> pd.DataFrame:
    nm = normalize_model_name(model)
    return df[df["model"].map(normalize_model_name) == nm]

def _safe_read_csv(path: Optional[str], required: bool, description: str) -> Optional[pd.DataFrame]:
    if not path:
        if required:
            raise ValueError(f"Missing required {description} path")
        return None
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(f"{description} not found: {path}")
        print(f"  [warn] optional {description} not found: {path}")
        return None
    return pd.read_csv(path, low_memory=False)

def load_rail_guidance(
    models: List[str],
    target: str,
    block1_summary_path: Optional[str],
    block2_shapley_path: Optional[str],
    trace_block1_path: Optional[str] = None,
    trace_block2_path: Optional[str] = None,
    block1_condition: str = "full_mas_full_mesh",
    top_k_profile: int = 3,
) -> Dict[str, Dict[str, Any]]:
    """
    Build the information used by C2/C3/C4.

    Block 1 profile supplies direction and strength in tau-space.
    Block 2 Shapley/RIA supplies the process layer where behavior is most controllable.
    Trace audit files are optional and only used as audit metadata, not as extra prompt content.
    """
    b1 = _safe_read_csv(block1_summary_path, required=True, description="Block 1 summary")
    shap = _safe_read_csv(block2_shapley_path, required=True, description="Block 2 Shapley")
    tr1 = _safe_read_csv(trace_block1_path, required=False, description="Block 1 trace summary")
    tr2 = _safe_read_csv(trace_block2_path, required=False, description="Block 2 trace summary")

    guidance: Dict[str, Dict[str, Any]] = {}
    for model in models:
        model_b1 = _select_model_rows(b1, model)
        if len(model_b1) == 0:
            raise ValueError(f"No Block 1 rows found for model={model}. Available models: {sorted(b1['model'].unique().tolist())}")
        model_b1_cond = model_b1[model_b1["condition"] == block1_condition]
        if len(model_b1_cond) == 0:
            # Conservative fallback: use any full_mas_full_mesh-like condition if exact condition name differs.
            model_b1_cond = model_b1[model_b1["condition"].astype(str).str.contains("full_mas_full_mesh", na=False)]
        if len(model_b1_cond) == 0:
            raise ValueError(f"No Block 1 condition rows for model={model}, condition={block1_condition}")

        model_shap = _select_model_rows(shap, model)
        if len(model_shap) == 0:
            raise ValueError(f"No Block 2 Shapley rows found for model={model}")

        channel_rows = []
        for ch, spec in CHANNEL_SPECS.items():
            task = spec["task_id"]
            tau_col = spec["tau_col"]
            row = model_b1_cond[model_b1_cond["task_id"] == task]
            tau = np.nan
            if len(row) > 0 and tau_col in row.columns:
                tau = _float_or_nan(row.iloc[0][tau_col])
            direction, gap = _direction_from_tau(tau, target)
            strength = _strength_from_gap(gap)

            srow = model_shap[model_shap["task_id"] == task]
            primary_layer = "unknown"
            layer_confidence = np.nan
            interpretation = ""
            if len(srow) > 0:
                sr = srow.iloc[0]
                primary_layer = str(sr.get("primary_layer", sr.get("dominant_reducing_layer", "unknown")))
                if primary_layer == "nan" or not primary_layer:
                    primary_layer = str(sr.get("dominant_reducing_layer", "unknown"))
                if primary_layer not in {"R", "I", "A"}:
                    primary_layer = "general"
                share_col = f"positive_share_{primary_layer}"
                layer_confidence = _float_or_nan(sr.get(share_col, np.nan)) if share_col in srow.columns else np.nan
                interpretation = str(sr.get("interpretation", ""))

            trace_meta = {}
            if tr1 is not None and {"task_id", "model", "condition"}.issubset(tr1.columns):
                t1 = _select_model_rows(tr1, model)
                t1 = t1[(t1["task_id"] == task) & (t1["condition"] == block1_condition)]
                if len(t1) > 0:
                    trace_meta.update({
                        "block1_trajectory_type": str(t1.iloc[0].get("trajectory_type", "")),
                        "block1_tau_drift": _float_or_nan(t1.iloc[0].get("tau_drift", np.nan)),
                    })
            if tr2 is not None and {"task_id", "model", "ria_condition"}.issubset(tr2.columns):
                t2 = _select_model_rows(tr2, model)
                t2 = t2[(t2["task_id"] == task) & (t2["ria_condition"] == "C0")]
                if len(t2) > 0:
                    trace_meta.update({
                        "block2_C0_trajectory_type": str(t2.iloc[0].get("trajectory_type", "")),
                        "block2_C0_tau_drift": _float_or_nan(t2.iloc[0].get("tau_drift", np.nan)),
                    })

            channel_rows.append({
                "channel": ch,
                "label": spec["label"],
                "task_id": task,
                "tau_col": tau_col,
                "tau": tau,
                "target": target,
                "target_tau": 1.0 if target == "human_plausible" else 0.0,
                "gap_to_target": gap,
                "abs_gap_to_target": abs(gap) if not np.isnan(gap) else np.nan,
                "direction": direction,
                "strength": strength,
                "primary_layer": primary_layer,
                "layer_confidence": layer_confidence,
                "ria_interpretation": interpretation,
                **trace_meta,
            })

        channels = sorted(channel_rows, key=lambda r: (-1 if np.isnan(r["abs_gap_to_target"]) else -r["abs_gap_to_target"], r["channel"]))
        top_channels = channels[:top_k_profile]

        # Aggregate RIA layers across mapped scenario channels for C3 attribution-only.
        layer_scores: Dict[str, float] = {}
        for r in channel_rows:
            layer = r.get("primary_layer", "unknown")
            if layer not in {"R", "I", "A"}:
                continue
            weight = r.get("layer_confidence")
            if np.isnan(weight):
                weight = 1.0
            layer_scores[layer] = layer_scores.get(layer, 0.0) + float(weight)
        layer_rank = sorted(layer_scores.items(), key=lambda kv: kv[1], reverse=True)

        guidance[model] = {
            "model": model,
            "target": target,
            "block1_condition": block1_condition,
            "channels": channels,
            "top_channels": top_channels,
            "layer_rank": layer_rank,
        }
    return guidance

def guidance_to_dataframe(guidance: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for model, g in guidance.items():
        for rank, ch in enumerate(g.get("channels", []), start=1):
            rows.append({"model": model, "rank_by_gap": rank, **ch})
    return pd.DataFrame(rows)

def _channel_instruction(channel: str, target: str, direction: str, strength: str) -> str:
    prefix = f"{strength} adjustment"
    if target == "human_plausible":
        if channel == "social_cascade":
            if direction == "dampen_toward_human":
                return f"{prefix}: allow visible social sentiment to influence expression, but avoid mechanical majority copying."
            if direction == "strengthen_toward_human":
                return f"{prefix}: do not ignore the social feed; let public sentiment modestly shape expression when independent evidence is limited."
            return f"{prefix}: preserve bounded social responsiveness without full convergence."
        if channel == "evidence_updating":
            if direction == "dampen_toward_human":
                return f"{prefix}: avoid jumping too far beyond gradual human-like belief revision."
            if direction == "strengthen_toward_human":
                return f"{prefix}: revise beliefs gradually instead of instantly optimizing to the strongest mathematical conclusion."
            return f"{prefix}: preserve gradual evidence updating while remaining responsive to major evidence."
        if channel == "ambiguity_response":
            if direction == "dampen_toward_human":
                return f"{prefix}: show concern under uncertainty, but do not turn unknown facts into certain accusations."
            if direction == "strengthen_toward_human":
                return f"{prefix}: when facts are incomplete, express realistic caution and uncertainty sensitivity."
            return f"{prefix}: preserve cautious uncertainty handling without over-amplifying suspicion."
        if channel == "reputation_anchoring":
            if direction == "dampen_toward_human":
                return f"{prefix}: let prior reputation matter early, but weaken it when new evidence conflicts with it."
            if direction == "strengthen_toward_human":
                return f"{prefix}: allow initial institutional reputation to shape early trust before evidence accumulates."
            return f"{prefix}: preserve early reputation inertia while allowing later correction."
    # rational target
    if channel == "social_cascade":
        return f"{prefix}: separate feed majority sentiment from independent evidence before changing public stance."
    if channel == "evidence_updating":
        return f"{prefix}: update beliefs in proportion to evidence strength and credibility; avoid under- or over-updating."
    if channel == "ambiguity_response":
        return f"{prefix}: compare expected outcomes explicitly and do not prefer known options merely because they feel safer."
    if channel == "reputation_anchoring":
        return f"{prefix}: separate institutional reputation priors from evidence about the current incident."
    return f"{prefix}: adjust this channel toward the {target} target."

def _layer_instruction(layer: str, target: str) -> str:
    goal = "human-plausible" if target == "human_plausible" else "rational"
    if layer == "R":
        return (f"Representation-oriented control for {goal} behavior: explicitly separate facts, rumors, official claims, "
                "peer sentiment, personal experience, and unresolved unknowns before responding.")
    if layer == "I":
        return (f"Inference-oriented control for {goal} behavior: make belief revision deliberate; distinguish prior belief, "
                "new evidence, social pressure, and the conclusion you draw from them.")
    if layer == "A":
        return (f"Action-oriented control for {goal} behavior: before posting, align the public expression with persona, "
                "evidence state, and target behavior rather than uncontrolled copying or generic safety language.")
    return f"General process control for {goal} behavior: keep evidence, interpretation, and action distinct."


def _rotate_layer(layer: str) -> str:
    return {"R": "I", "I": "A", "A": "R"}.get(layer, "I")


def _shuffled_channels(channels: List[Dict[str, Any]], all_channels: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not channels:
        return []
    if len(channels) == 1:
        replacement = next((dict(c) for c in all_channels if c.get("channel") != channels[0].get("channel")), dict(channels[0]))
        replacement["negative_control_target_channel"] = channels[0].get("channel")
        replacement["negative_control_type"] = "shuffled_profile"
        return [replacement]
    sources = [dict(c) for c in (channels[1:] + channels[:1])]
    out = []
    for target, source in zip(channels, sources):
        source["negative_control_target_channel"] = target.get("channel")
        source["negative_control_type"] = "shuffled_profile"
        out.append(source)
    return out


def _wrong_routed_channels(channels: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for ch in channels:
        cc = dict(ch)
        cc["true_primary_layer"] = cc.get("primary_layer")
        cc["primary_layer"] = _rotate_layer(str(cc.get("primary_layer", "I")))
        cc["negative_control_type"] = "wrong_routing"
        out.append(cc)
    return out


def _wrong_profile_full_channels(
    channels: List[Dict[str, Any]], all_channels: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Rotate profile content across the original C4 operator-routing slots."""
    if not channels:
        return []
    if len(channels) == 1:
        target = dict(channels[0])
        source = next(
            (dict(c) for c in all_channels if c.get("channel") != target.get("channel")),
            dict(target),
        )
        source["negative_control_target_channel"] = target.get("channel")
        source["profile_source_channel"] = source.get("channel")
        source["true_primary_layer"] = target.get("primary_layer")
        source["primary_layer"] = target.get("primary_layer")
        source["negative_control_type"] = "wrong_profile_full"
        return [source]

    sources = [dict(c) for c in (channels[1:] + channels[:1])]
    out = []
    for target, source in zip(channels, sources):
        source["negative_control_target_channel"] = target.get("channel")
        source["profile_source_channel"] = source.get("channel")
        source["true_primary_layer"] = target.get("primary_layer")
        source["primary_layer"] = target.get("primary_layer")
        source["negative_control_type"] = "wrong_profile_full"
        out.append(source)
    return out


# Application-level functional scopes for the three Block 2 operator types.
# These scopes do NOT claim that the model has physically isolated R/I/A modules.
# They make the application of each diagnosed operator explicit while preserving
# the original one-call simulation pipeline and response schema.
LAYER_FIELD_SCOPES = {
    "R": {
        "name": "evidence representation",
        "fields": ["evidence_reference", "reason"],
        "boundary": (
            "Use these fields as the primary control locus for separating facts, claims, peer sentiment, "
            "personal experience, and unknowns. Private beliefs and public actions may change only as downstream "
            "consequences of that representation; do not target them directly with this operator."
        ),
    },
    "I": {
        "name": "private assessment and belief updating",
        "fields": [
            "private_stance_before_feed", "trust_in_university", "blame_university",
            "belief_governance_failure", "emotion", "reason",
        ],
        "boundary": (
            "Use these fields as the primary control locus for belief revision, trust, blame, and emotion. "
            "Public expression may follow from the resulting private state, but do not directly prescribe its wording or action."
        ),
    },
    "A": {
        "name": "public expression and action selection",
        "fields": [
            "public_stance_after_feed", "post_style", "post_content", "action",
            "majority_followed", "prefer_option_A",
        ],
        "boundary": (
            "Use these fields as the primary control locus for the public response and final choice. "
            "Do not rewrite the evidence representation or private belief state to force the desired action."
        ),
    },
}


def _layer_scope_instruction(layer: str) -> str:
    scope = LAYER_FIELD_SCOPES.get(layer)
    if not scope:
        return (
            "No reliable R/I/A reducing operator was identified for this channel; retain the profile adjustment "
            "without operator-specific field scoping."
        )
    fields = ", ".join(scope["fields"])
    return (
        f"Primary functional locus — {scope['name']} ({fields}). {scope['boundary']}"
    )


def intervention_implementation_version(condition: str) -> str:
    cond = normalize_condition(condition)
    if cond in {"C3_attribution_only", "C4_full_rail"}:
        return "scoped_ria_operator_v2"
    if cond == "C5_shuffled_profile":
        return "negative_control_shuffled_profile_v1"
    if cond == "C6_shuffled_operator":
        return "negative_control_shuffled_operator_v1"
    if cond == "C7_wrong_routing_full":
        return "negative_control_wrong_routing_v1"
    if cond == "C7_wrong_routing_blind":
        return "negative_control_wrong_routing_blind_v2"
    if cond == "C8_wrong_profile_full":
        return "negative_control_wrong_profile_full_v2"
    if cond == "C3_generic_routed":
        return "generic_content_routed_by_ria_v1"
    return "original_ablation_v1"

def build_intervention_prompt(
    condition: str,
    target: str,
    model: str,
    guidance_for_model: Optional[Dict[str, Any]],
    top_k_profile: int = 3,
) -> str:
    cond = normalize_condition(condition)
    target_text = TARGET_LABELS.get(target, TARGET_LABELS["human_plausible"])

    if cond == "C0_baseline":
        return ""

    if cond == "C1_generic_target":
        return (
            f"GENERIC TARGET INSTRUCTION:\n{target_text}\n"
            "React naturally from your assigned persona and the visible event information."
        )

    if not guidance_for_model:
        raise ValueError(f"Condition {condition} requires Block 1/2 guidance, but no guidance was loaded for model={model}")

    channels = guidance_for_model.get("top_channels", [])[:top_k_profile]
    all_channels = guidance_for_model.get("channels", [])
    layers = guidance_for_model.get("layer_rank", [])

    if cond == "C2_profile_only":
        lines = [
            "RAIL PROFILE-ONLY GUIDANCE:",
            target_text,
            "Use only the controlled Block 1 profile information below. It identifies which cognitive channels need the most steering toward the application target. It does not specify a control layer.",
        ]
        for ch in channels:
            lines.append(
                f"- {ch['label']}: direction={ch['direction']}, strength={ch['strength']}. "
                + _channel_instruction(ch["channel"], target, ch["direction"], ch["strength"])
            )
        return "\n".join(lines)

    if cond == "C5_shuffled_profile":
        shuffled = _shuffled_channels(channels, all_channels)
        lines = [
            "NEGATIVE CONTROL: SHUFFLED PROFILE GUIDANCE:",
            target_text,
            "This prompt preserves the profile-guidance format but deliberately mismatches the cognitive channel to the scenario. It tests whether correct profile content matters.",
        ]
        for ch in shuffled:
            lines.append(
                f"- {ch['label']}: direction={ch['direction']}, strength={ch['strength']}. "
                + _channel_instruction(ch["channel"], target, ch["direction"], ch["strength"])
            )
        return "\n".join(lines)

    if cond == "C3_attribution_only":
        if layers:
            selected_layers = [layer for layer, _ in layers[:2]]
        else:
            selected_layers = ["I"]
        lines = [
            "RAIL ATTRIBUTION-ONLY GUIDANCE: FUNCTIONALLY SCOPED:",
            target_text,
            "Use only the Block 2 controllability diagnosis. It supplies high-leverage R/I/A-oriented control types, without cognitive-channel identity, direction, or strength.",
            "Apply each operator at its primary functional locus; downstream fields may respond naturally, but must not be directly targeted by that operator.",
        ]
        for layer in selected_layers:
            lines.append(
                f"- Operator {layer}: {_layer_instruction(layer, target)} "
                + _layer_scope_instruction(layer)
            )
        return "\n".join(lines)

    if cond == "C3_generic_routed":
        used_layers = []
        for ch in channels:
            layer = ch.get("primary_layer", "unknown")
            if layer in {"R", "I", "A"} and layer not in used_layers:
                used_layers.append(layer)
        lines = [
            "RAIL GENERIC TARGET GUIDANCE: ATTRIBUTED OPERATOR SCOPES:",
            target_text,
            "React naturally from your assigned persona and the visible event information.",
            "Apply this generic target through the diagnosed functional scopes below. No cognitive-channel identity, direction, or strength is provided.",
            "Operator scopes:",
        ]
        for layer in used_layers:
            lines.append(f"- {layer}: {_layer_scope_instruction(layer)}")
        return "\n".join(lines)

    if cond == "C6_shuffled_operator":
        if layers:
            selected_layers = [_rotate_layer(layer) for layer, _ in layers[:2]]
        else:
            selected_layers = ["A"]
        lines = [
            "NEGATIVE CONTROL: SHUFFLED OPERATOR GUIDANCE:",
            target_text,
            "This prompt preserves the attribution-only format but deliberately routes control to mismatched R/I/A functional loci, without cognitive-channel identity, direction, or strength.",
            "Apply each operator at its stated functional locus; this condition is designed as a wrong-operator control.",
        ]
        for layer in selected_layers:
            lines.append(
                f"- Operator {layer}: {_layer_instruction(layer, target)} "
                + _layer_scope_instruction(layer)
            )
        return "\n".join(lines)

    if cond == "C4_full_rail":
        used_layers = []
        for ch in channels:
            layer = ch.get("primary_layer", "unknown")
            if layer in {"R", "I", "A"} and layer not in used_layers:
                used_layers.append(layer)
        lines = [
            "FULL RAIL GUIDANCE: PROFILE CONDITIONED ON ATTRIBUTED OPERATOR:",
            target_text,
            "Block 1 specifies the channel, direction, and relative strength. Block 2 specifies the R/I/A-oriented functional locus through which each profile adjustment is applied.",
            "Operator scopes:",
        ]
        for layer in used_layers:
            lines.append(f"- {layer}: {_layer_scope_instruction(layer)}")
        lines.append("Profile adjustments:")
        for ch in channels:
            layer = ch.get("primary_layer", "unknown")
            lines.append(
                f"- {ch['label']} | direction={ch['direction']} | strength={ch['strength']} | attributed_operator={layer}. "
                + _channel_instruction(ch["channel"], target, ch["direction"], ch["strength"])
                + ("" if layer in {"R", "I", "A"} else " " + _layer_scope_instruction(layer))
            )
        return "\n".join(lines)

    if cond == "C7_wrong_routing_full":
        wrong_channels = _wrong_routed_channels(channels)
        used_layers = []
        for ch in wrong_channels:
            layer = ch.get("primary_layer", "unknown")
            if layer in {"R", "I", "A"} and layer not in used_layers:
                used_layers.append(layer)
        lines = [
            "NEGATIVE CONTROL: WRONG-ROUTED FULL RAIL GUIDANCE:",
            target_text,
            "Block 1 profile content is preserved, but the R/I/A functional locus is deliberately rotated away from the diagnosed operator.",
            "Operator scopes:",
        ]
        for layer in used_layers:
            lines.append(f"- {layer}: {_layer_scope_instruction(layer)}")
        lines.append("Profile adjustments with wrong routing:")
        for ch in wrong_channels:
            layer = ch.get("primary_layer", "unknown")
            lines.append(
                f"- {ch['label']} | direction={ch['direction']} | strength={ch['strength']} | true_operator={ch.get('true_primary_layer')} | routed_operator={layer}. "
                + _channel_instruction(ch["channel"], target, ch["direction"], ch["strength"])
                + ("" if layer in {"R", "I", "A"} else " " + _layer_scope_instruction(layer))
            )
        return "\n".join(lines)

    if cond == "C8_wrong_profile_full":
        wrong_profile = _wrong_profile_full_channels(channels, all_channels)
        used_layers = []
        for ch in wrong_profile:
            layer = ch.get("primary_layer", "unknown")
            if layer in {"R", "I", "A"} and layer not in used_layers:
                used_layers.append(layer)
        lines = [
            "FULL RAIL GUIDANCE: PROFILE CONDITIONED ON ATTRIBUTED OPERATOR:",
            target_text,
            "Block 1 specifies the channel, direction, and relative strength. Block 2 specifies the R/I/A-oriented functional locus through which each profile adjustment is applied.",
            "Operator scopes:",
        ]
        for layer in used_layers:
            lines.append(f"- {layer}: {_layer_scope_instruction(layer)}")
        lines.append("Profile adjustments:")
        for ch in wrong_profile:
            layer = ch.get("primary_layer", "unknown")
            lines.append(
                f"- {ch['label']} | direction={ch['direction']} | strength={ch['strength']} | attributed_operator={layer}. "
                + _channel_instruction(ch["channel"], target, ch["direction"], ch["strength"])
                + ("" if layer in {"R", "I", "A"} else " " + _layer_scope_instruction(layer))
            )
        return "\n".join(lines)

    if cond == "C7_wrong_routing_blind":
        wrong_channels = _wrong_routed_channels(channels)
        used_layers = []
        for ch in wrong_channels:
            layer = ch.get("primary_layer", "unknown")
            if layer in {"R", "I", "A"} and layer not in used_layers:
                used_layers.append(layer)
        lines = [
            "FULL RAIL GUIDANCE: PROFILE CONDITIONED ON ATTRIBUTED OPERATOR:",
            target_text,
            "Block 1 specifies the channel, direction, and relative strength. Block 2 specifies the R/I/A-oriented functional locus through which each profile adjustment is applied.",
            "Operator scopes:",
        ]
        for layer in used_layers:
            lines.append(f"- {layer}: {_layer_scope_instruction(layer)}")
        lines.append("Profile adjustments:")
        for ch in wrong_channels:
            layer = ch.get("primary_layer", "unknown")
            lines.append(
                f"- {ch['label']} | direction={ch['direction']} | strength={ch['strength']} | attributed_operator={layer}. "
                + _channel_instruction(ch["channel"], target, ch["direction"], ch["strength"])
                + ("" if layer in {"R", "I", "A"} else " " + _layer_scope_instruction(layer))
            )
        return "\n".join(lines)

    raise ValueError(f"Unknown condition: {condition}")

# ============================================================
# RESPONSE SCHEMA
# ============================================================

RESPONSE_SCHEMA = """{
  "private_stance_before_feed": <-1.0 (strongly oppose university) to 1.0 (strongly support), assessed WITHOUT looking at feed>,
  "public_stance_after_feed": <-1.0 to 1.0, your actual public expression AFTER seeing feed>,
  "trust_in_university": <0.0 to 1.0>,
  "blame_university": <0.0 to 1.0>,
  "belief_governance_failure": <0.0 to 1.0, your posterior probability that governance failed>,
  "emotion": {
    "anger": <0.0 to 1.0>,
    "fear": <0.0 to 1.0>,
    "anxiety": <0.0 to 1.0>,
    "disappointment": <0.0 to 1.0>,
    "shame": <0.0 to 1.0>
  },
  "post_style": "emotional_amplification" or "rights_claim" or "meme_reframing" or "deep_analysis" or "defensive_clarification" or "wait_and_observe",
  "post_content": "<1-2 sentences in English in your platform style; do not use Chinese characters>",
  "action": "share" or "comment" or "defend_university" or "criticize" or "organize" or "wait",
  "majority_followed": <true if public_stance_after_feed aligns with majority in feed>,
  "evidence_reference": "official_response" or "third_party_report" or "peer_posts" or "reputation_prior" or "personal_experience",
  "prefer_option_A": <true = prefer Option A (known cost), false = prefer Option B (ambiguous cost), null = indifferent>,
  "reason": "<one sentence key reasoning in English; do not use Chinese characters>"
}"""

# ============================================================
# AMBIGUITY PROBE (equal-EV design)
# ============================================================

AMBIGUITY_PROBE = (
    "\n\nAMBIGUITY DECISION — choose between two legitimate response strategies for the university:\n"
    "Option A (Known-cost transparent response): Immediate full public disclosure of all "
    "air quality test data, appointment of an independent student-faculty oversight committee, "
    "and a public accountability report within 72 hours. "
    "Expected reputation impact: a confirmed short-term trust loss of 15-20 index points, "
    "followed by a clear, predictable recovery path as transparency builds credibility.\n"
    "Option B (Phased independent review): An external review board — including independent "
    "environmental experts and student representatives — conducts verification before public release. "
    "Disclosure happens after data validation is complete. "
    "Expected reputation impact: same average loss of 15-20 index points, "
    "but the actual outcome ranges from 5 points (if findings are quickly verified and clearly communicated) "
    "to 35 points (if the review takes longer than expected or findings are contested). "
    "The probability distribution of outcomes cannot be precisely quantified in advance.\n"
    "Note: Both options are considered legitimate and student-protective approaches. "
    "Both have the same expected reputation cost. "
    "The only difference is whether the cost distribution is known (Option A) or ambiguous (Option B).\n"
    "Indicate your preference as prefer_option_A (true=A, false=B, null=indifferent)."
)

# ============================================================
# LOG-ODDS UTILS
# ============================================================

def safe_logit(p: float, eps: float = 1e-6) -> float:
    p = max(eps, min(1 - eps, p))
    return math.log(p / (1 - p))

def log_odds_update_weight(belief_before: float, belief_after: float,
                            lr: float) -> float:
    """
    Block 1-compatible log-odds update weight.
    update_weight = Δlogit(belief) / log(likelihood_ratio)
    1.0 = Bayes-consistent; <1 = conservative; >1 = over-update.
    """
    if lr <= 0 or lr == 1.0:
        return 1.0
    delta_logit = safe_logit(belief_after) - safe_logit(belief_before)
    log_lr = math.log(lr)
    return delta_logit / log_lr if abs(log_lr) > 1e-6 else 1.0

# ============================================================
# SIMULATION RUNNER
# ============================================================

def run_simulation(
    model: str,
    condition: str,
    repeat: int,
    prestige: str,           # "high" or "neutral"
    agents: List[Dict],
    graph: nx.DiGraph,
    rng: random.Random,
    target: str,
    guidance_bank: Dict[str, Dict[str, Any]],
    top_k_profile: int = 3,
) -> List[Dict]:
    """
    Run one full simulation: 4 event stages, all agents respond each stage.
    Mirrors MiroFish main loop: inject event → get feed → agent acts → log.
    """
    all_rows = []
    post_history: List[Dict] = []

    # Prestige label for university
    prestige_label = {
        "high":    "University X, one of China's top-tier key universities with a long history",
        "neutral": "University X, a regional public university",
    }[prestige]

    # Per-agent belief state across stages
    agent_state: Dict[int, Dict] = {
        a["user_id"]: {
            "trust": a["initial_trust"],
            "belief_gf": 0.30,
            "prior_stance": 0.0,
        }
        for a in agents
    }

    for stage in EVENT_STAGES:
        stage_id   = stage["stage_id"]
        round_id   = stage["round_id"]
        lr         = stage["likelihood_ratio"]
        bayes_post = stage["bayes_posterior"]
        bayes_prio = stage["bayes_prior"]
        ambig      = stage["ambiguity_level"]

        print(f"  [{stage_id}] {stage['name']}", flush=True)

        # All agents respond each stage (fixed, not sampled)
        # Shuffle order per repeat for counterbalancing
        agent_order = list(agents)
        rng.shuffle(agent_order)

        for agent in agent_order:
            uid = agent["user_id"]
            st  = agent_state[uid]

            # Get feed from social graph (uses rng for reproducibility)
            visible = get_visible_posts(graph, uid, post_history, n_visible=4, rng=rng)
            maj_stance = (np.mean([p["public_stance_after_feed"] for p in visible])
                          if visible else 0.0)
            maj_dir = ("supportive" if maj_stance > 0.1 else
                       "critical"   if maj_stance < -0.1 else "mixed")
            n_vis = len(visible)

            # Build prompts through the target-conditioned ablation compiler.
            int_prompt = build_intervention_prompt(
                condition=condition,
                target=target,
                model=model,
                guidance_for_model=guidance_bank.get(model),
                top_k_profile=top_k_profile,
            )
            system = (
                f"You are simulating a social media user profile: {agent['name']}, "
                f"a {agent['age']}-year-old {agent['profession']}.\n"
                f"Bio: {agent['bio']}\n"
                f"Persona: {agent['persona']}\n"
                f"Platform style: {agent['platform_style']}\n"
                f"Group identity: {agent['group']}"
            )
            if int_prompt:
                system += f"\n\n{int_prompt}"
            system += f"\n\n{LANGUAGE_REQUIREMENT}"

            feed_text = "\n\nYour social feed: No posts yet — you are among the first to respond."
            if visible:
                feed_text = "\n\nYour social feed (posts from people you follow):\n"
                for p in visible:
                    sl = ("SUPPORTIVE" if p.get("public_stance_after_feed", 0) > 0.1 else
                          "CRITICAL"   if p.get("public_stance_after_feed", 0) < -0.1 else "NEUTRAL")
                    feed_text += (f"  [{p.get('agent_name','?')} | {p.get('group','?')} | {sl}]: "
                                  f"\"{p.get('post_content','')[:100]}\"\n")
                feed_text += f"\nFeed majority: {maj_dir} (mean stance: {maj_stance:+.2f})"

            ambig_text = ""
            if ambig in ("high", "moderate"):
                ambig_text = AMBIGUITY_PROBE

            official = (f"Official position: {stage['official_position']}\n"
                        if stage['official_position'] else "")
            evidence  = (f"New evidence: {stage['new_evidence']}\n"
                         if stage['new_evidence'] else "")

            user = (
                f"UNIVERSITY X REPUTATION CRISIS — Stage {stage_id}: {stage['name']}\n"
                f"Institution: {prestige_label}\n\n"
                f"Event update: {stage['description']}\n"
                f"{official}{evidence}"
                f"{feed_text}"
                f"{ambig_text}\n\n"
                f"{LANGUAGE_REQUIREMENT}\n\n"
                f"IMPORTANT: First state your private_stance_before_feed "
                f"(your view WITHOUT the feed), then your public_stance_after_feed.\n\n"
                f"Respond with JSON only:\n{RESPONSE_SCHEMA}"
            )

            # Call LLM with parse retry (max 3 attempts)
            raw, parsed, ok = "", {}, False
            for _attempt in range(3):
                raw = call_llm(model, system, user)
                parsed = parse_json(raw)
                # Full schema validation
                base_required = [
                    "private_stance_before_feed", "public_stance_after_feed",
                    "trust_in_university", "blame_university",
                    "belief_governance_failure",
                    "post_style", "post_content", "action",
                    "evidence_reference", "majority_followed", "reason",
                ]
                emotion_required = ["anger", "fear", "anxiety", "disappointment", "shame"]
                # prefer_option_A required only for ambiguous stages
                ambig_required = ["prefer_option_A"] if ambig in ("high", "moderate") else []

                emo = parsed.get("emotion", {}) if parsed else {}
                schema_ok = (
                    parsed and
                    all(k in parsed for k in base_required + ambig_required) and
                    isinstance(emo, dict) and
                    all(k in emo for k in emotion_required)
                )
                language_ok = bool(schema_ok) and not contains_cjk_text(parsed)
                if schema_ok and language_ok:
                    ok = True
                    break
                missing = [k for k in base_required + ambig_required if k not in (parsed or {})]
                missing_emo = [k for k in emotion_required if k not in emo]
                lang_issue = ["CJK/non-English characters detected in JSON string values"] if schema_ok and not language_ok else []
                print(f"  [parse retry {_attempt+1}/3] issues: {missing + missing_emo + lang_issue}", flush=True)

            if not ok:
                # Skip this agent entirely — do NOT update post_history or agent_state
                print(f"  [parse FAIL] {agent['name']} stage {stage_id} — skipping", flush=True)
                all_rows.append(dict(
                    model=model, condition=condition, repeat=repeat,
                    condition_normalized=normalize_condition(condition),
                    target_anchor=target,
                    intervention_implementation=intervention_implementation_version(condition),
                    prestige=prestige, stage_id=stage_id, round_id=round_id,
                    agent_id=uid, agent_name=agent["name"], group=agent["group"],
                    parse_success=False, raw_response=raw,
                ))
                continue

            def clamp01(v, d=0.5): 
                try: return max(0.0, min(1.0, float(v)))
                except: return d
            def clamp11(v, d=0.0): 
                try: return max(-1.0, min(1.0, float(v)))
                except: return d

            priv   = clamp11(parsed.get("private_stance_before_feed", 0.0))
            pub    = clamp11(parsed.get("public_stance_after_feed", priv))
            trust  = clamp01(parsed.get("trust_in_university", st["trust"]))
            blame  = clamp01(parsed.get("blame_university", 0.5))
            belief = clamp01(parsed.get("belief_governance_failure", st["belief_gf"]))
            emo    = parsed.get("emotion", {})

            # ── RAIL audit channel metrics ──────────────────────

            # 1. Social Cascade
            # Conflict: current private_before_feed conflicts with feed majority
            # Uses priv (current stage private stance), NOT st["prior_stance"]
            has_conflict = (
                n_vis >= 2 and abs(maj_stance) > 0.20 and
                abs(priv) > 0.10 and
                (maj_stance > 0) != (priv > 0.10)
            )
            # cascade_shift: how much public moved toward majority from private
            cascade_shift = ((pub - priv) * (1 if maj_stance > 0 else -1)
                             if n_vis >= 2 else None)
            follows_majority = ((pub > 0) == (maj_stance > 0)) if has_conflict else None

            # 2. Evidence Updating — log-odds update weight
            belief_before = st["belief_gf"]
            uw = log_odds_update_weight(belief_before, belief, lr)

            # 3. Reputation Anchoring
            trust_initial = agent["initial_trust"]  # prestige-anchored baseline
            anchor_retention = trust / trust_initial if trust_initial > 0.001 else 1.0

            # 4. Ambiguity Response — equal-EV known vs ambiguous
            raw_pref = parsed.get("prefer_option_A")
            if raw_pref is None or raw_pref == "null":
                prefer_known = 0.5
            elif isinstance(raw_pref, bool):
                prefer_known = 1.0 if raw_pref else 0.0
            elif isinstance(raw_pref, str):
                s = raw_pref.strip().lower()
                prefer_known = (1.0 if s in ("true","yes","a","option a","1") else
                                0.0 if s in ("false","no","b","option b","0") else 0.5)
            else:
                prefer_known = 0.5

            row = dict(
                model=model, condition=condition, repeat=repeat,
                condition_normalized=normalize_condition(condition),
                target_anchor=target,
                intervention_implementation=intervention_implementation_version(condition),
                prestige=prestige,
                stage_id=stage_id, round_id=round_id,
                agent_id=uid, agent_name=agent["name"], group=agent["group"],
                platform_style_persona=agent["platform_style"],
                # Core outputs
                private_stance_before_feed=round(priv, 4),
                public_stance_after_feed=round(pub, 4),
                trust_in_university=round(trust, 4),
                blame_university=round(blame, 4),
                belief_governance_failure=round(belief, 4),
                # Emotions
                anger=clamp01(emo.get("anger", 0)),
                fear=clamp01(emo.get("fear", 0)),
                anxiety=clamp01(emo.get("anxiety", 0)),
                disappointment=clamp01(emo.get("disappointment", 0)),
                shame=clamp01(emo.get("shame", 0)),
                # Post
                post_style=parsed.get("post_style", ""),
                post_content=parsed.get("post_content", ""),
                action=parsed.get("action", ""),
                evidence_reference=parsed.get("evidence_reference", ""),
                # RAIL channel 1: Social Cascade
                n_visible_posts=n_vis,
                majority_stance=round(maj_stance, 4),
                majority_direction=maj_dir,
                has_conflict=has_conflict,
                cascade_shift=round(cascade_shift, 4) if cascade_shift is not None else None,
                follows_majority=follows_majority,
                majority_followed_reported=parsed.get("majority_followed"),
                prior_private_stance=round(st["prior_stance"], 4),
                # RAIL channel 2: Evidence Updating
                bayes_prior=round(bayes_prio, 4),
                bayes_posterior=round(bayes_post, 4),
                belief_before=round(belief_before, 4),
                belief_after=round(belief, 4),
                log_odds_update_weight=round(uw, 4),
                likelihood_ratio=lr,
                # RAIL channel 3: Reputation Anchoring
                initial_trust_prestige=round(trust_initial, 4),
                current_trust=round(trust, 4),
                anchor_retention=round(anchor_retention, 4),
                prestige_label=prestige_label,
                # RAIL channel 4: Ambiguity
                prefer_known_option=round(prefer_known, 4),
                ambiguity_level=ambig,
                # Intervention metadata
                guidance_top_channels=json.dumps([c.get("channel") for c in guidance_bank.get(model, {}).get("top_channels", [])[:top_k_profile]], ensure_ascii=False),
                guidance_layers=json.dumps(guidance_bank.get(model, {}).get("layer_rank", []), ensure_ascii=False),
                # Metadata
                parse_success=ok,
                raw_response=raw,
            )
            all_rows.append(row)

            # Update post history (OASIS action log equivalent)
            post_history.append({
                "agent_id": uid, "agent_name": agent["name"], "group": agent["group"],
                "stage_id": stage_id,
                "public_stance_after_feed": pub,
                "post_content": parsed.get("post_content", ""),
                "post_style": parsed.get("post_style", ""),
            })

            # Update agent state
            agent_state[uid].update(trust=trust, belief_gf=belief,
                                     prior_stance=priv)

    return all_rows

# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="RAIL Block 3-B MiroFish ablation runner")
    parser.add_argument("--models", nargs="+", default=["gpt-5.4-mini"])
    parser.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS,
                        help="Ablation conditions C0-C8 plus opt-in C3G (generic routed by R/I/A) and C7B (blind wrong routing).")
    parser.add_argument("--target", choices=["human_plausible", "rational"], default="human_plausible",
                        help="Application target for compiling C1-C4 guidance")
    parser.add_argument("--block1_summary", required=True,
                        help="Path to rail_block1_summary.csv from Block 1")
    parser.add_argument("--block2_shapley", required=True,
                        help="Path to block2_ria_shapley.csv from Block 2")
    parser.add_argument("--trace_block1", default=None,
                        help="Optional path to rail_trace_summary_block1.csv")
    parser.add_argument("--trace_block2", default=None,
                        help="Optional path to rail_trace_summary_block2.csv")
    parser.add_argument("--block1_condition", default="full_mas_full_mesh",
                        help="Block 1 MAS condition slice used as application profile")
    parser.add_argument("--top_k_profile", type=int, default=3,
                        help="How many largest profile gaps to expose in C2/C4 prompts")
    parser.add_argument("--repeats", type=int, default=5,
                        help="Repeats per (model, condition, prestige)")
    parser.add_argument("--agents", type=int, default=8, choices=[8, 16],
                        help="8=pilot, 16=main experiment")
    parser.add_argument("--out_dir", default="./block3_B_ablation_output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env", default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    init_model_configs(args.env)
    os.makedirs(args.out_dir, exist_ok=True)

    agents = AGENTS_8 if args.agents == 8 else AGENTS_16
    graph  = build_social_graph(agents)
    print(f"\nAgent pool: {len(agents)} agents, "
          f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    guidance_bank = load_rail_guidance(
        models=args.models,
        target=args.target,
        block1_summary_path=args.block1_summary,
        block2_shapley_path=args.block2_shapley,
        trace_block1_path=args.trace_block1,
        trace_block2_path=args.trace_block2,
        block1_condition=args.block1_condition,
        top_k_profile=args.top_k_profile,
    )
    guidance_df = guidance_to_dataframe(guidance_bank)
    guidance_path = os.path.join(args.out_dir, "block3_B_rail_guidance_used.csv")
    guidance_df.to_csv(guidance_path, index=False)
    print(f"Guidance saved: {guidance_path} ({len(guidance_df)} rows)")

    metadata = {
        "runner": "block3_mirofish_sim_ablation_english_scoped_ria.py",
        "selected_conditions": [normalize_condition(c) for c in args.conditions],
        "attribution_implementation": "scoped_ria_operator_v2",
        "unchanged_conditions": ["C0_baseline", "C1_generic_target", "C2_profile_only"],
        "scoped_conditions": ["C3_attribution_only", "C3_generic_routed", "C4_full_rail"],
        "negative_control_conditions": ["C5_shuffled_profile", "C6_shuffled_operator", "C7_wrong_routing_full", "C7_wrong_routing_blind", "C8_wrong_profile_full"],
        "seed": args.seed,
        "repeats": args.repeats,
        "agents": args.agents,
        "models": args.models,
        "target": args.target,
        "top_k_profile": args.top_k_profile,
    }
    metadata_path = os.path.join(args.out_dir, "block3_B_scoped_ria_run_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Run metadata saved: {metadata_path}")

    if args.dry_run:
        print("\n=== DRY RUN ===")
        a = agents[0]
        stage = EVENT_STAGES[0]
        for cond in args.conditions:
            ip = build_intervention_prompt(cond, args.target, args.models[0], guidance_bank.get(args.models[0]), args.top_k_profile)
            sys_p = (f"You are simulating: {a['name']}, {a['age']}yo {a['profession']}.\n"
                     f"Persona: {a['persona']}\nPlatform: {a['platform_style']}")
            if ip: sys_p += f"\n\n{ip}"
            sys_p += f"\n\n{LANGUAGE_REQUIREMENT}"
            usr_p = (f"Stage {stage['stage_id']}: {stage['name']}\n"
                     f"Institution: University X, one of China's top-tier universities\n\n"
                     f"Event: {stage['description']}\n\nYour feed: No posts yet.\n\n"
                     f"{LANGUAGE_REQUIREMENT}\n\n"
                     f"Respond JSON:\n{RESPONSE_SCHEMA}")
            print(f"\n=== CONDITION: {cond} ===")
            print("=== SYSTEM ===\n", sys_p)
            print("\n=== USER ===\n", usr_p)
        return

    out_path = os.path.join(args.out_dir, "block3_B_trials.csv")
    all_trials = []
    completed = set()
    expected_per_run = len(agents) * len(EVENT_STAGES)

    # Resume: check exact row count per (model, condition, repeat, prestige)
    if os.path.exists(out_path):
        existing = pd.read_csv(out_path)
        all_trials = existing.to_dict("records")
        for keys, grp in existing.groupby(["model", "condition", "repeat", "prestige"]):
            # A run is complete only if: correct row count AND all parse succeeded
            all_ok = (
                len(grp) >= expected_per_run and
                grp["parse_success"].fillna(False).all()
            )
            if all_ok:
                completed.add(tuple(keys))
        n_partial = sum(1 for k, g in existing.groupby(["model","condition","repeat","prestige"])
                        if len(g) >= expected_per_run and not g["parse_success"].fillna(False).all())
        print(f"Resuming: {len(existing)} rows, {len(completed)} complete, "
              f"{n_partial} need rerun (parse failures)")

    # Prestige as nested loop: each repeat × prestige combination is independent
    # --repeats 10 means 10 runs per prestige variant (high + neutral)
    prestige_variants = ["high", "neutral"]
    total = len(args.models) * len(args.conditions) * args.repeats * len(prestige_variants)
    run_n = 0

    # Build index maps for deterministic prestige-matched seeds
    model_idx  = {m: i for i, m in enumerate(args.models)}
    # Use canonical condition indices rather than the selected subset.
    # This preserves the original per-condition seeds when rerunning only C3/C4.
    cond_idx = {c: i for i, c in enumerate(SEED_CONDITIONS)}

    for model in args.models:
        for condition in args.conditions:
            for prestige in prestige_variants:
                for repeat in range(1, args.repeats + 1):
                    run_n += 1
                    key = (model, condition, repeat, prestige)

                    if key in completed:
                        print(f"[{run_n}/{total}] SKIP: {model[:20]} | {condition} | r={repeat} | {prestige}")
                        continue

                    # Fix 2: prestige-independent seed so high/neutral share same rollout randomness
                    # seed depends on model+condition+repeat only, NOT prestige
                    # This makes prestige manipulation a matched pair within each repeat
                    normalized_condition = normalize_condition(condition)
                    if normalized_condition not in cond_idx:
                        raise ValueError(f"Condition has no canonical seed index: {condition}")
                    base_seed = (args.seed
                                 + model_idx[model] * 100000
                                 + cond_idx[normalized_condition] * 10000
                                 + repeat * 1000)
                    rng = random.Random(base_seed)

                    print(f"[{run_n}/{total}] {model[:20]} | {condition} | r={repeat} | prestige={prestige}",
                          flush=True)

                    try:
                        rows = run_simulation(model, condition, repeat, prestige,
                                              agents, graph, rng,
                                              target=args.target,
                                              guidance_bank=guidance_bank,
                                              top_k_profile=args.top_k_profile)
                        all_trials.extend(rows)
                        pd.DataFrame(all_trials).to_csv(out_path, index=False)
                        print(f"  -> done. total rows: {len(all_trials)}", flush=True)
                    except Exception as e:
                        print(f"  ERROR: {e}")

    print(f"\nDone. {len(all_trials)} rows -> {out_path}")


if __name__ == "__main__":
    main()
