"""Decides how each question is retrieved.

Three modes:

- ``adaptive`` (default): reads the question and the user's profile and picks the
  pipeline the thesis found best for that kind of question. Deterministic and explained
  in the RAG trace; no extra model call.
- ``manual``: the sidebar settings exactly as the user set them, plus the financial
  retrieval improvements the user left on.
- ``thesis``: one of the thesis configurations (CFG-1 … CFG-4-LITE) as it was evaluated,
  with none of the later improvements, so answers can be compared with the thesis.

What the adaptive rules are based on (thesis, ch. 6 and 8):
- CFG-3 (dense + BM25 → 15 candidates → cross-encoder → K=3) had the highest Overall
  score in every controlled comparison, so it is the base for every question type.
- K=1 → K=3 gave +0.097 Overall (Holm p=0.006); K=5 added nothing significant on
  average, so K stays at 3 unless the question needs more distinct evidence.
- Context Recall fell 41% from single-hop (0.647) to multi-hop abstract (0.381)
  questions, the weakest area: those get a wider candidate pool and K=5.
- HyDE raised precision but cost latency; CFG-4-LITE kept 99.7% of CFG-4's quality at
  59.9 s instead of 102.4 s. It is used only for analytical questions, and only when the
  user allows HyDE.
- Chunk size made no significant difference (Friedman p=0.82), so it is not tuned here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

MODE_ADAPTIVE = "adaptive"
MODE_MANUAL = "manual"
MODE_THESIS = "thesis"
MODES = (MODE_ADAPTIVE, MODE_MANUAL, MODE_THESIS)

HYDE_OFF, HYDE_MONOLITHIC, HYDE_DECOUPLED = "off", "monolithic", "decoupled"

# The configurations evaluated in the thesis (evaluation_engine.CONFIG_PRESETS).
THESIS_PRESETS: Dict[str, Dict[str, object]] = {
    "CFG-1": {"label": "CFG-1 · Dense", "top_k": 3, "candidate_k": 3, "use_bm25": False, "use_reranker": False, "hyde": HYDE_OFF},
    "CFG-2": {"label": "CFG-2 · Hybrid", "top_k": 5, "candidate_k": 5, "use_bm25": True, "use_reranker": False, "hyde": HYDE_OFF},
    "CFG-3": {"label": "CFG-3 · Hybrid + rerank", "top_k": 3, "candidate_k": 15, "use_bm25": True, "use_reranker": True, "hyde": HYDE_OFF},
    "CFG-4": {"label": "CFG-4 · + HyDE", "top_k": 3, "candidate_k": 15, "use_bm25": True, "use_reranker": True, "hyde": HYDE_MONOLITHIC},
    "CFG-4-LITE": {"label": "CFG-4-LITE · + HyDE (small model)", "top_k": 3, "candidate_k": 15, "use_bm25": True, "use_reranker": True, "hyde": HYDE_DECOUPLED},
}
DEFAULT_THESIS_PRESET = "CFG-3"


@dataclass(frozen=True)
class Profile:
    id: str
    label: str
    role: str
    focus: str
    # Extra weight for chunks from these 10-K sections (by Item number).
    section_weights: Dict[str, float] = field(default_factory=dict)
    # Added to the system prompt: how this reader wants answers written.
    answer_style: str = ""
    k_bonus: int = 0


PROFILES: Dict[str, Profile] = {p.id: p for p in (
    Profile(
        id="analyst", label="Analyst", role="Financial analyst",
        focus="Balanced: figures, drivers and context",
        answer_style="Lead with the direct answer. Support each figure with its fiscal year and source.",
    ),
    Profile(
        id="accountant", label="Accountant", role="Accountant · controller",
        focus="Exact figures from the financial statements and notes",
        section_weights={"8": 0.6, "7": 0.5},
        answer_style=(
            "Report figures exactly as stated in the filing, with units (e.g. $ millions), the fiscal "
            "year and the statement or note they come from. Do not round unless asked. Show any "
            "calculation step by step."
        ),
    ),
    Profile(
        id="executive", label="Executive", role="CEO · CFO · board",
        focus="What changed, why, and what it means",
        section_weights={"7": 0.8, "1": 0.4, "1A": 0.4},
        answer_style=(
            "Start with a two-sentence summary of what matters. Then at most five short bullets with "
            "the key figures and drivers. Avoid accounting detail unless it changes the conclusion."
        ),
    ),
    Profile(
        id="auditor", label="Auditor", role="Auditor · compliance",
        focus="Risks, controls, legal matters and exact wording",
        section_weights={"1A": 0.8, "9A": 0.8, "3": 0.6, "8": 0.3},
        answer_style=(
            "Quote the filing's exact wording for each claim and name its section. State clearly when "
            "the documents do not support a conclusion. Flag inconsistencies between sections or years."
        ),
    ),
    Profile(
        id="investor", label="Investor", role="Investor · investor relations",
        focus="Trends across years, capital returns and outlook",
        section_weights={"7": 0.6, "5": 0.6, "1A": 0.3},
        answer_style=(
            "Frame figures as trends across the years available, with growth rates where the inputs "
            "are present. Mention capital returns and stated risks when relevant."
        ),
        k_bonus=1,
    ),
)}
DEFAULT_PROFILE = "analyst"
CUSTOM_PROFILE = "custom"

# 10-K sections a user can prefer in a custom profile.
SECTION_CHOICES: Dict[str, str] = {
    "1": "Item 1 · Business",
    "1A": "Item 1A · Risk factors",
    "1C": "Item 1C · Cybersecurity",
    "3": "Item 3 · Legal proceedings",
    "5": "Item 5 · Market for equity",
    "7": "Item 7 · MD&A",
    "7A": "Item 7A · Market risk",
    "8": "Item 8 · Financial statements",
    "9A": "Item 9A · Controls",
}


def custom_profile(sections: Sequence[str] = (), style: str = "") -> Profile:
    """A profile the user defines: preferred sections and their own answer instructions."""
    return Profile(
        id=CUSTOM_PROFILE, label="Custom", role="reader with custom preferences",
        focus="Your own sections and instructions",
        section_weights={str(s): 0.8 for s in sections if str(s) in SECTION_CHOICES},
        answer_style=str(style or "").strip(),
    )


# ── question types (the thesis benchmark's archetypes, recognised without a model) ──
KIND_LOOKUP = "lookup"          # one figure or fact, one period   → single-hop specific
KIND_MULTI_YEAR = "multi_year"  # the same item across periods     → multi-hop specific
KIND_ANALYTICAL = "analytical"  # why / how / relationships        → multi-hop abstract
KIND_NARRATIVE = "narrative"    # qualitative, one topic           → single-hop

_NUMERIC = re.compile(
    r"\b(how much|how many|what (?:was|were|is|are) the (?:total|amount)|total|revenue|net sales|sales|income|"
    r"expense|expenses|margin|eps|earnings per share|cash|dividend|repurchase|buyback|shares|debt|assets|"
    r"liabilities|cost of sales|r&d|percentage|percent|ratio)\b|[$%]|\b\d[\d,.]*\s*(?:million|billion)\b",
    re.I,
)
# Words that ask for reasons or relationships. A bare "how did X change" is a comparison.
_ANALYTICAL = re.compile(
    r"\b(why|explain|relationship|relate[sd]?|impact|affect(?:s|ed)?|driv(?:e|es|en|er|ers)|reasons?|"
    r"implications?|strategy|interplay|tie(?:s)? into|connected|what role)\b",
    re.I,
)
_HOW = re.compile(r"\bhow (?:does|do|did|has|have|is|are|would|could|might)\b", re.I)
_COMPARISON = re.compile(r"\b(compare|comparison|versus|vs\.?|change[ds]?|trend|growth|grew|increase[ds]?|decrease[ds]?|over time|year[- ]over[- ]year)\b", re.I)


@dataclass(frozen=True)
class QueryShape:
    kind: str
    years: Tuple[int, ...]
    numeric: bool

    @property
    def label(self) -> str:
        return {
            KIND_LOOKUP: "single figure / fact",
            KIND_MULTI_YEAR: f"comparison across {len(self.years)} years" if self.years else "comparison over time",
            KIND_ANALYTICAL: "analytical (why / how)",
            KIND_NARRATIVE: "qualitative question",
        }[self.kind]


def classify(query: str, years: Sequence[int]) -> QueryShape:
    numeric = bool(_NUMERIC.search(query))
    comparison = bool(_COMPARISON.search(query))
    analytical = bool(_ANALYTICAL.search(query)) or (bool(_HOW.search(query)) and not comparison)
    years = tuple(sorted(set(int(y) for y in years)))
    if len(years) >= 2 or (comparison and numeric and not analytical):
        kind = KIND_MULTI_YEAR
    elif analytical:
        kind = KIND_ANALYTICAL
    elif numeric:
        kind = KIND_LOOKUP
    else:
        kind = KIND_NARRATIVE
    return QueryShape(kind=kind, years=years, numeric=numeric)


@dataclass(frozen=True)
class RetrievalPlan:
    mode: str
    label: str
    top_k: int
    candidate_k: int
    use_bm25: bool
    use_reranker: bool
    hyde: str
    year_scope: bool
    balance_years: bool
    collapse_repeats: bool
    clean_bm25: bool
    section_weights: Dict[str, float]
    answer_style: str
    rationale: Tuple[str, ...]
    shape: Optional[QueryShape] = None
    profile_id: str = DEFAULT_PROFILE
    preset: str = ""


def plan_retrieval(
    query: str,
    years: Sequence[int],
    *,
    mode: str = MODE_ADAPTIVE,
    profile_id: str = DEFAULT_PROFILE,
    thesis_preset: str = DEFAULT_THESIS_PRESET,
    manual: Optional[Dict[str, object]] = None,
    allow_hyde: bool = False,
    hyde_small_model: bool = False,
    custom_sections: Sequence[str] = (),
    custom_style: str = "",
) -> RetrievalPlan:
    """Build the retrieval plan for one question.

    ``manual`` holds the sidebar settings (top_k, candidate_k, use_bm25, use_reranker,
    hyde, year_scope). ``allow_hyde`` is the user's HyDE switch; ``hyde_small_model``
    says a separate small model is chosen for HyDE (the CFG-4-LITE setup).
    """
    manual = dict(manual or {})
    if profile_id == CUSTOM_PROFILE:
        profile = custom_profile(custom_sections, custom_style)
    else:
        profile = PROFILES.get(profile_id) or PROFILES[DEFAULT_PROFILE]

    if mode == MODE_THESIS:
        preset_id = thesis_preset if thesis_preset in THESIS_PRESETS else DEFAULT_THESIS_PRESET
        p = THESIS_PRESETS[preset_id]
        return RetrievalPlan(
            mode=mode, label=f"Thesis · {p['label']}", top_k=int(p["top_k"]), candidate_k=int(p["candidate_k"]),
            use_bm25=bool(p["use_bm25"]), use_reranker=bool(p["use_reranker"]), hyde=str(p["hyde"]),
            year_scope=False, balance_years=False, collapse_repeats=False, clean_bm25=False,
            section_weights={}, answer_style="",
            rationale=(f"Thesis reproduction: {preset_id} exactly as evaluated, without later retrieval changes.",),
            profile_id=profile.id, preset=preset_id,
        )

    if mode == MODE_MANUAL:
        year_scope = bool(manual.get("year_scope", True))
        return RetrievalPlan(
            mode=mode, label="Manual", top_k=int(manual.get("top_k", 3)), candidate_k=int(manual.get("candidate_k", 15)),
            use_bm25=bool(manual.get("use_bm25", False)), use_reranker=bool(manual.get("use_reranker", False)),
            hyde=str(manual.get("hyde", HYDE_OFF)), year_scope=year_scope, balance_years=year_scope,
            collapse_repeats=True, clean_bm25=True, section_weights=dict(profile.section_weights),
            answer_style=profile.answer_style,
            rationale=("Manual settings from the sidebar.", f"Profile: {profile.label}."),
            profile_id=profile.id,
        )

    shape = classify(query, years)
    top_k, candidate_k, hyde = 3, 15, HYDE_OFF
    why = ["Base: CFG-3 (hybrid search + cross-encoder), the best configuration in the thesis."]
    if shape.kind == KIND_MULTI_YEAR:
        top_k = min(6, max(3, len(shape.years) + 1))
        candidate_k = 20
        why.append(f"{shape.label.capitalize()}: K={top_k}, with at least one passage per requested year.")
    elif shape.kind == KIND_ANALYTICAL:
        top_k, candidate_k = 5, 25
        why.append("Analytical question: wider pool (25) and K=5. Multi-hop abstract questions had the lowest recall in the thesis.")
        if allow_hyde:
            hyde = HYDE_DECOUPLED if hyde_small_model else HYDE_MONOLITHIC
            why.append("HyDE on for this question type" + (" with the small model (CFG-4-LITE)." if hyde_small_model else "."))
    elif shape.kind == KIND_LOOKUP:
        why.append("Single figure: K=3 (the thesis found no gain from K=5).")
    else:
        why.append("Qualitative question: K=3.")
    if profile.k_bonus and shape.kind in (KIND_MULTI_YEAR, KIND_ANALYTICAL):
        top_k = min(6, top_k + profile.k_bonus)
    if profile.section_weights:
        sections = ", ".join(f"Item {s}" for s in profile.section_weights)
        why.append(f"Profile {profile.label}: prefers {sections}.")
    return RetrievalPlan(
        mode=mode, label=f"Adaptive · {shape.label}", top_k=top_k, candidate_k=candidate_k,
        use_bm25=True, use_reranker=True, hyde=hyde, year_scope=True, balance_years=True,
        collapse_repeats=True, clean_bm25=True, section_weights=dict(profile.section_weights),
        answer_style=profile.answer_style, rationale=tuple(why), shape=shape, profile_id=profile.id,
    )


def section_item(label: str) -> str:
    """'Item 7A. Quantitative …' → '7A'."""
    m = re.match(r"\s*Item\s+([0-9]+[A-C]?)", str(label or ""), re.I)
    return m.group(1).upper() if m else ""


def apply_section_weights(ranked: Sequence[object], weights: Dict[str, float], strength: float = 0.15) -> list:
    """Nudge reranked candidates from the sections a profile cares about.

    The bonus is a share of the score spread, so it works for cross-encoder logits and
    for fusion scores alike, and it reorders close candidates without overriding a much
    more relevant passage from another section.
    """
    items = list(ranked)
    if not weights or len(items) < 2:
        return items
    scores = [float(getattr(n, "score", 0.0) or 0.0) for n in items]
    spread = (max(scores) - min(scores)) or 1.0

    def adjusted(pair):
        idx, n = pair
        node = getattr(n, "node", n)
        item = section_item((getattr(node, "metadata", None) or {}).get("section_label", ""))
        return scores[idx] + strength * spread * weights.get(item, 0.0)

    order = sorted(enumerate(items), key=adjusted, reverse=True)
    return [n for _, n in order]
