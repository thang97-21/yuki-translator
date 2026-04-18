"""
style_guides.py — Lightweight style reference loader for Yuki Translator.

Reads grammar_rag_lite.json and literacy_techniques_lite.json from the config
directory and formats compact injection blocks for build_user_prompt().

Design constraints:
  - Grammar hint  ≤ 250 tokens  (compact idiom cheat-sheet, not full JSON)
  - Literacy hint ≤ 120 tokens  (filter removal + show/tell rules)
  - Both blocks are OPTIONAL — falls back to empty string if files are absent.
  - Zero hard dependencies beyond stdlib json + pathlib.

Ported from MTLS Tier-1 JSON injection pattern (prompt_loader.py).
"""

from __future__ import annotations

import json
from pathlib import Path


# ── Config file locations ─────────────────────────────────────────────────────

_CONFIG_DIR = Path(__file__).parent.parent.parent / "config"
_GRAMMAR_FILE = _CONFIG_DIR / "grammar_rag_lite.json"
_LITERARY_FILE = _CONFIG_DIR / "literacy_techniques_lite.json"


# ── Internal cache (loaded once per process) ──────────────────────────────────

_grammar_cache: dict | None = None
_literary_cache: dict | None = None


def _load_grammar() -> dict:
    global _grammar_cache
    if _grammar_cache is None:
        try:
            _grammar_cache = json.loads(_GRAMMAR_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _grammar_cache = {}
    return _grammar_cache


def _load_literary() -> dict:
    global _literary_cache
    if _literary_cache is None:
        try:
            _literary_cache = json.loads(_LITERARY_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _literary_cache = {}
    return _literary_cache


# ── Public API ────────────────────────────────────────────────────────────────

def build_grammar_hint() -> str:
    """
    Format a compact JP→EN idiom cheat-sheet from grammar_rag_lite.json.

    Output is a short plain-text block (~250 tokens max) listing the most
    common JP grammar patterns and their natural EN equivalents.
    No inline examples — the config file holds the full reference.
    Intended for injection into the user prompt's grammar_reference field.

    Returns empty string if the config file is absent.
    """
    data = _load_grammar()
    categories = data.get("categories", {})
    if not categories:
        return ""

    # Category display names (concise labels for the prompt)
    CAT_LABELS: dict[str, str] = {
        "high_frequency_transcreations": "Common transcreations",
        "topic_subject_ha_ga":           "は/が",
        "teiru_aspect":                  "〜ている",
        "nda_ndesu_explanatory":         "んだ/んです",
        "response_particles":            "Particles (ね/よ/よね)",
        "tense_harmonization":           "Tense",
        "contrastive_comparison":        "Contrast (〜が/けど)",
        "natural_transitions":           "Transitions",
    }

    lines = ["JP→EN GRAMMAR REFERENCE:"]
    for cat_name, cat in categories.items():
        patterns = cat.get("patterns", [])
        if not patterns:
            continue
        label = CAT_LABELS.get(cat_name, cat_name)
        entries = []
        for p in patterns[:3]:  # max 3 per category
            indicators = p.get("jp_indicators", [])
            en = p.get("en_pattern", "")
            if not en:
                continue
            ind_str = "/".join(str(i) for i in indicators[:2]) if indicators else "—"
            entries.append(f"{ind_str}→{en[:55]}")
        if entries:
            lines.append(f"  [{label}] " + " | ".join(entries))

    return "\n".join(lines)


def build_literary_hint() -> str:
    """
    Format a compact literary technique reference from literacy_techniques_lite.json.

    Output is a short plain-text block (~100 tokens) covering:
      - Filter word removal (she saw → direct perception)
      - Show-don't-tell banned phrases + alternatives
      - Free indirect discourse instruction
      - Common tense violation fixes

    Returns empty string if the config file is absent.
    """
    data = _load_literary()
    if not data:
        return ""

    parts: list[str] = []

    # Filter removal
    filt = data.get("filter_removal", {})
    banned_filters = filt.get("banned", [])
    if banned_filters:
        parts.append(
            "FILTER REMOVAL: Remove filter words before perception — never write "
            + ", ".join(f'"{w}"' for w in banned_filters)
            + ". Transform: 'She saw rain' → 'Rain lashed the windows.'"
        )

    # Show don't tell
    sdt = data.get("show_dont_tell", {})
    banned_phrases = sdt.get("banned_phrases", [])
    alts = sdt.get("alternatives", [])
    if banned_phrases:
        parts.append(
            "SHOW DON'T TELL: Never write "
            + ", ".join(f'"{p}"' for p in banned_phrases[:5])
            + ". Show emotion through action/sensation/silence instead."
        )
    if alts and isinstance(alts, list):
        alt_strs = [
            f'"{a["tell"]}" → "{a["show"]}"'
            for a in alts[:4]
            if isinstance(a, dict) and "tell" in a and "show" in a
        ]
        if alt_strs:
            parts.append("  Examples: " + " | ".join(alt_strs))

    # Free indirect discourse (single line)
    fid = data.get("free_indirect_discourse", {})
    fid_instr = fid.get("instruction", "")
    if fid_instr:
        parts.append(f"FREE INDIRECT DISCOURSE: {fid_instr[:220]}")

    # Tense violations (top 2 only)
    tense = data.get("tense_rules", {})
    violations = tense.get("common_violations", [])
    if violations:
        fixes = [
            f'"{v["violation"]}" → "{v["fix"]}"'
            for v in violations[:2]
            if isinstance(v, dict) and "violation" in v and "fix" in v
        ]
        if fixes:
            parts.append("TENSE FIXES: " + " | ".join(fixes))

    return "\n".join(parts)
