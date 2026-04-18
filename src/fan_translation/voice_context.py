"""
Voice context builder — simplified port of MTLS VoiceRAGManager.get_voice_directive().

Core path: inline fingerprint injection, no ChromaDB, no Gemini Embeddings, no EPS bands.
All fingerprints relevant to the current source text are formatted as a
CHARACTER VOICE DIRECTIVE block and injected into the system prompt.

Optional enhanced path (future):
  When enable_voice_rag_embeddings=True in project.json, this module would:
    1. Embed each fingerprint description via Gemini Embeddings API
    2. Embed the source chunk
    3. Retrieve the top-K most relevant fingerprints by cosine similarity
    4. Return only those for injection (rather than all fingerprints)
  This reduces system prompt bloat on large-cast projects (10+ characters).
  Requires: pip install chromadb google-generativeai
"""

from __future__ import annotations

import re

from fan_translation.state import CharacterFingerprint, ProjectState


def build_voice_directive(state: ProjectState, source_text: str = "") -> str:
    """
    Build a CHARACTER VOICE DIRECTIVE block for system prompt injection.

    Simplified port of VoiceRAGManager.get_voice_directive() from:
      pipeline/pipeline/translator/voice_rag_manager.py:907

    Differences from MTLS:
      - No EPS band routing (no per-chapter emotional proximity data)
      - No voice trajectory (no cross-volume head/tail sample comparison)
      - No ChromaDB retrieval (inline injection of all relevant fingerprints)
      - No scene type classification
      - Filters fingerprints by name token presence in source_text;
        falls back to full set when source_text is empty or no match.

    Args:
        state:       ProjectState with loaded character_fingerprints.
        source_text: Current source text chunk. Used to filter which
                     characters are relevant to inject. Pass "" to inject all.

    Returns:
        Formatted directive string, or "" if no fingerprints loaded.
    """
    fps = state.character_fingerprints
    if not fps:
        return ""

    # Filter to characters mentioned in source_text (token-level name match)
    if source_text.strip():
        relevant = _filter_relevant_fingerprints(fps, source_text)
        if not relevant:
            relevant = fps  # fall back to full set — better than missing context
    else:
        relevant = fps

    lines: list[str] = []

    # ── Global policy block ───────────────────────────────────────────────────
    # Ported from MTLS metadata_en.json world_setting.honorifics + name_order.
    honorifics_label = {
        "retain":    "Retain all Japanese honorifics (-san, -kun, -chan, -sensei, -senpai, etc.) verbatim in EN output.",
        "translate": "Convert honorifics to equivalent EN address forms (e.g. -sensei → 'Doctor', 'Teacher').",
        "omit":      "Drop honorifics entirely; use bare names only.",
    }.get(state.honorifics_mode, "Retain all Japanese honorifics.")

    name_order_label = {
        "family_given": "Family-Given order (Japanese convention). e.g. 'Kurimoto Shigure', NOT 'Shigure Kurimoto'.",
        "given_family": "Given-Family order (Western convention). e.g. 'Shigure Kurimoto'.",
    }.get(state.name_order, "Family-Given order.")

    lines.append("## CHARACTER VOICE DIRECTIVE")
    lines.append("")
    lines.append("Global policy:")
    lines.append(f"  Honorifics: {honorifics_label}")
    lines.append(f"  Name order: {name_order_label}")
    if state.series_notes:
        lines.append(f"  Series context: {state.series_notes}")
    lines.append("")

    # ── Per-character fingerprints ────────────────────────────────────────────
    # Format mirrors MTLS VoiceRAGManager lines 1018–1126, stripped of EPS/trajectory.
    for fp in relevant:
        if not fp.name:
            continue

        cr_pct = max(0, min(100, int(fp.contraction_rate * 100)))
        formality_label = (
            "very formal — minimal contractions" if cr_pct < 25 else
            "formal"                              if cr_pct < 40 else
            "standard register"                   if cr_pct < 60 else
            "casual"                              if cr_pct < 80 else
            "very casual — heavy contractions"
        )

        lines.append(f"Character: {fp.name}")
        if fp.archetype:
            lines.append(f"  Archetype: {fp.archetype}")
        if fp.description:
            lines.append(f"  Voice: {fp.description}")
        lines.append(f"  Contraction rate: {cr_pct}% ({formality_label})")

        if fp.forbidden_vocabulary:
            forbidden_repr = ", ".join(f'"{w}"' for w in fp.forbidden_vocabulary[:8])
            lines.append(f"  Forbidden vocabulary: {forbidden_repr}")
        if fp.signature_phrases:
            sig_repr = ", ".join(f'"{p}"' for p in fp.signature_phrases[:5])
            lines.append(f"  Signature phrases: {sig_repr}")
        if fp.verbal_tics:
            tics_repr = ", ".join(str(t) for t in fp.verbal_tics[:4])
            lines.append(f"  Verbal tics: {tics_repr}")
        if fp.notes:
            lines.append(f"  Notes: {fp.notes}")
        lines.append("")

    return "\n".join(lines).rstrip()


def build_term_lock_block(state: ProjectState) -> list[dict]:
    """
    Build a term_lock list for injection into the user prompt JSON payload.

    Ported from MTLS term_lock.json schema v1.0.
    Returns a list of dicts; injected under "term_lock" key in the user prompt.
    Each entry: {"en": str, "forbidden": list[str], "note": str}

    The "jp" field is intentionally stripped — the model only needs the EN
    canonical form and what to avoid. JP forms are for human reference only.
    """
    if not state.term_lock:
        return []
    result = []
    for entry in state.term_lock:
        if not entry.en:
            continue
        item: dict = {"en": entry.en}
        if entry.forbidden:
            item["forbidden"] = list(entry.forbidden)
        if entry.note:
            item["note"] = entry.note
        result.append(item)
    return result


def _filter_relevant_fingerprints(
    fps: list[CharacterFingerprint],
    source_text: str,
) -> list[CharacterFingerprint]:
    """
    Return fingerprints whose character name (or any name token) appears
    in source_text. Token matching is case-insensitive; minimum token
    length is 2 characters to avoid false positives on short strings.

    This is the zero-cost equivalent of MTLS's ChromaDB retrieval step.
    For projects with >10 characters, the optional embeddings path would
    replace this with vector similarity filtering.
    """
    text_lower = source_text.lower()
    relevant: list[CharacterFingerprint] = []

    for fp in fps:
        name = fp.name.strip()
        if not name:
            continue
        # Full name match
        if name.lower() in text_lower:
            relevant.append(fp)
            continue
        # Individual name token match (family name or given name separately)
        tokens = [t for t in re.split(r"[\s\-]+", name) if len(t) >= 2]
        if any(t.lower() in text_lower for t in tokens):
            relevant.append(fp)

    return relevant
