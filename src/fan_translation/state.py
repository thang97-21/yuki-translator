"""
Project state — persistent character fingerprints, term lock, and series policy.

Simplified port of MTLS metadata_en.json + term_lock.json schema.
Stored as project_state.json alongside project.json.

Core path (no extra dependencies):
  - Character fingerprints injected inline into every system prompt
  - Term lock injected into every user prompt payload
  - Name order and honorifics mode enforced globally

Optional enhanced path (requires separate install):
  - Gemini Embeddings + ChromaDB for vector-similarity voice retrieval
    (set enable_voice_rag_embeddings=true in project.json — not yet implemented)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class CharacterFingerprint:
    """
    Per-character voice profile.

    Ported from MTLS character_voice_fingerprints schema (metadata_en.json v4.0).
    Simplified: no EPS bands, no cross-volume trajectory, no ChromaDB indexing.
    The contraction_rate is a single float (0.0 = ultra-formal, 1.0 = maximally casual).
    For multi-layer rates (MTLS contraction_rate_by_layer), use notes.
    """
    name: str                                            # canonical EN name, Family-Given order
    description: str                                     # voice profile summary
    archetype: str = ""                                  # kuudere, tsundere, deredere, etc.
    contraction_rate: float = 0.5                        # 0.0–1.0
    forbidden_vocabulary: list[str] = field(default_factory=list)
    signature_phrases: list[str] = field(default_factory=list)
    verbal_tics: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "archetype": self.archetype,
            "contraction_rate": self.contraction_rate,
            "forbidden_vocabulary": list(self.forbidden_vocabulary),
            "signature_phrases": list(self.signature_phrases),
            "verbal_tics": list(self.verbal_tics),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CharacterFingerprint":
        return cls(
            name=str(d.get("name", "")).strip(),
            description=str(d.get("description", "")).strip(),
            archetype=str(d.get("archetype", "")).strip(),
            contraction_rate=float(d.get("contraction_rate", 0.5)),
            forbidden_vocabulary=[str(v) for v in d.get("forbidden_vocabulary", [])],
            signature_phrases=[str(v) for v in d.get("signature_phrases", [])],
            verbal_tics=[str(v) for v in d.get("verbal_tics", [])],
            notes=str(d.get("notes", "")).strip(),
        )


@dataclass(slots=True)
class TermLockEntry:
    """
    Locked terminology entry — verbatim-enforced canonical rendering.

    Ported from MTLS term_lock.json schema v1.0.
    The 'en' field is the ONLY acceptable EN rendering.
    Any string in 'forbidden' must never appear in output.
    """
    jp: str                                              # JP source form (or empty for EN-only terms)
    en: str                                              # ONLY acceptable EN rendering
    forbidden: list[str] = field(default_factory=list)  # variants that must never appear
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "jp": self.jp,
            "en": self.en,
            "forbidden": list(self.forbidden),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TermLockEntry":
        return cls(
            jp=str(d.get("jp", "")).strip(),
            en=str(d.get("en", "")).strip(),
            forbidden=[str(v) for v in d.get("forbidden", [])],
            note=str(d.get("note", "")).strip(),
        )


@dataclass(slots=True)
class ProjectState:
    """
    Persistent project-level translation state.

    Stored at project_state.json alongside project.json.
    Survives browser restarts and session changes.
    Loaded once at server startup; saved on every write API call.

    character_fingerprints — voice profiles injected into the system prompt
    term_lock              — locked terms injected into every translate call
    honorifics_mode        — retain | translate | omit
    name_order             — family_given | given_family
    series_notes           — free-text cross-chapter memory for the translator
    """
    character_fingerprints: list[CharacterFingerprint] = field(default_factory=list)
    term_lock: list[TermLockEntry] = field(default_factory=list)
    honorifics_mode: str = "retain"         # "retain" | "translate" | "omit"
    name_order: str = "family_given"        # "family_given" | "given_family"
    series_notes: str = ""

    @classmethod
    def load(cls, path: str | Path) -> "ProjectState":
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return cls()
        fps = [
            CharacterFingerprint.from_dict(fp)
            for fp in raw.get("character_fingerprints", [])
            if isinstance(fp, dict) and fp.get("name")
        ]
        terms = [
            TermLockEntry.from_dict(t)
            for t in raw.get("term_lock", [])
            if isinstance(t, dict) and t.get("en")
        ]
        return cls(
            character_fingerprints=fps,
            term_lock=terms,
            honorifics_mode=str(raw.get("honorifics_mode", "retain")),
            name_order=str(raw.get("name_order", "family_given")),
            series_notes=str(raw.get("series_notes", "")),
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def to_dict(self) -> dict:
        return {
            "character_fingerprints": [fp.to_dict() for fp in self.character_fingerprints],
            "term_lock": [t.to_dict() for t in self.term_lock],
            "honorifics_mode": self.honorifics_mode,
            "name_order": self.name_order,
            "series_notes": self.series_notes,
        }

    def is_empty(self) -> bool:
        return not self.character_fingerprints and not self.term_lock and not self.series_notes
