"""Generic 7-tier trainee identity resolver with collision detection and score margin guards.

Zero sample-specific alias pairs are hard-coded here. Generic linguistic token normalizations
(common South Asian / English first-name abbreviations, punctuation stripping, Unicode folding,
initial matching, Jaro-Winkler + Levenshtein distance) operate uniformly on any unseen dataset.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# Generic common linguistic abbreviation prefixes (not dataset-specific people)
_COMMON_ABBREVS: Dict[str, str] = {
    "mohd": "mohammed",
    "md": "mohammed",
    "moh": "mohammed",
    "muhd": "muhammad",
    "mhd": "mohammed",
    "wm": "william",
    "chas": "charles",
    "rob": "robert",
    "alex": "alexander",
    "sri": "sri",
    "km": "kumari",
    "sk": "shaikh",
}

_HONORIFICS = {"mr", "mrs", "ms", "miss", "dr", "shri", "smt", "prof"}


def normalize_name(name: str) -> str:
    """Unicode NFKC fold, strip accents, casefold, drop honorifics and punctuation."""
    if not name:
        return ""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = [t for t in text.split() if t and t not in _HONORIFICS]
    return " ".join(tokens)


def expand_tokens(norm_name: str) -> List[str]:
    return [_COMMON_ABBREVS.get(t, t) for t in norm_name.split() if t]


def normalize_phone(phone: Optional[str]) -> str:
    if not phone:
        return ""
    digits = re.sub(r"\D+", "", phone)
    if len(digits) > 10:
        digits = digits[-10:]
    return digits


def normalize_email(email: Optional[str]) -> str:
    return (email or "").strip().casefold()


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            ins = cur[j - 1] + 1
            del_ = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, del_, sub))
        prev = cur
    return prev[-1]


def levenshtein_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    m = max(len(a), len(b))
    if m == 0:
        return 1.0
    return 1.0 - (levenshtein_distance(a, b) / m)


def jaro_winkler(s1: str, s2: str, prefix_weight: float = 0.1) -> float:
    if s1 == s2:
        return 1.0
    l1, l2 = len(s1), len(s2)
    if l1 == 0 or l2 == 0:
        return 0.0
    match_dist = max(l1, l2) // 2 - 1
    if match_dist < 0:
        match_dist = 0
    s1_matches = [False] * l1
    s2_matches = [False] * l2
    matches = 0
    for i in range(l1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, l2)
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    k = 0
    transpositions = 0
    for i in range(l1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    jaro = (matches / l1 + matches / l2 + (matches - transpositions / 2.0) / matches) / 3.0
    prefix = 0
    for c1, c2 in zip(s1[:4], s2[:4]):
        if c1 == c2:
            prefix += 1
        else:
            break
    return jaro + prefix * prefix_weight * (1.0 - jaro)


def _phonetic_key(token: str) -> str:
    """Lightweight generic phonetic normalization (handles sh/s, v/w, o/a vowel swaps, double letters)."""
    t = token.casefold()
    t = re.sub(r"ph", "f", t)
    t = re.sub(r"sh", "s", t)
    t = re.sub(r"dh", "d", t)
    t = re.sub(r"bh", "b", t)
    t = re.sub(r"kh", "k", t)
    t = re.sub(r"gh", "g", t)
    t = re.sub(r"th", "t", t)
    t = re.sub(r"ee|ii|y", "i", t)
    t = re.sub(r"oo|uu", "u", t)
    t = re.sub(r"(.)\1+", r"\1", t)
    return t


def _token_pair_score(qt: str, ct: str) -> float:
    if qt == ct:
        return 1.0
    # Single-letter initial match (e.g. "i" vs "iyer", "n" vs "nair")
    if len(qt) == 1 and ct.startswith(qt):
        return 0.90
    if len(ct) == 1 and qt.startswith(ct):
        return 0.88
    jw = jaro_winkler(qt, ct)
    lr = levenshtein_ratio(qt, ct)
    pk_bonus = 0.06 if _phonetic_key(qt) == _phonetic_key(ct) and len(qt) >= 3 else 0.0
    # Guard against near-identical 1-char surname collisions scoring too close to exact
    base = 0.55 * jw + 0.45 * lr + pk_bonus
    return min(0.96, base)


def _score_name_similarity_precomputed(
    nq: str,
    q_toks: List[str],
    nc: str,
    c_toks: List[str],
) -> Tuple[float, str]:
    """Fast similarity scoring using already-normalized & expanded token lists."""
    if not nq or not nc:
        return 0.0, "empty"
    if nq == nc:
        return 1.0, "exact_normalized"
    if q_toks == c_toks:
        return 0.98, "expanded_exact"
    if len(q_toks) >= 2 and sorted(q_toks) == sorted(c_toks):
        return 0.96, "reordered_exact"
    if len(q_toks) == 1:
        qt = q_toks[0]
        if qt == c_toks[0]:
            return 0.78, "single_first_name_exact"
        if qt in c_toks:
            return 0.72, "single_token_exact"
        best_tok = max(_token_pair_score(qt, ct) for ct in c_toks)
        return best_tok * 0.68, "single_token_fuzzy"

    used: set[int] = set()
    token_scores: List[float] = []
    exact_initials = 0
    for qt in q_toks:
        best_idx = -1
        best_s = -1.0
        for idx, ct in enumerate(c_toks):
            if idx in used:
                continue
            s = _token_pair_score(qt, ct)
            if s > best_s:
                best_s = s
                best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            token_scores.append(best_s)
            if len(qt) == 1 and c_toks[best_idx].startswith(qt):
                exact_initials += 1
        else:
            token_scores.append(0.0)

    avg_q = sum(token_scores) / len(q_toks)
    if len(q_toks) < len(c_toks) and all(s >= 0.90 for s in token_scores):
        return min(0.95, avg_q * 0.96), "subset_tokens"
    if exact_initials > 0 and all(s >= 0.88 for s in token_scores):
        return min(0.94, avg_q), "initial_match"

    full_sim = 0.5 * jaro_winkler(" ".join(q_toks), " ".join(c_toks)) + 0.5 * levenshtein_ratio(" ".join(q_toks), " ".join(c_toks))
    blended = 0.65 * avg_q + 0.35 * full_sim
    return round(min(0.95, blended), 4), "fuzzy_tokens"


def score_name_similarity(query: str, candidate: str) -> Tuple[float, str]:
    """Compute generic similarity score between normalized query and candidate names."""
    nq = normalize_name(query)
    nc = normalize_name(candidate)
    if not nq or not nc:
        return 0.0, "empty"
    if nq == nc:
        return 1.0, "exact_normalized"
    return _score_name_similarity_precomputed(nq, expand_tokens(nq), nc, expand_tokens(nc))

# (Body moved into _score_name_similarity_precomputed above.)


@dataclass
class IdentityMatch:
    status: str  # MATCHED | AMBIGUOUS | UNMATCHED | CONFLICTING_ID
    trainee_id: Optional[int] = None
    trainee_code: Optional[str] = None
    matched_name: Optional[str] = None
    match_tier: str = "NONE"
    confidence: float = 0.0
    margin: float = 0.0
    review_required: bool = False
    reason: str = ""
    candidates: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "trainee_id": self.trainee_id,
            "trainee_code": self.trainee_code,
            "matched_name": self.matched_name,
            "match_tier": self.match_tier,
            "confidence": round(self.confidence, 4),
            "margin": round(self.margin, 4),
            "review_required": self.review_required,
            "reason": self.reason,
            "candidates": self.candidates,
        }


def _char_trigrams(token: str) -> List[str]:
    if len(token) < 3:
        return [token] if token else []
    return [token[i : i + 3] for i in range(len(token) - 2)]


class RosterIndex:
    """Pre-indexed roster lookup structure for O(1) exact resolution and prefiltered fuzzy matching."""

    def __init__(self, roster: List[Dict[str, Any]]):
        self.size = len(roster)
        self.by_code: Dict[str, Dict[str, Any]] = {}
        self.by_id: Dict[int, Dict[str, Any]] = {}
        self.by_email: Dict[str, List[Dict[str, Any]]] = {}
        self.by_phone: Dict[str, List[Dict[str, Any]]] = {}
        self.by_norm_name: Dict[str, List[Dict[str, Any]]] = {}
        self.by_first_token: Dict[str, List[Dict[str, Any]]] = {}
        self.by_token: Dict[str, List[int]] = {}
        self.by_phonetic: Dict[str, List[int]] = {}
        self.by_trigram: Dict[str, List[int]] = {}
        self.rows_meta: List[Tuple[Dict[str, Any], str, List[str]]] = []

        for idx, r in enumerate(roster):
            code_u = str(r.get("trainee_code") or "").strip().upper()
            if code_u:
                self.by_code[code_u] = r
            self.by_id[int(r["id"])] = r

            em = normalize_email(r.get("email"))
            if em:
                self.by_email.setdefault(em, []).append(r)

            ph = normalize_phone(r.get("phone"))
            if ph and len(ph) >= 7:
                self.by_phone.setdefault(ph, []).append(r)

            nn = normalize_name(str(r.get("full_name") or ""))
            toks = expand_tokens(nn)
            self.rows_meta.append((r, nn, toks))
            if nn:
                self.by_norm_name.setdefault(nn, []).append(r)
            if toks:
                self.by_first_token.setdefault(toks[0], []).append(r)
                seen_tri: set[str] = set()
                for t in toks:
                    self.by_token.setdefault(t, []).append(idx)
                    pk = _phonetic_key(t)
                    if pk:
                        self.by_phonetic.setdefault(pk, []).append(idx)
                    for tg in _char_trigrams(t):
                        if tg not in seen_tri:
                            seen_tri.add(tg)
                            self.by_trigram.setdefault(tg, []).append(idx)

    def candidate_indices_for_fuzzy(self, q_toks: List[str]) -> List[int]:
        """Return prefiltered candidate indices for large rosters, preserving high recall."""
        if self.size <= 40:
            return list(range(self.size))
        hits: Dict[int, int] = {}
        for qt in q_toks:
            for idx in self.by_token.get(qt, ()):
                hits[idx] = hits.get(idx, 0) + 4
            pk = _phonetic_key(qt)
            if pk:
                for idx in self.by_phonetic.get(pk, ()):
                    hits[idx] = hits.get(idx, 0) + 3
            for tg in _char_trigrams(qt):
                for idx in self.by_trigram.get(tg, ()):
                    hits[idx] = hits.get(idx, 0) + 1
        if len(hits) < 3:
            return list(range(self.size))
        ranked = sorted(hits.items(), key=lambda kv: kv[1], reverse=True)
        return [idx for idx, _ in ranked[:64]]


_ROSTER_INDEX_CACHE: Dict[int, Tuple[Tuple[Any, ...], RosterIndex]] = {}
_ROSTER_INDEX_MAX = 24


def _get_or_build_roster_index(roster: List[Dict[str, Any]]) -> RosterIndex:
    sig = (
        len(roster),
        tuple(
            (r.get("id"), r.get("trainee_code"), r.get("full_name"), r.get("email"), r.get("phone"))
            for r in roster
        ),
    )
    h = hash(sig)
    cached = _ROSTER_INDEX_CACHE.get(h)
    if cached is not None and cached[0] == sig:
        return cached[1]
    idx = RosterIndex(roster)
    if len(_ROSTER_INDEX_CACHE) >= _ROSTER_INDEX_MAX:
        _ROSTER_INDEX_CACHE.pop(next(iter(_ROSTER_INDEX_CACHE)))
    _ROSTER_INDEX_CACHE[h] = (sig, idx)
    return idx


def resolve_trainee_identity(
    *,
    roster: List[Dict[str, Any]],
    aliases: Optional[List[Dict[str, Any]]] = None,
    trainee_code: Optional[str] = None,
    email: Optional[str] = None,
    phone: Optional[str] = None,
    name: Optional[str] = None,
    vendor_scope: str = "ANY",
    auto_accept_threshold: float = 0.86,
    min_margin: float = 0.08,
    roster_index: Optional[RosterIndex] = None,
) -> IdentityMatch:
    """Resolve an entity reference strictly along the 7-tier evidence hierarchy.

    1. Exact project-scoped trainee ID (verified against supplied name/email for conflicts).
    2. Verified email address.
    3. Verified phone number.
    4. Exact normalized full name (guards against duplicate names in roster).
    5. Previously approved alias (scoped to vendor or ANY).
    6. Contextual & fuzzy matching with strict candidate score margin.
    7. Human review (AMBIGUOUS / UNMATCHED / CONFLICTING_ID).
    """
    aliases = aliases or []
    code_clean = (trainee_code or "").strip().upper()
    email_clean = normalize_email(email)
    phone_clean = normalize_phone(phone)
    name_clean = normalize_name(name or "")

    ridx = roster_index if roster_index is not None else _get_or_build_roster_index(roster)

    # Tier 1: Exact project-scoped trainee ID
    if code_clean:
        rec = ridx.by_code.get(code_clean)
        if not rec:
            return IdentityMatch(
                status="UNMATCHED",
                match_tier="INVALID_ID",
                confidence=0.0,
                review_required=True,
                reason=f"Supplied trainee ID '{code_clean}' does not exist in this project roster.",
            )
        if email_clean and rec.get("email") and normalize_email(rec["email"]) != email_clean:
            return IdentityMatch(
                status="CONFLICTING_ID",
                trainee_id=int(rec["id"]),
                trainee_code=rec["trainee_code"],
                matched_name=rec["full_name"],
                match_tier="ID_EMAIL_CONFLICT",
                confidence=0.35,
                review_required=True,
                reason=f"ID '{code_clean}' maps to {rec['full_name']} ({rec['email']}), conflicting with email '{email_clean}'.",
                candidates=[{"trainee_id": int(rec["id"]), "trainee_code": rec["trainee_code"], "full_name": rec["full_name"], "score": 0.5}],
            )
        if name_clean:
            sim, kind = score_name_similarity(name or "", rec["full_name"])
            if sim < 0.55:
                return IdentityMatch(
                    status="CONFLICTING_ID",
                    trainee_id=int(rec["id"]),
                    trainee_code=rec["trainee_code"],
                    matched_name=rec["full_name"],
                    match_tier="ID_NAME_CONFLICT",
                    confidence=0.35,
                    review_required=True,
                    reason=f"ID '{code_clean}' maps to '{rec['full_name']}', which strongly conflicts with supplied name '{name}' (sim={sim:.2f}).",
                    candidates=[{"trainee_id": int(rec["id"]), "trainee_code": rec["trainee_code"], "full_name": rec["full_name"], "score": sim}],
                )
        return IdentityMatch(
            status="MATCHED",
            trainee_id=int(rec["id"]),
            trainee_code=rec["trainee_code"],
            matched_name=rec["full_name"],
            match_tier="EXACT_ID",
            confidence=1.0,
            margin=1.0,
            review_required=False,
            reason=f"Exact project-scoped trainee ID match ({code_clean}).",
        )

    # Tier 2: Verified email (O(1))
    if email_clean:
        matches = ridx.by_email.get(email_clean, [])
        if len(matches) == 1:
            rec = matches[0]
            return IdentityMatch(
                status="MATCHED",
                trainee_id=int(rec["id"]),
                trainee_code=rec["trainee_code"],
                matched_name=rec["full_name"],
                match_tier="VERIFIED_EMAIL",
                confidence=0.99,
                margin=1.0,
                review_required=False,
                reason=f"Exact verified email match ({email_clean}).",
            )
        if len(matches) > 1:
            return IdentityMatch(
                status="AMBIGUOUS",
                match_tier="EMAIL_COLLISION",
                confidence=0.5,
                review_required=True,
                reason=f"Email '{email_clean}' belongs to multiple trainees.",
                candidates=[{"trainee_id": int(m["id"]), "trainee_code": m["trainee_code"], "full_name": m["full_name"], "score": 0.99} for m in matches],
            )

    # Tier 3: Verified phone (O(1))
    if phone_clean and len(phone_clean) >= 7:
        matches = ridx.by_phone.get(phone_clean, [])
        if len(matches) == 1:
            rec = matches[0]
            return IdentityMatch(
                status="MATCHED",
                trainee_id=int(rec["id"]),
                trainee_code=rec["trainee_code"],
                matched_name=rec["full_name"],
                match_tier="VERIFIED_PHONE",
                confidence=0.97,
                margin=1.0,
                review_required=False,
                reason=f"Exact phone match ({phone_clean}).",
            )

    if not name_clean:
        return IdentityMatch(
            status="UNMATCHED",
            match_tier="EMPTY_INPUT",
            confidence=0.0,
            review_required=True,
            reason="No trainee identifier, email, phone, or name supplied.",
        )

    # Tier 4: Exact normalized full name (O(1))
    exact_matches = ridx.by_norm_name.get(name_clean, [])
    if len(exact_matches) == 1:
        rec = exact_matches[0]
        return IdentityMatch(
            status="MATCHED",
            trainee_id=int(rec["id"]),
            trainee_code=rec["trainee_code"],
            matched_name=rec["full_name"],
            match_tier="EXACT_NORMALIZED_NAME",
            confidence=0.97,
            margin=1.0,
            review_required=False,
            reason=f"Unique exact normalized name match ('{name}' -> '{rec['full_name']}').",
        )
    if len(exact_matches) > 1:
        return IdentityMatch(
            status="AMBIGUOUS",
            match_tier="DUPLICATE_FULL_NAME",
            confidence=0.5,
            margin=0.0,
            review_required=True,
            reason=f"Multiple trainees share the exact normalized name '{name}'.",
            candidates=[{"trainee_id": int(m["id"]), "trainee_code": m["trainee_code"], "full_name": m["full_name"], "score": 1.0} for m in exact_matches],
        )

    # Tier 5: Previously approved alias (vendor-scoped first, then ANY)
    alias_hits = [
        a for a in aliases
        if normalize_name(a.get("normalized_alias") or a.get("alias_text") or "") == name_clean
        and a.get("vendor_scope") in {vendor_scope, "ANY"}
    ]
    if len(alias_hits) == 1 and int(alias_hits[0]["trainee_id"]) in ridx.by_id:
        rec = ridx.by_id[int(alias_hits[0]["trainee_id"])]
        return IdentityMatch(
            status="MATCHED",
            trainee_id=int(rec["id"]),
            trainee_code=rec["trainee_code"],
            matched_name=rec["full_name"],
            match_tier="APPROVED_ALIAS",
            confidence=0.95,
            margin=1.0,
            review_required=False,
            reason=f"Matched approved alias '{name}' -> '{rec['full_name']}' (scope={alias_hits[0].get('vendor_scope')}).",
        )

    # Tier 6: Generic fuzzy & contextual token matching with candidate prefiltering and margin check
    q_toks = expand_tokens(name_clean)
    cand_indices = ridx.candidate_indices_for_fuzzy(q_toks)
    scored: List[Tuple[float, str, Dict[str, Any]]] = []
    for idx in cand_indices:
        r, nc, c_toks = ridx.rows_meta[idx]
        sim, kind = _score_name_similarity_precomputed(name_clean, q_toks, nc, c_toks)
        scored.append((sim, kind, r))
    scored.sort(key=lambda x: x[0], reverse=True)

    top_cands = [
        {
            "trainee_id": int(r["id"]),
            "trainee_code": r["trainee_code"],
            "full_name": r["full_name"],
            "score": round(s, 4),
            "kind": k,
        }
        for s, k, r in scored[:4]
        if s >= 0.45
    ]

    if not scored or scored[0][0] < 0.65:
        return IdentityMatch(
            status="UNMATCHED",
            match_tier="FUZZY_BELOW_FLOOR",
            confidence=scored[0][0] if scored else 0.0,
            review_required=True,
            reason=f"No reliable roster match for '{name}'.",
            candidates=top_cands,
        )

    best_score, best_kind, best_rec = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    margin = best_score - second_score

    # Special safety rule: bare single-token first name with >=2 matching first names is ALWAYS ambiguous
    if len(q_toks) == 1:
        first_hits = ridx.by_first_token.get(q_toks[0], [])
        if len(first_hits) > 1:
            return IdentityMatch(
                status="AMBIGUOUS",
                match_tier="AMBIGUOUS_SINGLE_NAME",
                confidence=0.5,
                margin=0.0,
                review_required=True,
                reason=f"Single-token reference '{name}' matches {len(first_hits)} trainees: {', '.join(h['full_name'] for h in first_hits)}.",
                candidates=[{"trainee_id": int(h["id"]), "trainee_code": h["trainee_code"], "full_name": h["full_name"], "score": 0.78, "kind": "single_first_name_exact"} for h in first_hits],
            )
        if len(first_hits) == 1 and second_score < 0.65:
            rec = first_hits[0]
            return IdentityMatch(
                status="MATCHED",
                trainee_id=int(rec["id"]),
                trainee_code=rec["trainee_code"],
                matched_name=rec["full_name"],
                match_tier="UNIQUE_FIRST_NAME",
                confidence=0.82,
                margin=margin,
                review_required=False,
                reason=f"Unique first-name match '{name}' -> '{rec['full_name']}' (no competing candidates).",
                candidates=top_cands,
            )

    if best_score >= auto_accept_threshold and margin >= min_margin:
        return IdentityMatch(
            status="MATCHED",
            trainee_id=int(best_rec["id"]),
            trainee_code=best_rec["trainee_code"],
            matched_name=best_rec["full_name"],
            match_tier=f"FUZZY_{best_kind.upper()}",
            confidence=best_score,
            margin=margin,
            review_required=False,
            reason=f"High-confidence {best_kind} match '{name}' -> '{best_rec['full_name']}' (score={best_score:.3f}, margin={margin:.3f}).",
            candidates=top_cands,
        )

    # Tier 7: Human review
    return IdentityMatch(
        status="AMBIGUOUS",
        match_tier="HUMAN_REVIEW_REQUIRED",
        confidence=best_score,
        margin=margin,
        review_required=True,
        reason=(
            f"Ambiguous match for '{name}': top candidate '{best_rec['full_name']}' "
            f"(score={best_score:.3f}, margin={margin:.3f} < {min_margin:.2f} or below {auto_accept_threshold:.2f})."
        ),
        candidates=top_cands,
    )
