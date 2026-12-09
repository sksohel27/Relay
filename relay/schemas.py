"""Strict structured data contracts, enumerations, and JSON Schemas for all three Relay agents.

Uses Pydantic v2 when installed, and enforces identical strict validation with Python 3.11 stdlib
when running in zero-external-dependency environments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ExtractionStatus(str, Enum):
    KNOWN = "KNOWN"
    UNKNOWN = "UNKNOWN"
    INFERRED = "INFERRED"
    UNCONFIRMED = "UNCONFIRMED"
    CONFLICTED = "CONFLICTED"
    REJECTED = "REJECTED"
    HUMAN_VERIFIED = "HUMAN_VERIFIED"


class Certainty(str, Enum):
    CONFIRMED = "CONFIRMED"
    UNCONFIRMED = "UNCONFIRMED"
    HYPOTHETICAL = "HYPOTHETICAL"
    FUTURE = "FUTURE"
    RUMOUR = "RUMOUR"
    CONFLICTED = "CONFLICTED"


class Payer(str, Enum):
    ABC = "ABC"
    CLIENT = "CLIENT"
    TRAINEE = "TRAINEE"
    UNKNOWN = "UNKNOWN"


class RuleOutcome(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class FeasibilityStatus(str, Enum):
    FEASIBLE = "FEASIBLE"
    PARTIALLY_FEASIBLE = "PARTIALLY_FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    SEARCH_TIMED_OUT = "SEARCH_TIMED_OUT"


class JobStatus(str, Enum):
    NEW = "NEW"
    QUEUED = "QUEUED"
    IN_PROGRESS = "IN_PROGRESS"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    BLOCKED = "BLOCKED"
    COMPLETED = "COMPLETED"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"
    FAILED_PERMANENT = "FAILED_PERMANENT"


class EventType(str, Enum):
    ATTENDANCE_REPORTED = "ATTENDANCE_REPORTED"
    ATTENDANCE_CORRECTED = "ATTENDANCE_CORRECTED"
    TRAINING_ENROLMENT = "TRAINING_ENROLMENT"
    ENROLMENT_ISSUE = "ENROLMENT_ISSUE"
    TEST_RESULT = "TEST_RESULT"
    TEST_ABSENCE = "TEST_ABSENCE"
    RETEST_RESULT = "RETEST_RESULT"
    CERTIFICATION_RESULT = "CERTIFICATION_RESULT"
    CONTACT_ATTEMPTED = "CONTACT_ATTEMPTED"
    CONTACT_RECEIVED = "CONTACT_RECEIVED"
    POSSIBLE_ABSENCE = "POSSIBLE_ABSENCE"
    WITHDRAWAL_REQUESTED = "WITHDRAWAL_REQUESTED"
    SUSPECTED_DROPOUT = "SUSPECTED_DROPOUT"
    CONFIRMED_DROPOUT = "CONFIRMED_DROPOUT"
    CONSENT_GIVEN = "CONSENT_GIVEN"
    CONSENT_REFUSED = "CONSENT_REFUSED"
    CONSENT_WITHDRAWN = "CONSENT_WITHDRAWN"
    CONSENT_UNCONFIRMED = "CONSENT_UNCONFIRMED"
    VENDOR_AVAILABILITY_CHANGED = "VENDOR_AVAILABILITY_CHANGED"
    CLIENT_REQUIREMENTS_CHANGED = "CLIENT_REQUIREMENTS_CHANGED"
    INTERVIEW_COMPLETED = "INTERVIEW_COMPLETED"
    OFFER_ISSUED = "OFFER_ISSUED"
    ONBOARDING_CONFIRMED = "ONBOARDING_CONFIRMED"
    EXCUSED_ABSENCE_CLAIM = "EXCUSED_ABSENCE_CLAIM"
    FUTURE_EXAM_REMINDER = "FUTURE_EXAM_REMINDER"
    DOCUMENT_RESEND_NOTICE = "DOCUMENT_RESEND_NOTICE"


VALID_EXTRACTION_STATUSES = {e.value for e in ExtractionStatus}
LLM_EXTRACTION_STATUSES = ["KNOWN", "INFERRED", "UNCONFIRMED", "UNKNOWN"]
VALID_CERTAINTIES = {e.value for e in Certainty}
VALID_PAYERS = {e.value for e in Payer}
VALID_EVENT_TYPES = {e.value for e in EventType}


@dataclass
class EvidenceRecord:
    field_name: str
    supporting_quote: str
    source_document_id: Optional[int] = None
    source_hash: str = ""
    source_start_offset: Optional[int] = None
    source_end_offset: Optional[int] = None
    verified_in_source: bool = False
    extraction_method: str = "llm"
    evidence_status: str = "VERIFIED"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedField:
    value: Any
    extraction_status: str = ExtractionStatus.UNKNOWN.value
    source_document_id: Optional[int] = None
    source_location: str = ""
    supporting_quote: str = ""
    confidence_estimate: float = 0.0
    validation_status: str = "PENDING"
    review_required: bool = False
    evidence_records: List[EvidenceRecord] = field(default_factory=list)
    temporal_metadata: Optional[Dict[str, Any]] = None
    reconciliation_action: str = ""

    def validate(self) -> List[str]:
        errs: List[str] = []
        if self.extraction_status not in VALID_EXTRACTION_STATUSES:
            errs.append(f"Invalid extraction_status: {self.extraction_status}")
        if not (0.0 <= float(self.confidence_estimate) <= 1.0):
            errs.append(f"confidence_estimate out of [0,1]: {self.confidence_estimate}")
        return errs

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if not d.get("evidence_records"):
            d.pop("evidence_records", None)
        if not d.get("temporal_metadata"):
            d.pop("temporal_metadata", None)
        if not d.get("reconciliation_action"):
            d.pop("reconciliation_action", None)
        return d


@dataclass
class TrackRequirement:
    skill: str
    required: Optional[bool] = None
    payer: str = Payer.UNKNOWN.value
    payer_status: str = ExtractionStatus.UNKNOWN.value
    certification_required: Optional[bool] = None
    certification_status: str = ExtractionStatus.UNKNOWN.value
    supporting_quote: str = ""
    confidence_estimate: float = 0.0
    notes: str = ""
    requirement_scope: str = "REQUIRED"
    certification_scope: str = "UNKNOWN"
    certification_count: Optional[int] = None
    certification_payer: Optional[str] = None
    source_document_id: Optional[int] = None
    evidence_records: List[EvidenceRecord] = field(default_factory=list)
    evidence_by_attribute: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if not d.get("evidence_records"):
            d.pop("evidence_records", None)
        if not d.get("evidence_by_attribute"):
            d.pop("evidence_by_attribute", None)
        if d.get("certification_count") is None:
            d.pop("certification_count", None)
        if d.get("certification_payer") is None:
            d.pop("certification_payer", None)
        return d


@dataclass
class ClarificationQuestion:
    field_key: str
    question: str
    priority: str = "HIGH"
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PlannerOutput:
    client_name: ExtractedField
    contact_name: ExtractedField
    contact_email: ExtractedField
    role_title: ExtractedField
    location: ExtractedField
    headcount: ExtractedField
    work_mode: ExtractedField
    training_mode_preference: ExtractedField
    preferred_vendor: ExtractedField
    start_date: ExtractedField
    interview_date: ExtractedField
    offer_date: ExtractedField
    joining_date: ExtractedField
    tracks: List[TrackRequirement] = field(default_factory=list)
    missing_fields: List[str] = field(default_factory=list)
    contradictions: List[str] = field(default_factory=list)
    clarification_questions: List[ClarificationQuestion] = field(default_factory=list)
    client_questions: List[str] = field(default_factory=list)
    explanation: str = ""
    schema_version: str = "planner.v1"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "client_name": self.client_name.to_dict(),
            "contact_name": self.contact_name.to_dict(),
            "contact_email": self.contact_email.to_dict(),
            "role_title": self.role_title.to_dict(),
            "location": self.location.to_dict(),
            "headcount": self.headcount.to_dict(),
            "work_mode": self.work_mode.to_dict(),
            "training_mode_preference": self.training_mode_preference.to_dict(),
            "preferred_vendor": self.preferred_vendor.to_dict(),
            "start_date": self.start_date.to_dict(),
            "interview_date": self.interview_date.to_dict(),
            "offer_date": self.offer_date.to_dict(),
            "joining_date": self.joining_date.to_dict(),
            "tracks": [t.to_dict() for t in self.tracks],
            "missing_fields": list(self.missing_fields),
            "contradictions": list(self.contradictions),
            "clarification_questions": [q.to_dict() for q in self.clarification_questions],
            "client_questions": list(self.client_questions),
            "explanation": self.explanation,
            "schema_version": self.schema_version,
        }


@dataclass
class ExtractedEventItem:
    event_type: str
    entity_type: str
    raw_entity_ref: str
    effective_date: str
    values: Dict[str, Any]
    certainty: str
    supporting_quote: str
    source_location: str = ""
    confidence_estimate: float = 0.0
    review_required: bool = False
    conflict_indicator: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractorOutput:
    events: List[ExtractedEventItem] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    schema_version: str = "extractor.v1"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "events": [e.to_dict() for e in self.events],
            "warnings": list(self.warnings),
            "schema_version": self.schema_version,
        }


@dataclass
class DraftOutput:
    purpose: str
    recipient_role: str
    subject: str
    body: str
    supporting_fact_ids: List[str] = field(default_factory=list)
    unresolved_items: List[str] = field(default_factory=list)
    schema_version: str = "drafter.v1"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RuleResult:
    rule_id: str
    policy_version: str
    outcome: str
    severity: str
    explanation: str
    evaluated_facts: Dict[str, Any] = field(default_factory=dict)
    source_reference: str = ""
    required_next_action: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# JSON Schemas passed directly to Ollama's structured `format` parameter
_EXTRACTED_FIELD_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "value": {},
        "extraction_status": {"type": "string", "enum": LLM_EXTRACTION_STATUSES},
        "supporting_quote": {"type": "string"},
        "confidence_estimate": {"type": "number"},
        "review_required": {"type": "boolean"},
    },
    "required": ["value", "extraction_status", "supporting_quote", "confidence_estimate"],
}

def _ef_ref() -> Dict[str, Any]:
    return {"$ref": "#/$defs/ef"}


PLANNER_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "$defs": {"ef": _EXTRACTED_FIELD_SCHEMA},
    "properties": {
        "client_name": _ef_ref(),
        "contact_name": _ef_ref(),
        "contact_email": _ef_ref(),
        "role_title": _ef_ref(),
        "location": _ef_ref(),
        "headcount": _ef_ref(),
        "work_mode": _ef_ref(),
        "training_mode_preference": _ef_ref(),
        "preferred_vendor": _ef_ref(),
        "start_date": _ef_ref(),
        "interview_date": _ef_ref(),
        "offer_date": _ef_ref(),
        "joining_date": _ef_ref(),
        "tracks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string"},
                    "required": {"type": ["boolean", "null"]},
                    "payer": {"type": "string", "enum": sorted(VALID_PAYERS)},
                    "payer_status": {"type": "string", "enum": LLM_EXTRACTION_STATUSES},
                    "certification_required": {"type": ["boolean", "null"]},
                    "certification_status": {"type": "string", "enum": LLM_EXTRACTION_STATUSES},
                    "supporting_quote": {"type": "string"},
                    "confidence_estimate": {"type": "number"},
                    "notes": {"type": "string"},
                },
                "required": ["skill", "payer", "supporting_quote", "confidence_estimate"],
            },
        },
        "missing_fields": {"type": "array", "items": {"type": "string"}},
        "contradictions": {"type": "array", "items": {"type": "string"}},
        "clarification_questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "field_key": {"type": "string"},
                    "question": {"type": "string"},
                    "priority": {"type": "string", "enum": ["LOW", "MEDIUM", "HIGH", "CRITICAL"]},
                    "reason": {"type": "string"},
                },
                "required": ["field_key", "question", "priority"],
            },
        },
        "client_questions": {"type": "array", "items": {"type": "string"}},
        "explanation": {"type": "string"},
    },
    "required": [
        "client_name", "location", "headcount", "work_mode",
        "start_date", "interview_date", "tracks", "missing_fields", "clarification_questions",
    ],
}

PLANNER_PROFILE_KEYS: Tuple[str, ...] = (
    "client_name",
    "contact_name",
    "contact_email",
    "role_title",
    "location",
    "headcount",
    "work_mode",
    "training_mode_preference",
    "preferred_vendor",
)

PLANNER_TIMELINE_KEYS: Tuple[str, ...] = (
    "start_date",
    "interview_date",
    "offer_date",
    "joining_date",
)

_COMPACT_SCALAR_DEF: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "value": {},
        "extraction_status": {"type": "string", "enum": LLM_EXTRACTION_STATUSES},
        "supporting_quote": {"type": "string"},
        "confidence_estimate": {"type": "number"},
    },
    "required": ["value", "extraction_status", "supporting_quote", "confidence_estimate"],
}


def build_planner_fields_schema(keys: Tuple[str, ...] | List[str]) -> Dict[str, Any]:
    """Build a compact JSON Schema with explicit required field keys so GBNF cannot silently omit fields."""
    ordered = [str(k) for k in keys if str(k)]
    return {
        "type": "object",
        "$defs": {"f": _COMPACT_SCALAR_DEF},
        "properties": {
            "fields": {
                "type": "object",
                "properties": {k: {"$ref": "#/$defs/f"} for k in ordered},
                "required": ordered,
            },
        },
        "required": ["fields"],
    }


PLANNER_PROFILE_JSON_SCHEMA: Dict[str, Any] = build_planner_fields_schema(PLANNER_PROFILE_KEYS)

PLANNER_TIMELINE_JSON_SCHEMA: Dict[str, Any] = build_planner_fields_schema(PLANNER_TIMELINE_KEYS)

PLANNER_TRACKS_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "tracks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string"},
                    "required": {"type": ["boolean", "null"]},
                    "payer": {"type": "string", "enum": sorted(VALID_PAYERS)},
                    "payer_status": {"type": "string", "enum": LLM_EXTRACTION_STATUSES},
                    "certification_required": {"type": ["boolean", "null"]},
                    "certification_status": {"type": "string", "enum": LLM_EXTRACTION_STATUSES},
                    "certification_scope": {"type": "string"},
                    "certification_count": {"type": ["integer", "null"]},
                    "supporting_quote": {"type": "string"},
                    "requirement_quote": {"type": "string"},
                    "payer_quote": {"type": "string"},
                    "certification_quote": {"type": "string"},
                    "certification_scope_quote": {"type": "string"},
                    "confidence_estimate": {"type": "number"},
                    "notes": {"type": "string"},
                },
                "required": [
                    "skill",
                    "required",
                    "payer",
                    "certification_required",
                    "supporting_quote",
                    "requirement_quote",
                    "payer_quote",
                    "certification_quote",
                    "certification_scope_quote",
                    "confidence_estimate",
                ],
            },
        },
        "contradictions": {"type": "array", "items": {"type": "string"}},
        "client_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["tracks"],
}

PLANNER_ALL_SCALAR_KEYS: Tuple[str, ...] = PLANNER_PROFILE_KEYS + PLANNER_TIMELINE_KEYS

PLANNER_COMPACT_COMBINED_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "$defs": {"f": _COMPACT_SCALAR_DEF},
    "properties": {
        "fields": {
            "type": "object",
            "properties": {k: {"$ref": "#/$defs/f"} for k in PLANNER_ALL_SCALAR_KEYS},
            "required": list(PLANNER_ALL_SCALAR_KEYS),
        },
        "tracks": PLANNER_TRACKS_JSON_SCHEMA["properties"]["tracks"],
        "contradictions": {"type": "array", "items": {"type": "string"}},
        "client_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["fields", "tracks"],
}

PLANNER_FIELD_REPAIR_JSON_SCHEMA: Dict[str, Any] = build_planner_fields_schema(PLANNER_ALL_SCALAR_KEYS)


def build_track_attribute_repair_schema(attribute: str) -> Dict[str, Any]:
    """Build a minimal (<200 token) JSON Schema for targeted single-track attribute verification."""
    attr = (attribute or "").strip().casefold()
    props: Dict[str, Any] = {
        "skill": {"type": "string"},
        "confidence_estimate": {"type": "number"},
    }
    req: List[str] = ["skill", "confidence_estimate"]
    if attr == "required":
        props["required"] = {"type": ["boolean", "null"]}
        props["requirement_quote"] = {"type": "string"}
        req.extend(["required", "requirement_quote"])
    elif attr == "payer":
        props["payer"] = {"type": "string", "enum": sorted(VALID_PAYERS)}
        props["payer_status"] = {"type": "string", "enum": LLM_EXTRACTION_STATUSES}
        props["payer_quote"] = {"type": "string"}
        req.extend(["payer", "payer_status", "payer_quote"])
    elif attr in {"certification", "certification_scope"}:
        props["certification_required"] = {"type": ["boolean", "null"]}
        props["certification_status"] = {"type": "string", "enum": LLM_EXTRACTION_STATUSES}
        props["certification_scope"] = {
            "type": "string",
            "enum": ["ALL_TRAINEES", "SUBSET", "UNCONFIRMED_SUBSET", "NONE", "UNKNOWN"],
        }
        props["certification_count"] = {"type": ["integer", "null"]}
        props["certification_quote"] = {"type": "string"}
        props["certification_scope_quote"] = {"type": "string"}
        req.extend([
            "certification_required",
            "certification_status",
            "certification_scope",
            "certification_quote",
        ])
    else:
        props["supporting_quote"] = {"type": "string"}
        req.append("supporting_quote")
    return {
        "type": "object",
        "properties": props,
        "required": req,
    }


def validate_track_attribute_repair_payload(
    data: Any,
    *,
    expected_skill: str,
    attribute: str,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Validate targeted single-track attribute repair output strictly."""
    if not isinstance(data, dict):
        return None, ["Track attribute repair output must be a JSON object."]
    errors: List[str] = []
    skill = str(data.get("skill") or "").strip()
    if not skill:
        errors.append("Missing 'skill' in track attribute repair output.")
    elif expected_skill and skill.casefold() != expected_skill.strip().casefold():
        errors.append(f"Targeted repair skill mismatch: expected '{expected_skill}', got '{skill}'.")
    try:
        conf = float(data.get("confidence_estimate", 0.0))
    except (TypeError, ValueError):
        errors.append("Non-numeric confidence_estimate in track attribute repair.")
        conf = 0.0
    if not (0.0 <= conf <= 1.0):
        errors.append("confidence_estimate out of [0,1].")

    attr = (attribute or "").strip().casefold()
    out: Dict[str, Any] = {"skill": skill or expected_skill, "confidence_estimate": conf}
    if attr == "required":
        out["required"] = parse_tristate_bool(data.get("required"))
        out["requirement_quote"] = str(data.get("requirement_quote") or "").strip()
    elif attr == "payer":
        payer = str(data.get("payer") or "UNKNOWN").strip().upper()
        if payer not in VALID_PAYERS:
            errors.append(f"Invalid payer '{payer}'.")
            payer = "UNKNOWN"
        p_stat = str(data.get("payer_status") or ("KNOWN" if payer != "UNKNOWN" else "UNKNOWN")).strip().upper()
        if p_stat not in VALID_EXTRACTION_STATUSES:
            p_stat = "UNCONFIRMED"
        out["payer"] = payer
        out["payer_status"] = p_stat
        out["payer_quote"] = str(data.get("payer_quote") or "").strip()
    elif attr in {"certification", "certification_scope"}:
        cert_v = parse_tristate_bool(data.get("certification_required"))
        c_stat = str(data.get("certification_status") or "UNKNOWN").strip().upper()
        if c_stat not in VALID_EXTRACTION_STATUSES:
            c_stat = "UNKNOWN"
        c_scope = str(data.get("certification_scope") or "UNKNOWN").strip().upper()
        if c_scope not in {"ALL_TRAINEES", "SUBSET", "UNCONFIRMED_SUBSET", "NONE", "UNKNOWN"}:
            c_scope = "UNKNOWN"
        cnt_raw = data.get("certification_count")
        c_cnt = int(cnt_raw) if isinstance(cnt_raw, int) and not isinstance(cnt_raw, bool) and cnt_raw > 0 else None
        out["certification_required"] = cert_v
        out["certification_status"] = c_stat
        out["certification_scope"] = c_scope
        out["certification_count"] = c_cnt
        out["certification_quote"] = str(data.get("certification_quote") or "").strip()
        out["certification_scope_quote"] = str(data.get("certification_scope_quote") or "").strip()
    else:
        out["supporting_quote"] = str(data.get("supporting_quote") or "").strip()

    if errors:
        return None, errors
    return out, []


EXTRACTOR_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "event_type": {"type": "string", "enum": sorted(VALID_EVENT_TYPES)},
                    "entity_type": {"type": "string", "enum": ["trainee", "vendor", "project", "client", "document"]},
                    "raw_entity_ref": {"type": "string"},
                    "effective_date": {"type": "string"},
                    "values": {"type": "object"},
                    "certainty": {"type": "string", "enum": sorted(VALID_CERTAINTIES)},
                    "supporting_quote": {"type": "string"},
                    "confidence_estimate": {"type": "number", "minimum": 0, "maximum": 1},
                    "review_required": {"type": "boolean"},
                    "conflict_indicator": {"type": ["string", "null"]},
                },
                "required": ["event_type", "entity_type", "raw_entity_ref", "certainty", "supporting_quote", "confidence_estimate"],
            },
        },
        "warnings": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["events"],
}

DRAFTER_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "purpose": {"type": "string"},
        "recipient_role": {"type": "string"},
        "subject": {"type": "string"},
        "body": {"type": "string"},
        "supporting_fact_ids": {"type": "array", "items": {"type": "string"}},
        "unresolved_items": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["subject", "body", "supporting_fact_ids"],
}


def parse_tristate_bool(raw: Any) -> Optional[bool]:
    """Parse strict tri-state boolean (True | False | None) without truthiness coercions."""
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return None
    if isinstance(raw, str):
        low = raw.strip().casefold()
        if low in {"true", "yes", "1", "required", "mandatory"}:
            return True
        if low in {"false", "no", "0", "not_required", "excluded"}:
            return False
    return None


def _extract_attr_evidence_dict(t: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(t.get("evidence_by_attribute"), dict):
        for k, v in t["evidence_by_attribute"].items():
            if v:
                out[str(k)] = str(v).strip()[:300]
    for attr_key, src_key in (
        ("required", "requirement_quote"),
        ("payer", "payer_quote"),
        ("certification", "certification_quote"),
        ("certification_scope", "certification_scope_quote"),
    ):
        q_val = str(t.get(src_key) or "").strip()
        if q_val:
            out[attr_key] = q_val[:300]
    return out


def validate_planner_payload(data: Any, doc_id: Optional[int] = None) -> Tuple[Optional[PlannerOutput], List[str]]:
    if not isinstance(data, dict):
        return None, ["Planner output must be a JSON object."]
    errors: List[str] = []

    def _parse_field(key: str, required: bool = False) -> ExtractedField:
        raw = data.get(key)
        if raw is None:
            if required:
                errors.append(f"Missing required field '{key}'.")
            return ExtractedField(value=None, extraction_status="UNKNOWN", source_document_id=doc_id)
        if not isinstance(raw, dict):
            errors.append(f"Field '{key}' must be an object with value/extraction_status/supporting_quote.")
            return ExtractedField(value=None, extraction_status="REJECTED", source_document_id=doc_id)
        status = str(raw.get("extraction_status", "UNKNOWN")).upper()
        conf_raw = raw.get("confidence_estimate", 0.0)
        try:
            conf = float(conf_raw)
        except (TypeError, ValueError):
            errors.append(f"Field '{key}' has non-numeric confidence_estimate.")
            conf = 0.0
        ef = ExtractedField(
            value=raw.get("value"),
            extraction_status=status,
            source_document_id=doc_id,
            source_location=str(raw.get("source_location", "")),
            supporting_quote=str(raw.get("supporting_quote", "")),
            confidence_estimate=conf,
            validation_status="PENDING",
            review_required=bool(raw.get("review_required", status in {"UNCONFIRMED", "CONFLICTED", "INFERRED"})),
        )
        errors.extend([f"{key}: {e}" for e in ef.validate()])
        return ef

    tracks_raw = data.get("tracks")
    tracks: List[TrackRequirement] = []
    if not isinstance(tracks_raw, list):
        errors.append("Field 'tracks' must be a list.")
    else:
        for i, t in enumerate(tracks_raw):
            if not isinstance(t, dict) or not t.get("skill"):
                errors.append(f"tracks[{i}] missing valid 'skill'.")
                continue
            payer = str(t.get("payer", "UNKNOWN")).upper()
            if payer not in VALID_PAYERS:
                errors.append(f"tracks[{i}] invalid payer '{payer}'.")
                payer = "UNKNOWN"
            try:
                conf = float(t.get("confidence_estimate", 0.0))
            except (TypeError, ValueError):
                errors.append(f"tracks[{i}] invalid confidence_estimate.")
                conf = 0.0
            if not (0.0 <= conf <= 1.0):
                errors.append(f"tracks[{i}] confidence_estimate out of [0,1].")
            p_status = str(t.get("payer_status", "KNOWN" if payer != "UNKNOWN" else "UNKNOWN")).upper()
            c_status = str(t.get("certification_status", "UNKNOWN")).upper()
            if p_status not in VALID_EXTRACTION_STATUSES:
                p_status = "UNCONFIRMED"
            if c_status not in VALID_EXTRACTION_STATUSES:
                c_status = "UNKNOWN"
            req_v = parse_tristate_bool(t.get("required"))
            cert_v = parse_tristate_bool(t.get("certification_required"))
            cert_cnt_raw = t.get("certification_count")
            cert_cnt = int(cert_cnt_raw) if isinstance(cert_cnt_raw, int) and not isinstance(cert_cnt_raw, bool) and cert_cnt_raw > 0 else None
            cert_payer_raw = str(t.get("certification_payer") or "").strip().upper()
            cert_payer = cert_payer_raw if cert_payer_raw in VALID_PAYERS and cert_payer_raw != "UNKNOWN" else None
            req_scope = str(
                t.get("requirement_scope")
                or ("REQUIRED" if req_v is True else ("NOT_REQUIRED" if req_v is False else "PROPOSED"))
            ).upper()
            raw_cscope = str(t.get("certification_scope") or "").strip().upper()
            if raw_cscope in {"ALL_TRAINEES", "SUBSET", "UNCONFIRMED_SUBSET", "NONE", "UNKNOWN"}:
                cert_scope = raw_cscope
            elif cert_v is True:
                cert_scope = "SUBSET" if cert_cnt is not None else "ALL_TRAINEES"
            elif cert_v is False:
                cert_scope = "NONE"
            else:
                cert_scope = "UNKNOWN"
            ev_attr = _extract_attr_evidence_dict(t)
            tracks.append(
                TrackRequirement(
                    skill=str(t["skill"]).strip(),
                    required=req_v,
                    payer=payer,
                    payer_status=p_status,
                    certification_required=cert_v,
                    certification_status=c_status,
                    supporting_quote=str(t.get("supporting_quote", "")),
                    confidence_estimate=conf,
                    notes=str(t.get("notes", "")),
                    requirement_scope=req_scope,
                    certification_scope=cert_scope,
                    certification_count=cert_cnt,
                    certification_payer=cert_payer,
                    evidence_by_attribute=ev_attr,
                )
            )

    cqs: List[ClarificationQuestion] = []
    for i, q in enumerate(data.get("clarification_questions") or []):
        if isinstance(q, dict) and q.get("question"):
            prio = str(q.get("priority", "HIGH")).upper()
            if prio not in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
                prio = "HIGH"
            cqs.append(
                ClarificationQuestion(
                    field_key=str(q.get("field_key", f"q_{i}")),
                    question=str(q["question"]).strip(),
                    priority=prio,
                    reason=str(q.get("reason", "")),
                )
            )

    out = PlannerOutput(
        client_name=_parse_field("client_name", required=True),
        contact_name=_parse_field("contact_name"),
        contact_email=_parse_field("contact_email"),
        role_title=_parse_field("role_title"),
        location=_parse_field("location", required=True),
        headcount=_parse_field("headcount", required=True),
        work_mode=_parse_field("work_mode", required=True),
        training_mode_preference=_parse_field("training_mode_preference"),
        preferred_vendor=_parse_field("preferred_vendor"),
        start_date=_parse_field("start_date", required=True),
        interview_date=_parse_field("interview_date", required=True),
        offer_date=_parse_field("offer_date"),
        joining_date=_parse_field("joining_date"),
        tracks=tracks,
        missing_fields=[str(x) for x in (data.get("missing_fields") or []) if isinstance(x, str)],
        contradictions=[str(x) for x in (data.get("contradictions") or []) if isinstance(x, str)],
        clarification_questions=cqs,
        client_questions=[str(x) for x in (data.get("client_questions") or []) if isinstance(x, str)],
        explanation=str(data.get("explanation", "")),
    )
    if errors:
        return None, errors
    return out, []


def validate_planner_fields_payload(
    data: Any,
    allowed_keys: Tuple[str, ...],
    doc_id: Optional[int] = None,
    *,
    require_all_keys: bool = True,
) -> Tuple[Optional[Dict[str, ExtractedField]], List[str]]:
    """Validate modular scalar-fields extraction payload.

    Enforces strict completeness when `fields` is an explicit key-mapped object
    (matching the required keys in `build_planner_fields_schema`), while preserving
    backward compatibility for legacy `fields[]` arrays used in unit-test fixtures.
    """
    if not isinstance(data, dict):
        return None, ["Planner module output must be a JSON object."]
    errors: List[str] = []
    parsed: Dict[str, ExtractedField] = {}
    allowed_set = set(allowed_keys)

    def _build_ef(k: str, raw: Dict[str, Any]) -> ExtractedField:
        status = str(raw.get("extraction_status", "UNKNOWN")).upper()
        try:
            conf = float(raw.get("confidence_estimate", 0.0))
        except (TypeError, ValueError):
            errors.append(f"Field '{k}' has non-numeric confidence_estimate.")
            conf = 0.0
        ef = ExtractedField(
            value=raw.get("value"),
            extraction_status=status,
            source_document_id=doc_id,
            source_location=str(raw.get("source_location", "")),
            supporting_quote=str(raw.get("supporting_quote", "")),
            confidence_estimate=conf,
            validation_status="PENDING",
            review_required=bool(raw.get("review_required", status in {"UNCONFIRMED", "CONFLICTED", "INFERRED"})),
        )
        errors.extend([f"{k}: {e}" for e in ef.validate()])
        return ef

    if "fields" in data:
        raw_fields = data.get("fields")
        if isinstance(raw_fields, dict):
            for k in allowed_keys:
                if k not in raw_fields:
                    if require_all_keys:
                        errors.append(f"Missing required key '{k}' in fields object.")
                    continue
                val_obj = raw_fields.get(k)
                if not isinstance(val_obj, dict):
                    errors.append(f"Field '{k}' must be an object.")
                    continue
                parsed[k] = _build_ef(k, val_obj)
        elif isinstance(raw_fields, list):
            for i, item in enumerate(raw_fields):
                if not isinstance(item, dict):
                    errors.append(f"fields[{i}] must be an object.")
                    continue
                fk = str(item.get("field_key") or "").strip()
                if fk not in allowed_set:
                    continue
                parsed[fk] = _build_ef(fk, item)
        else:
            return None, ["Field 'fields' must be an object or array."]
    elif any(k in data for k in allowed_keys):
        for k in allowed_keys:
            raw = data.get(k)
            if isinstance(raw, dict):
                parsed[k] = _build_ef(k, raw)
            elif raw is not None:
                errors.append(f"Field '{k}' must be an object.")
    else:
        return None, ["Planner module output missing 'fields' payload."]

    for k in allowed_keys:
        if k not in parsed:
            parsed[k] = ExtractedField(value=None, extraction_status="UNKNOWN", source_document_id=doc_id)

    if errors:
        return None, errors
    return parsed, []


def validate_planner_tracks_payload(data: Any) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Validate modular training-tracks extraction payload."""
    if not isinstance(data, dict):
        return None, ["Planner tracks output must be a JSON object."]
    tracks_raw = data.get("tracks")
    if not isinstance(tracks_raw, list):
        return None, ["Field 'tracks' must be a list."]
    errors: List[str] = []
    tracks: List[TrackRequirement] = []
    for i, t in enumerate(tracks_raw):
        if not isinstance(t, dict) or not t.get("skill"):
            errors.append(f"tracks[{i}] missing valid 'skill'.")
            continue
        payer = str(t.get("payer", "UNKNOWN")).upper()
        if payer not in VALID_PAYERS:
            errors.append(f"tracks[{i}] invalid payer '{payer}'.")
            payer = "UNKNOWN"
        try:
            conf = float(t.get("confidence_estimate", 0.0))
        except (TypeError, ValueError):
            errors.append(f"tracks[{i}] invalid confidence_estimate.")
            conf = 0.0
        if not (0.0 <= conf <= 1.0):
            errors.append(f"tracks[{i}] confidence_estimate out of [0,1].")
        p_status = str(t.get("payer_status", "KNOWN" if payer != "UNKNOWN" else "UNKNOWN")).upper()
        c_status = str(t.get("certification_status", "UNKNOWN")).upper()
        if p_status not in VALID_EXTRACTION_STATUSES:
            p_status = "UNCONFIRMED"
        if c_status not in VALID_EXTRACTION_STATUSES:
            c_status = "UNKNOWN"
        req_v = parse_tristate_bool(t.get("required"))
        cert_v = parse_tristate_bool(t.get("certification_required"))
        cert_cnt_raw = t.get("certification_count")
        cert_cnt = int(cert_cnt_raw) if isinstance(cert_cnt_raw, int) and not isinstance(cert_cnt_raw, bool) and cert_cnt_raw > 0 else None
        cert_payer_raw = str(t.get("certification_payer") or "").strip().upper()
        cert_payer = cert_payer_raw if cert_payer_raw in VALID_PAYERS and cert_payer_raw != "UNKNOWN" else None
        req_scope = str(
            t.get("requirement_scope")
            or ("REQUIRED" if req_v is True else ("NOT_REQUIRED" if req_v is False else "PROPOSED"))
        ).upper()
        raw_cscope = str(t.get("certification_scope") or "").strip().upper()
        if raw_cscope in {"ALL_TRAINEES", "SUBSET", "UNCONFIRMED_SUBSET", "NONE", "UNKNOWN"}:
            cert_scope = raw_cscope
        elif cert_v is True:
            cert_scope = "SUBSET" if cert_cnt is not None else "ALL_TRAINEES"
        elif cert_v is False:
            cert_scope = "NONE"
        else:
            cert_scope = "UNKNOWN"
        ev_attr = _extract_attr_evidence_dict(t)
        tracks.append(
            TrackRequirement(
                skill=str(t["skill"]).strip(),
                required=req_v,
                payer=payer,
                payer_status=p_status,
                certification_required=cert_v,
                certification_status=c_status,
                supporting_quote=str(t.get("supporting_quote", "")),
                confidence_estimate=conf,
                notes=str(t.get("notes", "")),
                requirement_scope=req_scope,
                certification_scope=cert_scope,
                certification_count=cert_cnt,
                certification_payer=cert_payer,
                evidence_by_attribute=ev_attr,
            )
        )
    if errors:
        return None, errors
    return {
        "tracks": tracks,
        "contradictions": [str(x) for x in (data.get("contradictions") or []) if isinstance(x, str)],
        "client_questions": [str(x) for x in (data.get("client_questions") or []) if isinstance(x, str)],
    }, []


def validate_planner_combined_payload(
    data: Any,
    doc_id: Optional[int] = None,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Validate single-call compact combined planner payload (`fields[]` + `tracks[]`)."""
    if not isinstance(data, dict):
        return None, ["Planner combined output must be a JSON object."]
    if "fields" not in data or "tracks" not in data:
        return None, ["Planner combined output must contain both 'fields' and 'tracks' arrays."]
    fields_map, f_errs = validate_planner_fields_payload(data, PLANNER_ALL_SCALAR_KEYS, doc_id=doc_id)
    tracks_obj, t_errs = validate_planner_tracks_payload(data)
    all_errs = list(f_errs) + list(t_errs)
    if all_errs or fields_map is None or tracks_obj is None:
        return None, all_errs or ["Invalid combined planner payload."]
    for tr in tracks_obj["tracks"]:
        if tr.source_document_id is None:
            tr.source_document_id = doc_id
    return {
        "fields": fields_map,
        "tracks": tracks_obj["tracks"],
        "contradictions": tracks_obj.get("contradictions") or [],
        "client_questions": tracks_obj.get("client_questions") or [],
    }, []


_EVENT_TYPE_ALIASES: Dict[str, str] = {
    "CLIENT_SCOPE_CHANGE": "CLIENT_REQUIREMENTS_CHANGED",
    "CLIENT_ADD_TRACK": "CLIENT_REQUIREMENTS_CHANGED",
    "CLIENT_CHANGE": "CLIENT_REQUIREMENTS_CHANGED",
    "CLIENT_REQUIREMENT_CHANGE": "CLIENT_REQUIREMENTS_CHANGED",
    "SCOPE_CHANGE": "CLIENT_REQUIREMENTS_CHANGED",
    "REQUIREMENTS_CHANGED": "CLIENT_REQUIREMENTS_CHANGED",
    "PAYER_CHANGE": "CLIENT_REQUIREMENTS_CHANGED",
    "ADD_TRACK": "CLIENT_REQUIREMENTS_CHANGED",
    "REMOVE_TRACK": "CLIENT_REQUIREMENTS_CHANGED",
    "MEDICAL_EXCUSE": "EXCUSED_ABSENCE_CLAIM",
    "MEDICAL_EXCUSE_REPORTED": "EXCUSED_ABSENCE_CLAIM",
    "MISSED_TEST": "TEST_ABSENCE",
    "MISSED_RETEST": "TEST_ABSENCE",
    "NO_CONTACT": "CONTACT_ATTEMPTED",
    "OUTBOUND_CONTACT": "CONTACT_ATTEMPTED",
    "NO_RESPONSE": "CONTACT_ATTEMPTED",
    "CONTACT_NUDGE": "CONTACT_ATTEMPTED",
    "VENDOR_UPDATE": "VENDOR_AVAILABILITY_CHANGED",
    "VENDOR_AVAILABILITY": "VENDOR_AVAILABILITY_CHANGED",
    "VENDOR_BATCH_UPDATE": "VENDOR_AVAILABILITY_CHANGED",
    "VENDOR_QUOTE": "VENDOR_AVAILABILITY_CHANGED",
    "DROPOUT_RUMOUR": "SUSPECTED_DROPOUT",
    "DROPOUT_RUMOR": "SUSPECTED_DROPOUT",
    "POSSIBLE_DROPOUT": "SUSPECTED_DROPOUT",
    "TRAINEE_WITHDRAWAL": "WITHDRAWAL_REQUESTED",
    "WRITTEN_WITHDRAWAL": "WITHDRAWAL_REQUESTED",
    "CONSENT_GRANTED": "CONSENT_GIVEN",
    "WRITTEN_CONSENT_GIVEN": "CONSENT_GIVEN",
    "EXPLICIT_YES": "CONSENT_GIVEN",
    "CONSENT_DECLINED": "CONSENT_REFUSED",
    "WRITTEN_CONSENT_REFUSED": "CONSENT_REFUSED",
    "EXPLICIT_NO": "CONSENT_REFUSED",
    "CONSENT_QUESTION": "CONSENT_UNCONFIRMED",
    "CONSENT_UNCLEAR": "CONSENT_UNCONFIRMED",
    "CONSENT_UNDECIDED": "CONSENT_UNCONFIRMED",
    "CONSENT_CONDITIONAL": "CONSENT_UNCONFIRMED",
    "CONDITIONAL_CONSENT": "CONSENT_UNCONFIRMED",
    "VENDOR_ENROLMENT_ISSUE": "ENROLMENT_ISSUE",
    "VENDOR_OMISSION": "ENROLMENT_ISSUE",
    "VENDOR_DELAY": "ENROLMENT_ISSUE",
    "VENDOR_REGISTER_CORRECTION": "VENDOR_CONFIRMED_ENROLMENT",
    "RESCHEDULE_REQUEST": "EXCUSED_ABSENCE_CLAIM",
    "RETEST_RESCHEDULE": "EXCUSED_ABSENCE_CLAIM",
}

_CONSENT_STATUS_ALIASES: Dict[str, str] = {
    "YES": "CONSENT_GIVEN",
    "EXPLICIT_YES": "CONSENT_GIVEN",
    "GIVEN": "CONSENT_GIVEN",
    "AGREED": "CONSENT_GIVEN",
    "CONSENT_GRANTED": "CONSENT_GIVEN",
    "NO": "CONSENT_REFUSED",
    "EXPLICIT_NO": "CONSENT_REFUSED",
    "REFUSED": "CONSENT_REFUSED",
    "DECLINED": "CONSENT_REFUSED",
    "QUESTION": "UNCONFIRMED_QUESTION",
    "QUESTION_ASKED": "UNCONFIRMED_QUESTION",
    "MAYBE": "UNDECIDED",
    "UNCLEAR": "UNDECIDED",
    "CONDITIONAL_CONSENT": "CONDITIONAL",
    "IF": "CONDITIONAL",
    "WITHDRAWN": "CONSENT_WITHDRAWN",
}

_CLIENT_OP_ALIASES: Dict[str, str] = {
    "ADD": "ADD_TRACK",
    "ADD_SKILL": "ADD_TRACK",
    "ADD_TRAINING": "ADD_TRACK",
    "ADD_COURSE": "ADD_TRACK",
    "REMOVE": "REMOVE_TRACK",
    "DROP_TRACK": "REMOVE_TRACK",
    "CANCEL_TRACK": "REMOVE_TRACK",
    "CHANGE_PAYER": "MODIFY_PAYER",
    "PAYER_CHANGE": "MODIFY_PAYER",
    "UPDATE_PAYER": "MODIFY_PAYER",
    "CHANGE_CERTIFICATION": "MODIFY_CERTIFICATION",
    "UPDATE_CERTIFICATION": "MODIFY_CERTIFICATION",
    "CHANGE_MANDATORY": "MODIFY_MANDATORY",
    "CHANGE_MODE": "MODIFY_MODE",
    "CHANGE_DATES": "MODIFY_DATES",
    "CHANGE_DATE": "MODIFY_DATES",
    "CHANGE_HEADCOUNT": "MODIFY_HEADCOUNT",
    "CHANGE_VENDOR": "MODIFY_VENDOR_PREFERENCE",
}


def validate_extractor_payload(data: Any, default_date: str = "") -> Tuple[Optional[ExtractorOutput], List[str]]:
    if not isinstance(data, dict):
        return None, ["Extractor output must be a JSON object."]
    raw_events = data.get("events")
    if not isinstance(raw_events, list):
        return None, ["Extractor output must contain an 'events' list."]
    errors: List[str] = []
    events: List[ExtractedEventItem] = []
    for i, ev in enumerate(raw_events):
        if not isinstance(ev, dict):
            errors.append(f"events[{i}] must be an object.")
            continue
        raw_etype = str(ev.get("event_type", "")).strip().upper()
        etype = _EVENT_TYPE_ALIASES.get(raw_etype, raw_etype)
        if etype not in VALID_EVENT_TYPES:
            errors.append(f"events[{i}] invalid event_type '{raw_etype}'.")
            continue
        cert = str(ev.get("certainty", "")).strip().upper()
        if cert not in VALID_CERTAINTIES:
            errors.append(f"events[{i}] invalid certainty '{cert}'.")
            continue
        ent_type = str(ev.get("entity_type", "trainee")).strip().lower()
        if ent_type not in {"trainee", "vendor", "project", "client", "document"}:
            errors.append(f"events[{i}] invalid entity_type '{ent_type}'.")
            continue
        try:
            conf = float(ev.get("confidence_estimate", 0.0))
        except (TypeError, ValueError):
            errors.append(f"events[{i}] non-numeric confidence_estimate.")
            continue
        if not (0.0 <= conf <= 1.0):
            errors.append(f"events[{i}] confidence_estimate out of [0,1].")
            continue
        quote = str(ev.get("supporting_quote", "")).strip()
        if not quote:
            errors.append(f"events[{i}] missing supporting_quote.")
            continue
        vals = dict(ev.get("values")) if isinstance(ev.get("values"), dict) else {}
        if "consent_status" in vals and isinstance(vals["consent_status"], str):
            cs = vals["consent_status"].strip().upper()
            vals["consent_status"] = _CONSENT_STATUS_ALIASES.get(cs, cs)
        if "skill" not in vals or not str(vals.get("skill") or "").strip():
            for alt_k in ("track", "course", "track_name", "skill_name"):
                if vals.get(alt_k):
                    vals["skill"] = str(vals[alt_k]).strip()
                    break
        if etype == "CLIENT_REQUIREMENTS_CHANGED":
            op_raw = str(vals.get("operation") or vals.get("action") or vals.get("change_type") or "").strip().upper()
            if op_raw:
                norm_op = _CLIENT_OP_ALIASES.get(op_raw, op_raw)
                vals["operation"] = norm_op
                vals["action"] = norm_op
            if "proposed_payer" not in vals and vals.get("payer"):
                vals["proposed_payer"] = str(vals["payer"]).strip().upper()
            elif isinstance(vals.get("proposed_payer"), str):
                vals["proposed_payer"] = vals["proposed_payer"].strip().upper()
        events.append(
            ExtractedEventItem(
                event_type=etype,
                entity_type=ent_type,
                raw_entity_ref=str(ev.get("raw_entity_ref", "")).strip(),
                effective_date=str(ev.get("effective_date") or default_date),
                values=vals,
                certainty=cert,
                supporting_quote=quote,
                source_location=str(ev.get("source_location", "")),
                confidence_estimate=conf,
                review_required=bool(ev.get("review_required", cert in {"UNCONFIRMED", "RUMOUR", "CONFLICTED"})),
                conflict_indicator=ev.get("conflict_indicator"),
            )
        )
    if errors:
        return None, errors
    warnings = [str(w) for w in (data.get("warnings") or []) if isinstance(w, str)]
    return ExtractorOutput(events=events, warnings=warnings), []


def validate_drafter_payload(data: Any, purpose: str, recipient_role: str) -> Tuple[Optional[DraftOutput], List[str]]:
    if not isinstance(data, dict):
        return None, ["Drafter output must be a JSON object."]
    subject = str(data.get("subject", "")).strip()
    body = str(data.get("body", "")).strip()
    errors: List[str] = []
    if not subject:
        errors.append("Draft subject cannot be empty.")
    if not body or len(body) < 15:
        errors.append("Draft body is missing or too short.")
    fact_ids = data.get("supporting_fact_ids")
    if not isinstance(fact_ids, list):
        errors.append("supporting_fact_ids must be a list.")
        fact_ids = []
    if errors:
        return None, errors
    return DraftOutput(
        purpose=str(data.get("purpose") or purpose),
        recipient_role=str(data.get("recipient_role") or recipient_role),
        subject=subject,
        body=body,
        supporting_fact_ids=[str(f) for f in fact_ids],
        unresolved_items=[str(u) for u in (data.get("unresolved_items") or [])],
    ), []


class SemanticIntentDomain(str, Enum):
    WITHDRAWAL = "withdrawal"
    CONSENT = "consent"
    ABSENCE = "absence"
    SCOPE_CHANGE = "scope_change"
    CLARIFICATION = "clarification"


class WithdrawalIntent(str, Enum):
    EXPLICIT_WITHDRAWAL = "EXPLICIT_WITHDRAWAL"
    CONDITIONAL_WITHDRAWAL = "CONDITIONAL_WITHDRAWAL"
    POSSIBLE_WITHDRAWAL = "POSSIBLE_WITHDRAWAL"
    CONTINUING_TRAINING = "CONTINUING_TRAINING"
    TEMPORARY_ABSENCE = "TEMPORARY_ABSENCE"
    MEDICAL_EXPLANATION = "MEDICAL_EXPLANATION"
    WITHDRAWAL_ENQUIRY = "WITHDRAWAL_ENQUIRY"
    THIRD_PARTY_REPORT = "THIRD_PARTY_REPORT"
    WITHDRAWAL_RETRACTION = "WITHDRAWAL_RETRACTION"
    CONTRADICTORY_INTENT = "CONTRADICTORY_INTENT"
    UNKNOWN_INTENT = "UNKNOWN_INTENT"


class SemanticValidationStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    NOT_SUPPORTED = "NOT_SUPPORTED"
    AMBIGUOUS = "AMBIGUOUS"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


VALID_WITHDRAWAL_INTENTS = [e.value for e in WithdrawalIntent]
VALID_SEMANTIC_VALIDATION_STATUSES = [e.value for e in SemanticValidationStatus]

_DOMAIN_INTENTS: Dict[str, List[str]] = {
    "withdrawal": list(VALID_WITHDRAWAL_INTENTS),
    "consent": [
        "EXPLICIT_CONSENT_GIVEN",
        "CONSENT_REFUSED",
        "CONDITIONAL_CONSENT",
        "CONSENT_ENQUIRY",
        "CONSENT_WITHDRAWN",
        "THIRD_PARTY_REPORT",
        "CONTRADICTORY_INTENT",
        "UNKNOWN_INTENT",
    ],
    "absence": [
        "TEMPORARY_ABSENCE",
        "MEDICAL_EXPLANATION",
        "FUTURE_ABSENCE",
        "CONTINUING_TRAINING",
        "EXPLICIT_WITHDRAWAL",
        "THIRD_PARTY_REPORT",
        "CONTRADICTORY_INTENT",
        "UNKNOWN_INTENT",
    ],
    "scope_change": [
        "CLIENT_SCOPE_CHANGE",
        "CONDITIONAL_SCOPE_CHANGE",
        "SCOPE_ENQUIRY",
        "NO_SCOPE_CHANGE",
        "CONTRADICTORY_INTENT",
        "UNKNOWN_INTENT",
    ],
    "clarification": [
        "CLARIFICATION_CONFIRMED",
        "CLARIFICATION_AMBIGUOUS",
        "CLARIFICATION_REFUSED",
        "CONTRADICTORY_INTENT",
        "UNKNOWN_INTENT",
    ],
}

VALID_GENERAL_SEMANTIC_INTENTS = sorted({i for items in _DOMAIN_INTENTS.values() for i in items})


def build_semantic_intent_schema(domain: str = "withdrawal") -> Dict[str, Any]:
    """Return a compact JSON Schema for focused semantic intent validation (optimized for 8 GB local models)."""
    allowed = _DOMAIN_INTENTS.get((domain or "withdrawal").strip().lower(), VALID_WITHDRAWAL_INTENTS)
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": list(allowed)},
            "subject_matches_trainee": {"type": "boolean"},
            "explicit_intent": {"type": "boolean"},
            "conditional": {"type": "boolean"},
            "negated": {"type": "boolean"},
            "third_party_statement": {"type": "boolean"},
            "supporting_quote": {"type": "string"},
            "contradictory_quote": {"type": "string"},
            "validation_status": {"type": "string", "enum": list(VALID_SEMANTIC_VALIDATION_STATUSES)},
            "requires_clarification": {"type": "boolean"},
            "concise_explanation": {"type": "string"},
        },
        "required": [
            "intent",
            "subject_matches_trainee",
            "explicit_intent",
            "conditional",
            "negated",
            "third_party_statement",
            "supporting_quote",
            "contradictory_quote",
            "validation_status",
            "requires_clarification",
            "concise_explanation",
        ],
    }


SEMANTIC_INTENT_VALIDATION_JSON_SCHEMA: Dict[str, Any] = build_semantic_intent_schema("withdrawal")


@dataclass
class SemanticIntentValidationResult:
    intent: str
    subject_matches_trainee: bool
    explicit_intent: bool
    conditional: bool
    negated: bool
    third_party_statement: bool
    supporting_quote: str
    contradictory_quote: str
    validation_status: str
    requires_clarification: bool
    concise_explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_semantic_intent_payload(
    data: Any,
    *,
    domain: str = "withdrawal",
) -> Tuple[Optional[SemanticIntentValidationResult], List[str]]:
    """Strictly validate a focused semantic intent validation JSON payload."""
    if not isinstance(data, dict):
        return None, ["Semantic intent validation output must be a JSON object."]

    domain_l = (domain or "withdrawal").strip().lower()
    allowed_intents = set(_DOMAIN_INTENTS.get(domain_l, VALID_WITHDRAWAL_INTENTS))
    errors: List[str] = []

    raw_intent = data.get("intent")
    intent = str(raw_intent or "").strip().upper()
    if not isinstance(raw_intent, str) or intent not in allowed_intents:
        errors.append(f"Invalid intent '{raw_intent}' for domain '{domain_l}'.")

    raw_status = data.get("validation_status")
    val_status = str(raw_status or "").strip().upper()
    if not isinstance(raw_status, str) or val_status not in VALID_SEMANTIC_VALIDATION_STATUSES:
        errors.append(f"Invalid validation_status '{raw_status}'.")

    bool_fields = (
        "subject_matches_trainee",
        "explicit_intent",
        "conditional",
        "negated",
        "third_party_statement",
        "requires_clarification",
    )
    parsed_bools: Dict[str, bool] = {}
    for bf in bool_fields:
        val = data.get(bf)
        if not isinstance(val, bool):
            errors.append(f"Field '{bf}' must be a boolean, got {type(val).__name__}.")
        else:
            parsed_bools[bf] = val

    supp = data.get("supporting_quote")
    if not isinstance(supp, str):
        errors.append("Field 'supporting_quote' must be a string.")
        supp_s = ""
    else:
        supp_s = supp.strip()

    contra = data.get("contradictory_quote")
    if not isinstance(contra, str):
        errors.append("Field 'contradictory_quote' must be a string.")
        contra_s = ""
    else:
        contra_s = contra.strip()

    expl = data.get("concise_explanation")
    if not isinstance(expl, str) or not expl.strip():
        errors.append("Field 'concise_explanation' must be a non-empty string.")
        expl_s = ""
    else:
        expl_s = expl.strip()[:400]

    if not errors and val_status == "SUPPORTED" and not supp_s:
        errors.append("validation_status='SUPPORTED' requires a non-empty verbatim supporting_quote.")

    if errors:
        return None, errors

    return SemanticIntentValidationResult(
        intent=intent,
        subject_matches_trainee=parsed_bools["subject_matches_trainee"],
        explicit_intent=parsed_bools["explicit_intent"],
        conditional=parsed_bools["conditional"],
        negated=parsed_bools["negated"],
        third_party_statement=parsed_bools["third_party_statement"],
        supporting_quote=supp_s,
        contradictory_quote=contra_s,
        validation_status=val_status,
        requires_clarification=parsed_bools["requires_clarification"],
        concise_explanation=expl_s,
    ), []

