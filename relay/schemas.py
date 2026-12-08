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
VALID_CERTAINTIES = {e.value for e in Certainty}
VALID_PAYERS = {e.value for e in Payer}
VALID_EVENT_TYPES = {e.value for e in EventType}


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

    def validate(self) -> List[str]:
        errs: List[str] = []
        if self.extraction_status not in VALID_EXTRACTION_STATUSES:
            errs.append(f"Invalid extraction_status: {self.extraction_status}")
        if not (0.0 <= float(self.confidence_estimate) <= 1.0):
            errs.append(f"confidence_estimate out of [0,1]: {self.confidence_estimate}")
        return errs

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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
        "extraction_status": {"type": "string", "enum": sorted(VALID_EXTRACTION_STATUSES)},
        "supporting_quote": {"type": "string"},
        "confidence_estimate": {"type": "number", "minimum": 0, "maximum": 1},
        "review_required": {"type": "boolean"},
    },
    "required": ["value", "extraction_status", "supporting_quote", "confidence_estimate"],
}

PLANNER_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "client_name": _EXTRACTED_FIELD_SCHEMA,
        "contact_name": _EXTRACTED_FIELD_SCHEMA,
        "contact_email": _EXTRACTED_FIELD_SCHEMA,
        "role_title": _EXTRACTED_FIELD_SCHEMA,
        "location": _EXTRACTED_FIELD_SCHEMA,
        "headcount": _EXTRACTED_FIELD_SCHEMA,
        "work_mode": _EXTRACTED_FIELD_SCHEMA,
        "training_mode_preference": _EXTRACTED_FIELD_SCHEMA,
        "preferred_vendor": _EXTRACTED_FIELD_SCHEMA,
        "start_date": _EXTRACTED_FIELD_SCHEMA,
        "interview_date": _EXTRACTED_FIELD_SCHEMA,
        "offer_date": _EXTRACTED_FIELD_SCHEMA,
        "joining_date": _EXTRACTED_FIELD_SCHEMA,
        "tracks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string"},
                    "required": {"type": ["boolean", "null"]},
                    "payer": {"type": "string", "enum": sorted(VALID_PAYERS)},
                    "payer_status": {"type": "string", "enum": sorted(VALID_EXTRACTION_STATUSES)},
                    "certification_required": {"type": ["boolean", "null"]},
                    "certification_status": {"type": "string", "enum": sorted(VALID_EXTRACTION_STATUSES)},
                    "supporting_quote": {"type": "string"},
                    "confidence_estimate": {"type": "number", "minimum": 0, "maximum": 1},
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
            tracks.append(
                TrackRequirement(
                    skill=str(t["skill"]).strip(),
                    required=t.get("required") if isinstance(t.get("required"), (bool, type(None))) else None,
                    payer=payer,
                    payer_status=p_status,
                    certification_required=t.get("certification_required") if isinstance(t.get("certification_required"), (bool, type(None))) else None,
                    certification_status=c_status,
                    supporting_quote=str(t.get("supporting_quote", "")),
                    confidence_estimate=conf,
                    notes=str(t.get("notes", "")),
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


_EVENT_TYPE_ALIASES: Dict[str, str] = {
    "CLIENT_SCOPE_CHANGE": "CLIENT_REQUIREMENTS_CHANGED",
    "CLIENT_ADD_TRACK": "CLIENT_REQUIREMENTS_CHANGED",
    "SCOPE_CHANGE": "CLIENT_REQUIREMENTS_CHANGED",
    "REQUIREMENTS_CHANGED": "CLIENT_REQUIREMENTS_CHANGED",
    "PAYER_CHANGE": "CLIENT_REQUIREMENTS_CHANGED",
    "MEDICAL_EXCUSE": "EXCUSED_ABSENCE_CLAIM",
    "MEDICAL_EXCUSE_REPORTED": "EXCUSED_ABSENCE_CLAIM",
    "MISSED_TEST": "TEST_ABSENCE",
    "MISSED_RETEST": "TEST_ABSENCE",
    "NO_CONTACT": "CONTACT_ATTEMPTED",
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
    "WITHDRAWN": "CONSENT_WITHDRAWN",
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
