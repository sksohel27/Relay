# Business Rules Specification (Policy `v1.0.0-abc-default`)

All authoritative business rules below are implemented as pure, deterministic Python functions in `relay/rules.py` and `relay/states.py`. The LLM never executes, overrides, or bypasses these rules.

| Rule ID | Policy Source | Deterministic Condition | Default Value | When Unmet |
| --- | --- | --- | --- | --- |
| `PR-01` | `payer_rules.md` #1 | Every required training track has **exactly one** valid payer (`ABC`, `CLIENT`, or `TRAINEE`). | `1` payer | `FAILED` / `UNKNOWN` — blocks plan activation |
| `PR-02A` | `payer_rules.md` #2 | If `payer == TRAINEE`, fee per trainee `<= ₹3,000` (`300000` paise). | `₹3,000` | `FAILED` — vendor ineligible for trainee-paid |
| `PR-02B` | `payer_rules.md` #2 | If `payer == TRAINEE`, valid **written consent** (`email` or `WhatsApp`) is required before enrolment. | `CONSENT_GIVEN` | `FAILED` / `BLOCKED` — cannot enrol trainee |
| `PR-03` | `payer_rules.md` #3 | `Business` skill payer defaults to `ABC` unless client contract explicitly specifies otherwise. | `ABC` | Warning / clarification if unspecified override |
| `PR-04` | `payer_rules.md` #4 | Certification fee payer equals the corresponding training track payer. | Same payer | `FAILED` if mismatched |
| `PR-05` | `payer_rules.md` #5 | If aggregate **ABC** training spend on a single project `> ₹60,000`, **Account Lead** approval is mandatory before plan/change goes live. | `₹60,000` | `AWAITING_APPROVAL` (requires `ACCOUNT_LEAD` role) |
| `PR-06A` | `payer_rules.md` #6 | Training fee is charged at **confirmed enrolment** (never on draft plan). | Full fee | Enforced in `ledger.py` |
| `PR-06B` | `payer_rules.md` #6 | **No refund** when an enrolled trainee drops out. | `0%` refund | Enforced in `ledger.py` |
| `PR-06C` | `payer_rules.md` #6 | Certification fee is charged **only** when the trainee sits the exam (`sat_exam == True`). | On exam sit | Enforced in `ledger.py` |
| `PR-07` | `payer_rules.md` #7 | First retest is **free** (`₹0`); a **second retest is not allowed**. | Max `1` retest | Blocks 2nd retest (excused missed retest -> review) |
| `TR-01` | `how_we_run_projects.md` | Minimum attendance of **80%** of sessions held to sit the training test. | `80.0%` | `INELIGIBLE` (or `UNKNOWN` if denominator/conflict unresolved) |
| `TR-02` | `how_we_run_projects.md` | Passing score is **60 out of 100** (valid range `0..100`). | `60` | `FAIL` (`INVALID` if `<0` or `>100`) |
| `TR-03` | `how_we_run_projects.md` | One free retest within **7 days** of original test if failed or missed with valid reason. | `7` days | Rejects outside window unless authorized exception |
| `TR-04` | `how_we_run_projects.md` | Certification exam requires **passing** that training's test first. | Test `PASS` | Blocks certification eligibility |
| `TR-05` | `how_we_run_projects.md` | `READY_FOR_INTERVIEW` requires **all** required tracks complete AND **all** required certifications passed. | All tracks | Transition rejected by `states.py` |
| `DR-01` | `how_we_run_projects.md` | Dropout only on (a) written withdrawal OR (b) no contact for **3 consecutive working days** after **≥ 2 nudges**. Hearsay never qualifies. | `3` wd, `2` nudges | Raises candidate alert; never auto-drops |
| `DR-02` | `how_we_run_projects.md` | **Coordinator confirmation** required for every dropout. | Human gate | Enforced in `approvals.py` |
| `CM-01` | `how_we_run_projects.md` | **Coordinator approval** required for every outgoing message before dispatch. | Human gate | Enforced in `communication_service.py` |
| `CM-02` | `how_we_run_projects.md` | Daily client status due by **18:00 IST** on each training day. | `18:00` | Draft auto-generated per daily run |
| `PV-01` | `how_we_run_projects.md` | Never edit an approved live plan in place; client changes create a **new plan version**. | Immutable | Enforced in `versioning.py` |
| `VA-01` | Scenario B | Vendor must teach the required skill, offer certification if required, have sufficient available capacity, non-overlapping schedule, and finish before interview date. | Hard checks | Enforced in `vendor_optimizer.py` & `schedule_checker.py` |
