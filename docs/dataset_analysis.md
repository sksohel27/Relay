# Dataset Analysis — Scenario B Sample Data Pack (Relay)

Audit Date: 2026-12-07
Source Directory: `public/assets/aistudio/` (34 files total; 2 assessment PDFs, 1 README, 2 client briefs, 4 reference files, 1 trainee roster, 24 daily update files across 5 simulated training days: 2026-11-16 through 2026-11-20). All original files remain strictly unmodified.

## 1. File Inventory, Encodings & Line Endings

| Category | Logical File | Stored Artifact | Bytes | Line Endings | SHA-256 (prefix) |
| --- | --- | --- | ---: | --- | --- |
| Guide | Assessment Guide | `Junior_Agentic_Developer_-_Assessment_Guide_640b4f98.pdf` | 243,217 | binary | — |
| Guide | Scenario B Brief | `Assessment_Scenario_B_afb1a01e.pdf` | 229,943 | binary | — |
| Guide | Pack README | `README_81c781e5.md` | 1,920 | LF | `81c781e5c83e` |
| Brief | Brief A (Northstar) | `brief_A_northstar_f07686e9.txt` | 1,026 | LF | `f07686e9a280` |
| Brief | Brief B (Lumen) | `brief_B_lumen_2a6afb16.txt` | 492 | LF | `2a6afb16931d` |
| Reference | Vendors | `vendors_3f533d5a.csv` | 865 | CRLF | `3f533d5a2d79` |
| Reference | Vendor Batches | `vendor_batches_21d64297.csv` | 857 | CRLF | `21d64297f217` |
| Reference | Payer Rules | `payer_rules_24a55c30.md` | 863 | LF | `24a55c3078f2` |
| Reference | Ops Handbook | `how_we_run_projects_46d44b70.md` | 1,671 | LF | `46d44b70493f` |
| Roster | NL-01 Roster (20) | `trainees_NL01_99a913b8.csv` | 1,702 | CRLF | `99a913b8bf35` |
| Day 1 (Mon 16 Nov) | SkillCraft Att. | `skillcraft_attendance_2026-11-16_42f1ff6f.csv` | 516 | CRLF | `42f1ff6fd52a` |
| Day 1 (Mon 16 Nov) | BizTalk Att. | `biztalk_attendance_2026-11-16_0c99e738.csv` | 585 | CRLF | `0c99e738fd9a` |
| Day 1 (Mon 16 Nov) | Coord Notes | `coordinator_notes_328853e1.txt` | 182 | LF | `328853e10128` |
| Day 2 (Tue 17 Nov) | SkillCraft Att. | `skillcraft_attendance_2026-11-17_8a9395a6.csv` | 571 | CRLF | `8a9395a66b7a` |
| Day 2 (Tue 17 Nov) | BizTalk Att. | `biztalk_attendance_2026-11-17_e8a3047a.csv` | 585 | CRLF | `e8a3047aa592` |
| Day 2 (Tue 17 Nov) | Trainee Email (Nikhil) | `email_from_trainee_74614be1.txt` | 342 | LF | `74614be1bb3a` |
| Day 2 (Tue 17 Nov) | Coord Notes | `coordinator_notes_447f617d.txt` | 186 | LF | `447f617dccc4` |
| Day 3 (Wed 18 Nov) | SkillCraft Att. | `skillcraft_attendance_2026-11-18_751177fe.csv` | 544 | CRLF | `751177fe22d1` |
| Day 3 (Wed 18 Nov) | BizTalk Att. | `biztalk_attendance_2026-11-18_9b147aa7.csv` | 585 | CRLF | `9b147aa73b03` |
| Day 3 (Wed 18 Nov) | BizTalk Test | `biztalk_test_results_2026-11-18_97fa12bb.csv` | 937 | CRLF | `97fa12bba6a9` |
| Day 3 (Wed 18 Nov) | Client Email (Logic) | `email_from_client_aecf2a40.txt` | 512 | LF | `aecf2a4040b0` |
| Day 3 (Wed 18 Nov) | Coord Notes | `coordinator_notes_328b68a1.txt` | 234 | LF | `328b68a152cc` |
| Day 4 (Thu 19 Nov) | SkillCraft Resend | `skillcraft_attendance_2026-11-18_RESEND_751177fe.csv` | 544 | CRLF | `751177fe22d1` |
| Day 4 (Thu 19 Nov) | SkillCraft Att. | `skillcraft_attendance_2026-11-19_751177fe.csv` | 544 | CRLF | `751177fe22d1` |
| Day 4 (Thu 19 Nov) | Email SkillCraft | `email_from_vendor_skillcraft_f8231f51.txt` | 425 | LF | `f8231f51a360` |
| Day 4 (Thu 19 Nov) | Email LogicLeap | `email_from_vendor_logicleap_19ffc9e6.txt` | 386 | LF | `19ffc9e692bb` |
| Day 4 (Thu 19 Nov) | Email CodeNest | `email_from_vendor_codenest_aad14435.txt` | 338 | LF | `aad144357a91` |
| Day 4 (Thu 19 Nov) | WhatsApp Consent | `whatsapp_replies_logic_fee_6a1b4df6.txt` | 617 | LF | `6a1b4df6b678` |
| Day 4 (Thu 19 Nov) | Coord Notes | `coordinator_notes_28dfb7fb.txt` | 170 | LF | `28dfb7fb7898` |
| Day 5 (Fri 20 Nov) | SkillCraft Att. | `skillcraft_attendance_2026-11-20_751177fe.csv` | 544 | CRLF | `751177fe22d1` |
| Day 5 (Fri 20 Nov) | SkillCraft Test | `skillcraft_test_results_2026-11-20_71536c14.csv` | 710 | CRLF | `71536c14e061` |
| Day 5 (Fri 20 Nov) | BizTalk Retest | `biztalk_retest_results_2026-11-20_c1d522cc.csv` | 130 | CRLF | `c1d522cc703a` |
| Day 5 (Fri 20 Nov) | Trainee Email (Riya) | `email_from_trainee_f905fb30.txt` | 297 | LF | `f905fb30bb62` |
| Day 5 (Fri 20 Nov) | Coord Notes | `coordinator_notes_43291fb9.txt` | 280 | LF | `43291fb967ca` |

## 2. Observed Data-Quality Issues (Verified Against Source Files)

| ID | Source File & Location | Observed Problem | Business Impact | Severity | Generic Handling Strategy | Human Review? | Test Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DQ-01 | `trainees_NL01.csv` rows 2 & 11 | Near-identical trainee names: `T02 Riya Sharma` vs `T11 Riya Sarma` (Levenshtein distance = 1). | Incorrect matching would corrupt attendance, test scores, or drop the wrong person. | Critical | Multi-tier identity resolver requiring candidate score margin; never auto-merge distinct IDs; bare first name triggers ambiguity review. | Yes when ambiguous | `test_similar_names_not_merged`, `test_ambiguous_first_name` |
| DQ-02 | `biztalk_attendance_*.csv` rows 2 & 11 | Both T02 and T11 display identical abbreviated name `Riya S.`, distinguished only by `abc_trainee_id`. | Matching by name alone collides. | High | Priority tier 1: exact project-scoped trainee ID overrides abbreviated display name; verify ID-vs-name plausibility. | Only if ID conflicts | `test_exact_id_disambiguates_initials` |
| DQ-03 | `skillcraft_attendance_*.csv` rows 7, 9, 10, 14/15 | No `abc_trainee_id` column; abbreviations & spelling variants: `Mohd Arif` (T07), `Debashis Mondal` (T09), `Kavya I.` (T10), `Lakshmi N` (T15). | Naive exact matching drops valid attendance rows. | High | Token normalization, abbreviation expansion (`mohd`->`mohammed`), initial-surname matching, Jaro-Winkler + edit-distance margin check, approved vendor alias storage. | When margin below threshold | `test_abbreviated_names`, `test_spelling_variants` |
| DQ-04 | `skillcraft_attendance_2026-11-16.csv` (19 rows) + `coordinator_notes_328853e1.txt` line 3 | Only 19 of 20 enrolled trainees appear; `T12 Nikhil Prasad` is missing because vendor omitted him and sent him back. | Treating missing row as `ABSENT` unfairly penalizes attendance and hides vendor error. | High | Reconcile attendance against active enrolled roster; classify absent rows as `MISSING_FROM_REGISTER` (not `ABSENT`), open vendor escalation alert & review item. | Yes | `test_missing_attendance_row_not_absent` |
| DQ-05 | `skillcraft_attendance_2026-11-17.csv` rows 15–16 (21 rows) | Duplicate conflicting entries for `T15 Lakshmi Nair`: row 15 `Lakshmi N = P`, row 16 `Lakshmi Nair = A`. | Latest-row-wins would mark Lakshmi absent despite present entry (and afternoon BizTalk `Y`). | High | Detect intra-file duplicate resolved trainee IDs; if statuses disagree, store both observations and mark accepted record `CONFLICTED`. | Yes | `test_conflicting_attendance_rows` |
| DQ-06 | `skillcraft_attendance_2026-11-18/18_RESEND/19/20.csv` | **CRITICAL FINDING:** All 4 files share the exact same SHA-256 (`751177fe22d1...`) because SkillCraft omits the `date` column and statuses are unchanged across Wed–Fri. | Naive `(project_id, sha256)` deduplication would wrongly drop Thu 19 and Fri 20 attendance! | Critical | Scope semantic duplicate detection by `(project_id, sha256, effective_date, batch_code)`. Reject `18_RESEND` as duplicate of `2026-11-18`, while processing `2026-11-19` and `2026-11-20` with an identical-hash provenance note. | Informational note | `test_renamed_duplicate_resend`, `test_identical_hash_distinct_dates` |
| DQ-07 | All CSV files vs TXT/MD files | CSVs use Windows `CRLF` (`\r\n`); TXT/MD use Unix `LF` (`\n`). Schema headers differ across vendors (`status` P/A vs `present` Y/N; `marks` vs `score_out_of_100`). | Hard-coded parsers fail on alternate vendor schemas or trailing `\r`. | Medium | `newline=""` streaming CSV reader with configurable header-alias and status-code mappings. | On unknown schema | `test_column_order_and_header_aliases` |
| DQ-08 | `biztalk_test_results_2026-11-18.csv` vs `skillcraft_test_results_2026-11-20.csv` | Different assessment absence markers: `AB` (BizTalk) vs `ABSENT` (SkillCraft). | Non-numeric strings crash naive float parsers or coerce to score `0`. | Medium | Configurable absence token set (`AB`, `ABSENT`, `ABS`, `NA`, `DNS`) recorded explicitly as `TEST_ABSENCE`, distinct from score `0`. | No | `test_assessment_absence_markers` |
| DQ-09 | `skillcraft_test_results_2026-11-20.csv` (19 rows) | `T02 Riya Sharma` omitted from Computer test sheet (she emailed written withdrawal at 10:15 IST same day). | Missing test row must not fabricate score `0` or auto-pass. | Medium | Record missing test result as `UNREPORTED` reconciled against open withdrawal event. | Yes (confirm drop) | `test_missing_test_row_with_withdrawal` |
| DQ-10 | `coordinator_notes_328b68a1.txt` line 2 (`Wed 18 Nov`) | Hearsay rumour + ambiguous name: `"Riya dropped? confirm. (heard from the girls in the batch)"`. | Auto-dropping violates handbook rule & risks dropping T11. | Critical | Modality extraction flags `RUMOUR` / `UNCONFIRMED`; open review item without modifying lifecycle state. | Yes | `test_hearsay_rumour_does_not_drop` |
| DQ-11 | `coordinator_notes_328b68a1.txt` line 3 (`Wed 18 Nov`) | Hypothetical future absence: `"Rahul not well, may skip tomorrow."` | Incrementing absence count on a "may" corrupts eligibility. | High | Modality extraction classifies `POSSIBLE_ABSENCE` (hypothetical/future); actual absence counter remains unchanged. | No (informational alert) | `test_possible_future_absence` |
| DQ-12 | `whatsapp_replies_logic_fee_6a1b4df6.txt` | Mixed consent responses: 6 explicit YES, 1 explicit NO (`Karan Malhotra`), 1 question (`Mohammed Arif`), 1 undecided (`Vivek Tiwari`), rest non-respondents. | Treating question or non-reply as consent violates Payer Rule 2; treating non-reply as refusal misstates state. | Critical | Explicit consent states: `CONSENT_GIVEN`, `CONSENT_REFUSED`, `UNCONFIRMED_QUESTION`, `UNDECIDED`, `PENDING`. Only `CONSENT_GIVEN` authorizes trainee-paid enrolment. | Yes for ambiguous replies | `test_whatsapp_consent_states` |
| DQ-13 | `email_from_client_aecf2a40.txt` (`Wed 18 Nov`) | Client requests adding Logic training mid-project, trainee-paid, keeping interview date `2026-11-30`. Conflicts with V2 fee (`₹3,500 > ₹3,000`), V2 capacity (12 < 18–20), and missing trainee consents for V4 (`₹3,000`). | Auto-editing live plan v1 or enrolling trainees violates Rules 1, 2, and versioning policy. | Critical | Create immutable proposed Plan `v2` (`BLOCKED`/`AWAITING_APPROVAL`), keep `v1` active, expose vendor/payer alternatives & incremental cost impact. | Yes | `test_mid_project_plan_change` |
| DQ-14 | `brief_B_lumen_2a6afb16.txt` | Incomplete/vague brief: `"around 15"` headcount, `"early Jan"` start, `"Some of them may need certification"`, `"Cost we can discuss"`, missing work/training mode, no interview deadline, night-shift question. | Guessing exact headcount/dates/payer causes invalid commitments. | High | Preserve approximate values with `UNCONFIRMED` status; block plan activation in `NEEDS_CLARIFICATION`; generate targeted clarification questions. | Yes | `test_vague_brief_clarification` |
| DQ-15 | `vendors.csv` `certification_fee_inr` | Blank cells when `certification_offered = no`. | Naive integer parsing raises `ValueError`. | Low | Nullable integer minor-unit column; treat blank as `None` (`N/A`), never `₹0` offered certification. | No | `test_vendor_csv_parsing` |
| DQ-16 | `vendor_batches.csv` row 1 `notes` | Certification exam date (`Wed 2026-11-25`) embedded in free-text `notes` column rather than structured column. | Schedule validator would miss exam date without structured extraction. | Medium | Parse ISO/human dates from batch `notes` into `cert_exam_date` column with provenance. | No | `test_batch_cert_exam_date_extraction` |
| DQ-17 | `biztalk_retest_results_2026-11-20.csv` + `coordinator_notes_43291fb9.txt` | `T17 Zoya Rahman` failed Business test (`59`), then missed retest (`AB`) citing doctor's appointment with slip. | Policy ambiguity: Rule 7 bars a 2nd retest, handbook allows 1 free retest for failed or validly missed test. | High | Quarantine as `POLICY_AMBIGUITY` human review item rather than auto-marking `NOT_CLEARED`. | Yes | `test_missed_retest_policy_ambiguity` |
| DQ-18 | `email_from_trainee_74614be1.txt` + `email_from_vendor_skillcraft_f8231f51.txt` | `T12 Nikhil Prasad` delayed enrolment (added Tuesday `2026-11-17`). | Attendance denominator ambiguity: 4/4 (100%) vs 4/5 (80%). Both satisfy ≥80%, though policy must clarify vendor-caused missed sessions. | Medium | Store both raw sessions held (`5`) and effective enrolled sessions (`4`), flag discrepancy for coordinator review. | Yes | `test_late_enrolment_attendance` |

## 3. Hypothetical / Unobserved Edge Cases (Not in Sample Pack, Covered by Tests)

- Scanned, mixed, rotated, corrupted, encrypted, and oversized PDFs (sample pack contains no update PDFs; tested via synthetic PDF suite).
- Prompt injection payloads embedded in emails, notes, or OCR text.
- Out-of-order day ingestion (e.g., Day 4 uploaded before Day 3) and late-arriving corrections affecting prior approved states.
- Invalid numeric scores (`< 0`, `> 100`), negative vendor fees, non-existent trainee IDs, and ID-vs-name contradictions.
- Retests scheduled `> 7` calendar days after original test date.
- Concurrent capacity reservations across multiple active projects sharing one vendor batch.
- Exact threshold boundaries: attendance = `80.0%` vs `79.9%`, score = `60` vs `59`, trainee fee = `₹3,000` vs `₹3,001`, ABC spend = `₹60,000` vs `₹60,001`.
- Multi-batch split allocation across two vendors/batches when one batch lacks seats.

## 4. Missing or Ambiguous Policies Identified

1. **Missed Retest with Medical Excuse (`T17 Zoya Rahman`)**: Does a missed first retest with a doctor's slip count as the single allowed retest (leading to `NOT_CLEARED`), or may it be rescheduled as an excused first retest? **Resolution**: Configurable policy flag (`excused_retest_reschedule: "review_required"` by default) routed to human review.
2. **Vendor-Caused Missed Session Denominator (`T12 Nikhil Prasad`)**: Should a session where the trainee arrived but was turned away by vendor error count in the attendance denominator? **Resolution**: Track both `sessions_held` and `sessions_enrolled`; default calculation excludes verified vendor-error exclusions only after human review.
3. **Working-Day Calendar & Dropout Rule (b)**: Handbook states "3 working days in a row after at least two nudges." Ambiguity on whether the 3 working days are counted strictly *after* the 2nd nudge or total consecutive no-contact working days (and Saturday working-day status / Indian regional holidays). **Resolution**: Configurable `working_days` (default Mon–Fri) + holiday list + `dropout_policy_mode`; always flags candidate for human confirmation rather than auto-dropping.
4. **Partial-Cohort Trainee-Paid Training**: Client asks to add Logic training "for all trainees" trainee-paid, but only 6 agreed and 1 refused. Rule 1 mandates exactly one payer per training. **Resolution**: Block `v2` activation under trainee-paid and present explicit options: (a) Client pays, (b) ABC pays (triggers Rule 5 account lead approval), (c) Scope change excluding non-consenting trainees with client sign-off.
5. **Enrolment Count on Mid-Project Plan Change**: When adding Logic on Day 3/4, should forecast count all 20 original trainees, 19 (excluding Riya's written withdrawal), or 18 (excluding Riya + Sourav if drop confirmed)? **Resolution**: Compute cost strictly against currently active non-dropped trainees (`20` before drop confirmation, `19`/`18` after coordinator confirms drops) and show both figures clearly.
