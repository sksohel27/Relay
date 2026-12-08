# Relay — 5–10 Minute Narrated Demo Script

**Audience**: Assessment reviewers (Coordinator, Account Lead, Engineering Lead)  
**Target URL**: `http://127.0.0.1:3000` (started via `.\start.ps1` or `npm run dev`)

---

### 1. Opening & Architecture Context (0:00 – 0:45)
- Open **Overview** (`http://127.0.0.1:3000`).
- Point out the top project switcher (**Northstar Logistics `NL-01`** and **Lumen Health `LH-01`**) and the live Ollama model badge (transparently reporting online/offline + execution mode, never hiding fallback status).
- Explain the core thesis: **the local LLM extracts language and drafts text; deterministic Python code owns rules, seats, state transitions, money, and approvals.**

### 2. Vague Brief → Safe Clarification Loop (0:45 – 1:45)
- Switch to **Lumen Health (`LH-01`)** and open **Brief & Plan**.
- Click **Generate / Review Plan** for Brief B (`brief_B_lumen.txt`).
- Highlight that Relay **refuses to guess** headcount, start date, payer assignments, or certification requirements.
- Show the `NEEDS_CLARIFICATION` status, explicit `UNKNOWN` rule checks, prioritized clarification questions, and the drafted clarification email awaiting human approval.

### 3. Clear Brief → Rule-Checked Plan v1 & Approval Gate (1:45 – 3:00)
- Switch to **Northstar Logistics (`NL-01`)** → **Brief & Plan**.
- Show extracted requirements: `20` trainees, on-site, **Computer** (`CLIENT`, certified, SkillCraft ₹4,000 + ₹1,200 exam fee payable only on exam attempt) and **Business** (`ABC`, BizTalk ₹2,000); **Logic** explicitly excluded.
- Show the **Rejected Vendor Options** table with explicit rejection reasons (wrong city, insufficient seats, no certification, fee cap).
- Show **Rule Checks (`PL-01..PL-03`, `PR-01..PR-05`)**: ABC spend is `₹40,000` (≤ `₹60,000` threshold), so a **Coordinator** can approve v1.
- Approve Plan v1 (showing SHA-256 `content_hash` verification). Switch briefly to **Financial Ledger** to confirm **₹1,20,000** committed (`₹80,000` CLIENT + `₹40,000` ABC; ₹0 cert fee before exam day).

### 4. Day-by-Day Execution & Idempotency (3:00 – 5:15)
- Open **Daily Execution**.
- Run **Day 1 (`2026-11-16`)** and **Day 2 (`2026-11-17`)** — inspect attendee rollups, fuzzy name matches (resolved generically without hardcoded aliases), and uncertain coordinator notes held as `NEEDS_REVIEW` rather than auto-drops.
- Run **Day 3 (`2026-11-18`)** — point out the mid-flight client email requesting **Logic** training, which creates a **proposed Plan v2** without silently mutating active v1.
- Run **Day 4 (`2026-11-19`)** — highlight TWO critical realities:
  1. `skillcraft_attendance_2026-11-18_RESEND.csv` is **automatically skipped** via semantic deduplication, while consecutive SkillCraft registers still count accurately (`DQ-06`).
  2. **WhatsApp Logic fee consent replies** are separated strictly: `6` `CONSENT_GIVEN`, `1` `CONSENT_REFUSED`, `1` `UNCONFIRMED_QUESTION` (`"Is there EMI?"` ≠ consent!), `1` `UNDECIDED`.
- Run **Day 5 (`2026-11-20`)** — verify exact **5 SkillCraft sessions held**, BizTalk retest results updated, and click **Re-run Day 5** once to show **zero duplicate records, zero duplicate alerts, zero double charges**.

### 5. Click into a Trainee Drawer (5:15 – 5:50)
- Click any trainee on **Overview** or **Daily Execution** to open `TraineeDetailDrawer`.
- Show orthogonal states side-by-side (Overall Stage, Per-Track State, Enrolment, Attendance BP%, Assessment State, Certification State, Consent State, raw attendance evidence, and audit log).

### 6. Mid-Flight Plan v2 & `PR-05` Account Lead Gate (5:50 – 7:00)
- Open **Plan Changes** (`NL-01`).
- Inspect v1 vs proposed v2 diff (`+Logic`, trainee-impact list showing existing attendees vs blocked consents).
- Demonstrate that activating v2 with `TRAINEE` payer is blocked while written consents are incomplete (`PR-02B`).
- Propose/switch Logic payer to `ABC` — cumulative ABC spend reaches **`₹1,00,000` (> `₹60,000` threshold)**.
- Attempt approval as **Coordinator** → **blocked by `PR-05`**.
- Approve as **Account Lead** → activates v2 cleanly. Jump to **Financial Ledger** to verify **zero double-charging** on v1 tracks (`CLIENT = ₹80,000`, `ABC = ₹1,00,000`, `reconciled = true`).

### 7. Human Review & Draft Content-Hash Invalidation (7:00 – 8:00)
- Open **Human Review** — show open uncertain notes / conflicts / ambiguous matches waiting for human confirmation with supporting verbatim quotes.
- Open **Drafts & Approvals** — notice `AUTO_SEND_ENABLED = false`. Approve a draft, edit one word of its body, and point out that its status immediately resets to **`NEEDS_REAPPROVAL`** because the SHA-256 `content_hash` changed. Dispatching moves an approved draft to the simulated outbox (idempotent; duplicate send blocked).

### 8. Traces, Evaluation & Settings (8:00 – 8:45)
- Open **Trace & Evaluation** — show execution trace records (prompt version, inference mode, `is_live_llm` flag, quote verification) and the **16-case evaluation table + 20–10,000 trainee scale benchmark** loaded directly from `latest_eval.json`.
- Note transparently that `EV-16` reports live Ollama status (`PASSED` when local Ollama is running, `SKIPPED_OLLAMA_OFFLINE` when stopped).
- Open **Settings** — show hardware detection, execution mode (`auto` / `cpu_only` / `low_memory`), SQLite backup/reset controls, and `CLOUD_ENABLED=false` guard.
