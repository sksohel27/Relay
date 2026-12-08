"""Isolated read-only manifest for importing the optional Scenario B reference sample pack.

Kept strictly separate from generic production modules (`relay/runner.py`, `relay/versioning.py`,
`relay/rules.py`, `relay/tools/`, `relay/agents/`), which contain zero sample-specific metadata.
All referenced source files remain completely unmodified on disk.
"""

from __future__ import annotations

from typing import Any, Dict

SAMPLE_PROJECTS_META: Dict[str, Dict[str, str]] = {
    "project_A": {
        "client_name": "Northstar Logistics",
        "project_code": "NL-01",
        "title": "Warehouse Operations Associates — Dankuni Hub",
        "simulated_date": "2026-11-13",
        "contact_name": "Arjun Bhatia",
        "contact_email": "arjun.bhatia@northstar-logistics.example.com",
        "location": "Kolkata",
    },
    "project_B": {
        "client_name": "Lumen Health",
        "project_code": "LH-01",
        "title": "Billing Back-Office Freshers — Bhubaneswar",
        "simulated_date": "2026-11-13",
        "contact_name": "Anita Rao",
        "contact_email": "anita@lumenhealth.example.com",
        "location": "Bhubaneswar",
    },
}

SAMPLE_PACK_MANIFEST: Dict[str, Any] = {
    "vendors": ("vendors.csv", "vendors_3f533d5a.csv"),
    "vendor_batches": ("vendor_batches.csv", "vendor_batches_21d64297.csv"),
    "brief_A": ("brief_A_northstar.txt", "brief_A_northstar_f07686e9.txt"),
    "brief_B": ("brief_B_lumen.txt", "brief_B_lumen_2a6afb16.txt"),
    "roster_NL01": ("trainees_NL01.csv", "trainees_NL01_99a913b8.csv"),
    "projects": SAMPLE_PROJECTS_META,
    "days": [
        {
            "day": 1,
            "date": "2026-11-16",
            "label": "Day 1 — Mon 16 Nov 2026",
            "files": [
                ("skillcraft_attendance_2026-11-16.csv", "skillcraft_attendance_2026-11-16_42f1ff6f.csv"),
                ("biztalk_attendance_2026-11-16.csv", "biztalk_attendance_2026-11-16_0c99e738.csv"),
                ("coordinator_notes_2026-11-16.txt", "coordinator_notes_328853e1.txt"),
            ],
        },
        {
            "day": 2,
            "date": "2026-11-17",
            "label": "Day 2 — Tue 17 Nov 2026",
            "files": [
                ("skillcraft_attendance_2026-11-17.csv", "skillcraft_attendance_2026-11-17_8a9395a6.csv"),
                ("biztalk_attendance_2026-11-17.csv", "biztalk_attendance_2026-11-17_e8a3047a.csv"),
                ("email_from_trainee_nikhil_2026-11-17.txt", "email_from_trainee_74614be1.txt"),
                ("coordinator_notes_2026-11-17.txt", "coordinator_notes_447f617d.txt"),
            ],
        },
        {
            "day": 3,
            "date": "2026-11-18",
            "label": "Day 3 — Wed 18 Nov 2026",
            "files": [
                ("skillcraft_attendance_2026-11-18.csv", "skillcraft_attendance_2026-11-18_751177fe.csv"),
                ("biztalk_attendance_2026-11-18.csv", "biztalk_attendance_2026-11-18_9b147aa7.csv"),
                ("biztalk_test_results_2026-11-18.csv", "biztalk_test_results_2026-11-18_97fa12bb.csv"),
                ("email_from_client_logic_change_2026-11-18.txt", "email_from_client_aecf2a40.txt"),
                ("coordinator_notes_2026-11-18.txt", "coordinator_notes_328b68a1.txt"),
            ],
        },
        {
            "day": 4,
            "date": "2026-11-19",
            "label": "Day 4 — Thu 19 Nov 2026",
            "files": [
                ("skillcraft_attendance_2026-11-18_RESEND.csv", "skillcraft_attendance_2026-11-18_RESEND_751177fe.csv"),
                ("skillcraft_attendance_2026-11-19.csv", "skillcraft_attendance_2026-11-19_751177fe.csv"),
                ("email_from_vendor_skillcraft_2026-11-19.txt", "email_from_vendor_skillcraft_f8231f51.txt"),
                ("email_from_vendor_logicleap_2026-11-19.txt", "email_from_vendor_logicleap_19ffc9e6.txt"),
                ("email_from_vendor_codenest_2026-11-19.txt", "email_from_vendor_codenest_aad14435.txt"),
                ("whatsapp_replies_logic_fee_2026-11-19.txt", "whatsapp_replies_logic_fee_6a1b4df6.txt"),
                ("coordinator_notes_2026-11-19.txt", "coordinator_notes_28dfb7fb.txt"),
            ],
        },
        {
            "day": 5,
            "date": "2026-11-20",
            "label": "Day 5 — Fri 20 Nov 2026",
            "files": [
                ("skillcraft_attendance_2026-11-20.csv", "skillcraft_attendance_2026-11-20_751177fe.csv"),
                ("skillcraft_test_results_2026-11-20.csv", "skillcraft_test_results_2026-11-20_71536c14.csv"),
                ("biztalk_retest_results_2026-11-20.csv", "biztalk_retest_results_2026-11-20_c1d522cc.csv"),
                ("email_from_trainee_withdrawal_2026-11-20.txt", "email_from_trainee_f905fb30.txt"),
                ("coordinator_notes_2026-11-20.txt", "coordinator_notes_43291fb9.txt"),
            ],
        },
    ],
}
