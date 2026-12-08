# Relay - sample data pack (Scenario B)

Everything here is fictional: companies, people, emails, phone numbers and amounts. Times are IST; amounts are in rupees.

**ABC Corp** trains people for client companies. Coordinator **Neha Kapoor** and account lead **Vikram Sethi** run the projects.

## How to use this pack
1. **Start on Friday 13 Nov 2026** with `briefs/brief_A_northstar.txt`. Turn it into project plan v1 (project code NL-01), check it against `reference/`, and have a human approve it.
2. **Run the project day by day**: feed `updates/day1_...` to `updates/day5_...` in order, as if each folder arrived at the end of that day. Something in the middle of the week changes the plan.
3. **Separately**, turn `briefs/brief_B_lumen.txt` into a draft plan and the list of questions you would send back. It doesn't run.

## What's inside

| Path | What it is |
| --- | --- |
| `briefs/` | Two client emails: one fairly clear (Northstar), one vague (Lumen Health) |
| `reference/vendors.csv` | Who teaches which skill, where, at what fee, with or without certification, and seats per batch |
| `reference/vendor_batches.csv` | Upcoming batches with dates, seats left, test and exam days |
| `reference/payer_rules.md` | Who may pay for what. Treat as hard rules |
| `reference/how_we_run_projects.md` | Stages, attendance and pass rules, when someone counts as dropped, message approvals |
| `roster/trainees_NL01.csv` | The 20 trainees in the Northstar project |
| `updates/day1..day5/` | What came in each day: vendor attendance and test sheets, emails, WhatsApp replies, the coordinator's own notes |

## Notes
- Vendors spell names their own way, and one vendor uses ABC's trainee ids. Matching is part of the job.
- Some updates are rumours, some are repeats, some contradict each other. Your system should hold uncertainty rather than guess.
- You may add your own test cases. Keep the originals unchanged.
