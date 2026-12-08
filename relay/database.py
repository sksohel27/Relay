"""SQLite database manager with WAL mode, FK enforcement, coordinated writes, backups, and additive migrations."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from relay.config import MIGRATIONS_DIR, RelayConfig


DEFAULT_POLICY_TAG = "v1.0.0-abc-default"

DEFAULT_POLICY_CONFIG: Dict[str, Any] = {
    "version_tag": DEFAULT_POLICY_TAG,
    "trainee_fee_cap_paise": 3000 * 100,
    "abc_approval_threshold_paise": 60000 * 100,
    "business_default_payer": "ABC",
    "one_payer_per_track": True,
    "cert_follows_track_payer": True,
    "charge_training_at_enrolment": True,
    "refund_on_dropout": False,
    "charge_cert_on_exam_sit_only": True,
    "min_attendance_pct": 80,
    "pass_score": 60,
    "max_score": 100,
    "max_retests": 1,
    "first_retest_free": True,
    "retest_window_days": 7,
    "excused_retest_reschedule": "review_required",
    "dropout_no_contact_working_days": 3,
    "dropout_min_nudges": 2,
    "require_coordinator_dropout_confirm": True,
    "require_coordinator_message_approval": True,
    "client_daily_report_cutoff_ist": "18:00",
    "working_days": [0, 1, 2, 3, 4],  # Monday=0 .. Friday=4
    "holidays": [],
    # Configurable risk warning thresholds (distinct from authoritative business policies)
    "risk_absences_warning": 2,
    "risk_no_reply_hours": 48,
    "absence_markers": ["AB", "ABSENT", "ABS", "NA", "DNS", "A"],
    "present_markers": ["P", "Y", "YES", "PRESENT", "1"],
    "absent_attendance_markers": ["A", "N", "NO", "ABSENT", "0"],
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Database:
    """Thread-safe coordinated SQLite manager using WAL mode and short write transactions."""

    def __init__(self, db_path: Path | str, backups_dir: Optional[Path] = None, migrations_dir: Optional[Path] = None):
        self.db_path = Path(db_path)
        self.backups_dir = backups_dir or (self.db_path.parent / "backups")
        self.migrations_dir = migrations_dir or MIGRATIONS_DIR
        self._write_lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_config(cls, config: RelayConfig) -> "Database":
        return cls(config.db_path, backups_dir=config.backups_dir)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
        except sqlite3.OperationalError:
            pass
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """Short coordinated write transaction. Never hold open during LLM inference or OCR."""
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def backup(self, label: str = "manual") -> Optional[Path]:
        if not self.db_path.exists():
            return None
        safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:40]
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = self.backups_dir / f"relay_{ts}_{safe_label}.db"
        self.snapshot_to(dest)
        return dest

    def snapshot_to(self, dest_path: Path) -> None:
        """Create an atomic consistent SQLite snapshot at dest_path using the online backup API."""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._write_lock:
            src = self._connect()
            dst = sqlite3.connect(str(dest))
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()

    def restore_from(self, src_path: Path) -> None:
        """Atomically restore the database in-place from a SQLite snapshot file."""
        src_p = Path(src_path)
        if not src_p.exists():
            raise FileNotFoundError(f"Snapshot database not found: {src_p}")
        with self._write_lock:
            src = sqlite3.connect(str(src_p))
            dst = self._connect()
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()

    def migrate(self) -> List[str]:
        """Apply pending additive SQL migrations transactionally, backing up before schema changes."""
        migration_files = sorted(self.migrations_dir.glob("*.sql"))
        applied_now: List[str] = []

        # Inspect existing migrations
        existing: set[str] = set()
        if self.db_path.exists() and self.db_path.stat().st_size > 0:
            with self.read() as conn:
                row = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
                ).fetchone()
                if row:
                    existing = {r["version"] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()}

        pending = [f for f in migration_files if f.stem.split("_", 1)[0] not in existing]
        if pending and self.db_path.exists() and self.db_path.stat().st_size > 0:
            self.backup(label="pre_migrate")

        for mf in pending:
            version = mf.stem.split("_", 1)[0]
            sql = mf.read_text(encoding="utf-8")
            with self._write_lock:
                conn = self._connect()
                try:
                    # Execute cleanly inside an explicit transaction so failed migrations roll back.
                    statements = _split_sql_statements(sql)
                    conn.execute("BEGIN IMMEDIATE;")
                    for stmt in statements:
                        stripped = stmt.strip()
                        if not stripped or stripped.upper().startswith("PRAGMA "):
                            continue
                        conn.execute(stripped)
                    conn.execute(
                        "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                        (version, mf.name, utc_now_iso()),
                    )
                    conn.execute("COMMIT;")
                    applied_now.append(mf.name)
                except Exception:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                    raise
                finally:
                    conn.close()

        self.seed_default_policy()
        return applied_now

    def seed_default_policy(self) -> int:
        with self.write() as conn:
            row = conn.execute(
                "SELECT id FROM business_policy_versions WHERE version_tag = ?",
                (DEFAULT_POLICY_TAG,),
            ).fetchone()
            if row:
                return int(row["id"])
            now = utc_now_iso()
            cur = conn.execute(
                """
                INSERT INTO business_policy_versions (version_tag, name, config_json, is_active, created_by, created_at)
                VALUES (?, ?, ?, 1, 'system', ?)
                """,
                (DEFAULT_POLICY_TAG, "ABC Corp Default Coordinator Policy", json.dumps(DEFAULT_POLICY_CONFIG), now),
            )
            policy_id = int(cur.lastrowid)
            payer_rules = [
                ("PR-01", "Exactly one payer per project training track (ABC, CLIENT, or TRAINEE).", {"one_payer_per_track": True}),
                ("PR-02A", "Trainee-paid training fee limit of Rs 3,000 per trainee.", {"max_fee_paise": 300000}),
                ("PR-02B", "Written consent required before trainee-paid enrolment.", {"written_consent_required": True}),
                ("PR-03", "ABC pays for Business skills unless client contract specifies otherwise.", {"skill": "Business", "default_payer": "ABC"}),
                ("PR-04", "Certification fee is paid by the corresponding training track payer.", {"cert_follows_track_payer": True}),
                ("PR-05", "Account lead approval required if ABC total project training spend exceeds Rs 60,000.", {"threshold_paise": 6000000}),
                ("PR-06", "Full training fee charged at confirmed enrolment; no dropout refunds; certification charged only on sitting exam.", {"refund_on_dropout": False}),
                ("PR-07", "First retest is free; second retest is not allowed.", {"max_retests": 1, "first_retest_free": True}),
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO payer_policies (policy_version_id, rule_code, description, parameters_json) VALUES (?, ?, ?, ?)",
                [(policy_id, code, desc, json.dumps(params)) for code, desc, params in payer_rules],
            )
            return policy_id

    def get_active_policy(self) -> Dict[str, Any]:
        with self.read() as conn:
            row = conn.execute(
                "SELECT id, version_tag, name, config_json FROM business_policy_versions WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                self.seed_default_policy()
                return self.get_active_policy()
            cfg = json.loads(row["config_json"])
            cfg["policy_version_id"] = int(row["id"])
            cfg["version_tag"] = row["version_tag"]
            cfg["name"] = row["name"]
            return cfg

    def reset_database(self) -> Optional[Path]:
        backup_path = self.backup(label="pre_reset")
        with self._write_lock:
            for suffix in ("", "-wal", "-shm"):
                p = Path(f"{self.db_path}{suffix}")
                if p.exists():
                    p.unlink()
        self.migrate()
        return backup_path

    def snapshot_counts(self, project_id: int) -> Dict[str, int]:
        tables = [
            "trainees",
            "training_tracks",
            "plan_versions",
            "vendor_allocations",
            "attendance_records",
            "assessment_attempts",
            "certification_records",
            "consent_records",
            "update_events",
            "contact_events",
            "alerts",
            "message_drafts",
            "approvals",
            "financial_ledger_entries",
            "review_items",
        ]
        counts: Dict[str, int] = {}
        with self.read() as conn:
            for t in tables:
                if t == "vendor_allocations":
                    r = conn.execute(
                        "SELECT COUNT(*) AS c FROM vendor_allocations va JOIN plan_versions pv ON pv.id = va.plan_version_id WHERE pv.project_id = ?",
                        (project_id,),
                    ).fetchone()
                else:
                    r = conn.execute(f"SELECT COUNT(*) AS c FROM {t} WHERE project_id = ?", (project_id,)).fetchone()
                counts[t] = int(r["c"])
        return counts


def _split_sql_statements(sql: str) -> List[str]:
    """Split a migration script into individual complete SQL statements cleanly."""
    statements: List[str] = []
    buf: List[str] = []
    for line in sql.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        buf.append(line)
        candidate = "\n".join(buf)
        if sqlite3.complete_statement(candidate):
            statements.append(candidate)
            buf = []
    tail = "\n".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def rows_to_dicts(rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]


def row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    return dict(row) if row is not None else None


def safe_storage_copy(src_bytes: bytes, uploads_dir: Path, project_id: int, sha256_hash: str, filename: str) -> str:
    """Write immutable uploaded source file inside uploads_dir with strict path-traversal protection."""
    base = uploads_dir.resolve()
    proj_dir = (base / f"project_{int(project_id)}").resolve()
    if not str(proj_dir).startswith(str(base) + os_sep()):
        raise ValueError("Resolved project upload directory escaped storage root.")
    proj_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(filename).name)[:100] or "document"
    dest = (proj_dir / f"{sha256_hash[:16]}_{safe_name}").resolve()
    if not str(dest).startswith(str(proj_dir) + os_sep()):
        raise ValueError("Resolved upload path escaped project storage directory.")
    if not dest.exists():
        dest.write_bytes(src_bytes)
    return str(dest)


def os_sep() -> str:
    return "\\" if shutil.os.name == "nt" else "/"
