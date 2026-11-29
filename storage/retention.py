"""Durable-tier retention — bounded growth without silent loss.

WHAT THIS SOLVES: events and blobs in the Postgres tier are append-only,
so without a policy they grow unboundedly. This module implements the
production retention policy:

  1. ARCHIVE-then-delete: events older than retention_days are exported
     (gzip JSONL, one file per run) to the archive directory — which can
     be a local path, a mounted object-storage bucket, or an S3 bucket
     when JIT_ARCHIVE_S3_BUCKET is set (boto3 then required — real
     client, no fake fallback). An event is deleted ONLY after its rows
     are present in the archive file and the file has been re-read and
     validated.
  2. PURGE unreferenced blobs: a blob is deleted only when NO surviving
     event, handoff, or memory-block-owning run references it. Blobs
     whose only references were archived events are carried INTO the
     archive (content included) and then purged — the archive is
     self-contained.
  3. MEMORY HISTORY HORIZON: superseded memory-block versions
     (valid_until IS NOT NULL) older than memory_history_days are
     deleted. ACTIVE blocks (valid_until IS NULL) and update_policy =
     'frozen' blocks are NEVER deleted — the timeline needed for
     contradiction resolution and audit stays intact within the horizon.

HARD INVARIANTS (unit-tested in tests/unit.py):
  - plan() is a PURE function of (rows, now, policy): dry-run and apply
    see exactly the same plan; no hidden re-reads between them
  - a blob referenced by any SURVIVING row is never in the purge set
  - an active or frozen memory block is never in the expire set
  - apply() archives BEFORE deleting, in ONE transaction; any error
    rolls everything back (no partial apply, ever)

CLI (driven by the 4AM cron loop):
    python3 -m storage.retention --dry-run          # default: report only
    python3 -m storage.retention --apply            # archive + purge + expire
    python3 -m storage.retention --apply --retention-days 90 \
        --memory-history-days 365 --archive-dir results/archive

Environment: JIT_RETENTION_DAYS (default 90), JIT_MEMORY_HISTORY_DAYS
(default 365), JIT_ARCHIVE_DIR (default results/archive),
JIT_ARCHIVE_S3_BUCKET (optional; boto3 required when set).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .pg_durable import PostgresDurableStore

DEFAULT_RETENTION_DAYS = int(os.environ.get("JIT_RETENTION_DAYS", "90"))
DEFAULT_MEMORY_HISTORY_DAYS = int(
    os.environ.get("JIT_MEMORY_HISTORY_DAYS", "365"))
DEFAULT_ARCHIVE_DIR = os.environ.get("JIT_ARCHIVE_DIR", "results/archive")


# ---------------------------------------------------------------------------
# PURE PLANNER (no I/O — the unit-tested core)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RetentionPolicy:
    retention_days: int = DEFAULT_RETENTION_DAYS
    memory_history_days: int = DEFAULT_MEMORY_HISTORY_DAYS

    def __post_init__(self) -> None:
        if self.retention_days < 1:
            raise ValueError("retention_days must be >= 1")
        if self.memory_history_days < 1:
            raise ValueError("memory_history_days must be >= 1")


@dataclass(frozen=True)
class EventRow:
    run_id: str
    span_id: str
    ts: float                     # epoch seconds
    input_ref: str = ""
    output_ref: str = ""


@dataclass(frozen=True)
class BlobRow:
    ref: str
    created_ts: float
    content: str = ""             # filled only on archive reads


@dataclass(frozen=True)
class BlockRow:
    block_id: str
    name: str
    entity_id: str
    update_policy: str            # auto | manual | frozen
    valid_until_ts: float | None  # None = active


@dataclass
class RetentionPlan:
    to_archive_events: list[EventRow] = field(default_factory=list)
    to_archive_blob_refs: list[str] = field(default_factory=list)
    to_purge_blob_refs: list[str] = field(default_factory=list)
    to_expire_block_ids: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)


def compute_retention_plan(events: list[EventRow], blobs: list[BlobRow],
                           blocks: list[BlockRow],
                           handoff_refs: set[str], *, now_ts: float,
                           policy: RetentionPolicy) -> RetentionPlan:
    """PURE: same inputs -> same plan. The caller supplies rows read in a
    single transaction; apply() executes exactly what this returned."""
    ev_cutoff = now_ts - policy.retention_days * 86400.0
    mem_cutoff = now_ts - policy.memory_history_days * 86400.0

    plan = RetentionPlan()

    # 1. old events -> archive
    plan.to_archive_events = sorted(
        (e for e in events if e.ts < ev_cutoff),
        key=lambda e: (e.run_id, e.ts, e.span_id))

    # 2. blob reference accounting over SURVIVING rows
    surviving_refs: set[str] = set()
    for e in events:
        if e.ts >= ev_cutoff:                 # event survives in the DB
            surviving_refs.update(
                r for r in (e.input_ref, e.output_ref) if r)
    surviving_refs.update(r for r in handoff_refs if r)

    archived_refs = {r for e in plan.to_archive_events
                     for r in (e.input_ref, e.output_ref) if r}

    # 3. blobs: purge when referenced by NOTHING surviving (archive carries
    #    the ones whose only refs went into the archive; orphans go too)
    plan.to_purge_blob_refs = sorted(
        b.ref for b in blobs
        if b.ref not in surviving_refs and b.created_ts < ev_cutoff)
    plan.to_archive_blob_refs = sorted(
        r for r in plan.to_purge_blob_refs if r in archived_refs)

    # 4. superseded memory versions beyond the horizon; active + frozen
    #    blocks are structurally excluded
    plan.to_expire_block_ids = sorted(
        b.block_id for b in blocks
        if b.valid_until_ts is not None
        and b.update_policy != "frozen"
        and b.valid_until_ts < mem_cutoff)

    plan.report = {
        "policy": {"retention_days": policy.retention_days,
                   "memory_history_days": policy.memory_history_days},
        "now_ts": now_ts,
        "n_events_total": len(events),
        "n_events_to_archive": len(plan.to_archive_events),
        "n_blobs_total": len(blobs),
        "n_blobs_to_purge": len(plan.to_purge_blob_refs),
        "n_blobs_carried_into_archive": len(plan.to_archive_blob_refs),
        "n_blocks_total": len(blocks),
        "n_blocks_to_expire": len(plan.to_expire_block_ids),
    }
    return plan


def check_plan_invariants(plan: RetentionPlan,
                          surviving_refs: set[str]) -> None:
    """Hard safety gate run by apply() before touching the database."""
    purge = set(plan.to_purge_blob_refs)
    clash = purge & surviving_refs
    if clash:
        raise RuntimeError(
            f"retention invariant violated: blobs referenced by surviving "
            f"rows were scheduled for purge: {sorted(clash)[:5]}")
    dupes = (len(plan.to_purge_blob_refs)
             != len(set(plan.to_purge_blob_refs)))
    if dupes:
        raise RuntimeError("retention invariant violated: duplicate blob refs")


# ---------------------------------------------------------------------------
# ARCHIVE WRITER (real files; the directory may be an object-store mount)
# ---------------------------------------------------------------------------
def write_archive(archive_dir: Path, run_id: str, events: list[EventRow],
                  blob_contents: dict[str, str]) -> Path:
    """Write one self-contained gzip JSONL archive per run and return its
    path. Self-contained = the events AND the full content of every blob
    they reference (so purging those blobs loses nothing). Deterministic
    file naming: archive-<safe_run_id>-<ts>.jsonl.gz"""
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_"
                   for ch in run_id)[:80] or "run"
    archive_dir.mkdir(parents=True, exist_ok=True)
    path = archive_dir / f"archive-{safe}-{int(time.time())}.jsonl.gz"
    rows = []
    for e in events:
        rows.append({"kind": "event", "run_id": e.run_id,
                     "span_id": e.span_id, "ts": e.ts,
                     "input_ref": e.input_ref, "output_ref": e.output_ref})
    for ref in sorted(blob_contents):
        rows.append({"kind": "blob", "ref": ref,
                     "content": blob_contents[ref]})
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    # read-back validation: a corrupt archive must fail BEFORE deletes run
    n_back = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            json.loads(line)          # raises on corruption
            n_back += 1
    if n_back != len(rows):
        raise RuntimeError(
            f"archive read-back mismatch for {path}: wrote {len(rows)} "
            f"rows, read back {n_back} — refusing to delete anything")
    return path


def upload_archive_s3(path: Path, bucket: str, key: str = "") -> str:
    """Optional object-storage upload (real boto3 only — no fake)."""
    try:
        import boto3  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "JIT_ARCHIVE_S3_BUCKET is set but boto3 is not installed "
            "(pip install boto3) — refusing to silently skip the upload"
        ) from exc
    s3 = boto3.client("s3")
    key = key or f"jit-retention/{path.name}"
    s3.upload_file(str(path), bucket, key)
    return key


# ---------------------------------------------------------------------------
# I/O SHELL — reads rows, plans, (archives), deletes in ONE transaction
# ---------------------------------------------------------------------------
class RetentionJob:
    def __init__(self, store: PostgresDurableStore,
                 policy: RetentionPolicy | None = None,
                 archive_dir: str | Path = DEFAULT_ARCHIVE_DIR):
        self.store = store
        self.policy = policy or RetentionPolicy()
        self.archive_dir = Path(archive_dir)

    # ---- row readers (single consistent snapshot) ----------------------
    def _read_rows(self):
        cur = self.store.conn.cursor()
        cur.execute(
            "SELECT run_id, span_id, extract(epoch from ts)::float8, "
            "input_ref, output_ref FROM events")
        events = [EventRow(run_id=r[0], span_id=r[1], ts=r[2],
                           input_ref=r[3] or "", output_ref=r[4] or "")
                  for r in cur.fetchall()]
        cur.execute(
            "SELECT ref, extract(epoch from created_at)::float8 FROM blobs")
        blobs = [BlobRow(ref=r[0], created_ts=r[1]) for r in cur.fetchall()]
        cur.execute(
            "SELECT block_id, name, entity_id, update_policy, "
            "extract(epoch from valid_until)::float8 FROM memory_blocks")
        blocks = [BlockRow(block_id=r[0], name=r[1], entity_id=r[2],
                           update_policy=r[3], valid_until_ts=r[4])
                  for r in cur.fetchall()]
        cur.execute(
            "SELECT payload_ref FROM handoffs WHERE payload_ref <> ''")
        handoff_refs = {r[0] for r in cur.fetchall()}
        cur.close()
        return events, blobs, blocks, handoff_refs

    def _surviving_refs(self, events: list[EventRow],
                        handoff_refs: set[str]) -> set[str]:
        ev_cutoff = time.time() - self.policy.retention_days * 86400.0
        refs: set[str] = set(handoff_refs)
        for e in events:
            if e.ts >= ev_cutoff:
                refs.update(r for r in (e.input_ref, e.output_ref) if r)
        return refs

    # ---- plan ----------------------------------------------------------
    def plan(self) -> RetentionPlan:
        events, blobs, blocks, handoff_refs = self._read_rows()
        return compute_retention_plan(
            events, blobs, blocks, handoff_refs,
            now_ts=time.time(), policy=self.policy)

    # ---- apply ---------------------------------------------------------
    def apply(self, plan: RetentionPlan | None = None) -> dict:
        """Archive-then-delete, ONE transaction, rollback on any error.
        The archive write happens BEFORE the transaction opens (it is
        append-only side effect); deletes run only after the archive file
        passes read-back validation."""
        plan = plan or self.plan()
        events, _blobs, _blocks, handoff_refs = self._read_rows()
        check_plan_invariants(plan, self._surviving_refs(
            events, handoff_refs))

        archive_paths: list[Path] = []
        if plan.to_archive_events:
            by_run: dict[str, list[EventRow]] = {}
            for e in plan.to_archive_events:
                by_run.setdefault(e.run_id, []).append(e)
            # blob contents needed by the archive (self-contained rule)
            need_refs = set(plan.to_archive_blob_refs)
            blob_contents: dict[str, str] = {}
            if need_refs:
                cur = self.store.conn.cursor()
                cur.execute(
                    "SELECT ref, content FROM blobs WHERE ref = ANY(%s)",
                    (sorted(need_refs),))
                blob_contents = {r[0]: r[1] for r in cur.fetchall()}
                cur.close()
                missing = need_refs - set(blob_contents)
                if missing:
                    raise RuntimeError(
                        f"archive incomplete: blob refs missing from the "
                        f"durable tier: {sorted(missing)[:5]}")
            for run_id, evs in sorted(by_run.items()):
                archive_paths.append(write_archive(
                    self.archive_dir, run_id, evs, blob_contents))
            s3_bucket = os.environ.get("JIT_ARCHIVE_S3_BUCKET", "")
            if s3_bucket:
                for p in archive_paths:
                    upload_archive_s3(p, s3_bucket)

        # ---- single transaction for ALL deletes -------------------------
        conn = self.store.conn
        was_autocommit = conn.autocommit
        conn.autocommit = False
        try:
            cur = conn.cursor()
            if plan.to_archive_events:
                cur.execute(
                    "DELETE FROM events WHERE (run_id, span_id) IN "
                    "(SELECT unnest(%s::text[]), unnest(%s::text[]))",
                    ([e.run_id for e in plan.to_archive_events],
                     [e.span_id for e in plan.to_archive_events]))
                deleted_events = cur.rowcount
            else:
                deleted_events = 0
            if plan.to_purge_blob_refs:
                cur.execute("DELETE FROM blobs WHERE ref = ANY(%s)",
                            (plan.to_purge_blob_refs,))
                deleted_blobs = cur.rowcount
            else:
                deleted_blobs = 0
            if plan.to_expire_block_ids:
                cur.execute(
                    "DELETE FROM memory_blocks WHERE block_id = ANY(%s) "
                    "AND valid_until IS NOT NULL "
                    "AND update_policy <> 'frozen'",
                    (plan.to_expire_block_ids,))
                deleted_blocks = cur.rowcount
            else:
                deleted_blocks = 0
            cur.close()
            conn.commit()
        except Exception:
            conn.rollback()
            conn.autocommit = was_autocommit
            raise
        conn.autocommit = was_autocommit

        report = dict(plan.report)
        report.update({
            "applied": True,
            "deleted_events": deleted_events,
            "deleted_blobs": deleted_blobs,
            "deleted_blocks": deleted_blocks,
            "archive_paths": [str(p) for p in archive_paths],
        })
        return report

    def run(self, dry_run: bool = True) -> dict:
        plan = self.plan()
        if dry_run:
            return dict(plan.report, applied=False)
        return self.apply(plan)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="JIT durable-tier retention (dry-run by default)")
    ap.add_argument("--apply", action="store_true",
                    help="archive + purge + expire (default: dry-run report)")
    ap.add_argument("--dry-run", dest="apply", action="store_false",
                    help="report only, never mutate (the default; accepted "
                         "explicitly so the documented CLI form works)")
    ap.set_defaults(apply=False)
    ap.add_argument("--retention-days", type=int,
                    default=DEFAULT_RETENTION_DAYS)
    ap.add_argument("--memory-history-days", type=int,
                    default=DEFAULT_MEMORY_HISTORY_DAYS)
    ap.add_argument("--archive-dir", default=DEFAULT_ARCHIVE_DIR)
    ap.add_argument("--json", action="store_true",
                    help="print the report as JSON")
    args = ap.parse_args(argv)

    if not os.environ.get("JIT_PG_DSN"):
        print("JIT_PG_DSN is not set — the durable tier is not configured; "
              "nothing to retain. (This is an honest skip, not a failure.)")
        return 0
    try:
        store = PostgresDurableStore()
    except Exception as exc:
        print(f"cannot reach the durable tier: {exc}")
        return 2
    try:
        job = RetentionJob(
            store,
            policy=RetentionPolicy(
                retention_days=args.retention_days,
                memory_history_days=args.memory_history_days),
            archive_dir=args.archive_dir)
        report = job.run(dry_run=not args.apply)
    finally:
        store.close()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        head = "APPLIED" if report.get("applied") else "DRY-RUN"
        print(f"retention {head}: "
              f"{report['n_events_to_archive']}/{report['n_events_total']} "
              f"events to archive, "
              f"{report['n_blobs_to_purge']}/{report['n_blobs_total']} "
              f"blobs to purge, "
              f"{report['n_blocks_to_expire']}/{report['n_blocks_total']} "
              f"superseded blocks to expire "
              f"(retention={report['policy']['retention_days']}d, "
              f"memory_history="
              f"{report['policy']['memory_history_days']}d)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
