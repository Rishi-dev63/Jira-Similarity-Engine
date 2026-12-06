"""Command-line interface.

    python -m notbug check                 # verify Jira (read-only) + database
    python -m notbug fields --search prod  # find the Jira field id that holds "Product"
    python -m notbug ingest --dry-run      # preview first page, writes nothing
    python -m notbug ingest                # fetch + embed + store (resumable)
    python -m notbug search CS-1234        # fetch CS-1234 from Jira (read-only) and find similar tickets
    python -m notbug search                # interactive: enter Jira ID, summary, description, product
    python -m notbug evaluate              # new tickets (after the cutoff) -> top 3 each -> Excel
    python -m notbug reembed               # rebuild embeddings locally (no Jira calls)
    python -m notbug models                # available embedding models + what is stored for each
    python -m notbug stats
    python -m notbug api                   # HTTP API (what the Docker image runs)
    python -m notbug scheduler             # nightly RCA sync, forever (Docker "scheduler" service)
    python -m notbug sync                  # one nightly sync now

Every embedding command takes --model (qwen3-0.6b | bge-m3 | arctic-l-v2 | gte-large-v1.5, default
EMBEDDING_MODEL) and search/evaluate take --threshold (default SIMILARITY_THRESHOLD or the model's own).
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from . import db
from .clean import build_embed_text
from .config import MODEL_PRESETS, ConfigError, Settings, load_settings
from .embedder import EmbeddingError
from .factory import make_client, make_embedder, open_db, resolve_fields
from .jira_client import JiraError, resolve_field_id
from .text import one_line

log = logging.getLogger("notbug")


# --- helpers ----------------------------------------------------------------------

def require_embeddings(conn, s: Settings) -> None:
    """Warn (or stop) when the selected model has no / partial vectors for the historical tickets."""
    cov = db.model_coverage(conn, s.model.key)
    if cov["total"] and not cov["embedded"]:
        raise ConfigError(
            f"No {s.model.key} embeddings stored yet. Build them from the stored text (no Jira calls):\n"
            f"  python -m notbug reembed --model {s.model.key}\n"
            f"or fetch + embed from Jira: python -m notbug ingest --model {s.model.key}")
    if cov["embedded"] < cov["total"] or cov["outdated"]:
        log.warning("[%s] %d of %d historical tickets have an up-to-date embedding; run "
                    "`python -m notbug reembed --model %s` for complete results.",
                    s.model.key, cov["embedded"] - cov["outdated"], cov["total"], s.model.key)


def read_multiline(prompt: str) -> str:
    print(prompt)
    print("  (paste text; finish with a line containing only END, or press Ctrl-D)")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


# --- commands ---------------------------------------------------------------------

def cmd_check(s: Settings, args) -> int:
    ok = True
    print(f"JQL: {s.build_jql()}")
    print(f"Embedding model: {s.model.key} ({s.model.hf_id}), threshold {s.similarity_threshold}")
    try:
        client = make_client(s)
        me = client.myself()
        print(f"[ok] Jira auth (read-only client) as: {me.get('displayName')} ({me.get('accountId')})")
        fid, fname = resolve_field_id(client, s.jira_product_field)
        print(f"[ok] Product field: {fname} -> {fid}")
        page = client.search_page(s.build_jql(), ["summary"], None, 1)
        sample = [i["key"] for i in page.get("issues", [])]
        print(f"[ok] JQL search works; first issue: {sample[0] if sample else '(no matching issues!)'}")
    except (ConfigError, JiraError) as exc:
        ok = False
        print(f"[FAIL] Jira: {exc}")
    try:
        conn = open_db(s)
        n = conn.execute(f"SELECT count(*) AS n FROM {db.ISSUES_TABLE}").fetchone()["n"]
        cov = db.model_coverage(conn, s.model.key)
        print(f"[ok] PostgreSQL + pgvector; {n} issues stored, {cov['embedded']} with {s.model.key} embeddings")
        conn.close()
    except db.DatabaseError as exc:
        ok = False
        print(f"[FAIL] Database: {exc}")
    return 0 if ok else 1


def cmd_fields(s: Settings, args) -> int:
    client = make_client(s)
    needle = (args.search or "").lower()
    rows = [
        f for f in client.list_fields()
        if not needle or needle in (f.get("name") or "").lower() or needle in (f.get("id") or "").lower()
    ]
    for f in sorted(rows, key=lambda f: (f.get("name") or "").lower()):
        schema = f.get("schema") or {}
        ftype = schema.get("custom") or schema.get("type") or "?"
        print(f"{f.get('id', ''):<22} {f.get('name', ''):<40} {ftype}")
    print(f"\n{len(rows)} field(s). Set JIRA_PRODUCT_FIELD in .env to the id (or exact name) of the Product field.")
    return 0


def cmd_init_db(s: Settings, args) -> int:
    conn = open_db(s)
    print("Schema ready.")
    conn.close()
    return 0


def cmd_ingest(s: Settings, args) -> int:
    from .ingest import fields_to_fetch, parse_issue, run_ingest

    client = make_client(s)
    product_field_id, rca_field_id = resolve_fields(client, s)

    if args.dry_run:
        jql = s.build_jql()
        print(f"JQL: {jql}\n(dry run: nothing is embedded or stored)\n")
        page = client.search_page(jql, fields_to_fetch(product_field_id, rca_field_id), None,
                                  min(s.jira_page_size, 10))
        for issue in page.get("issues", []):
            p = parse_issue(issue, product_field_id, s, rca_field_id)
            if p.record is None:
                print(f"{issue.get('key')}: SKIP ({p.skip_reason})")
            else:
                r = p.record
                print(f"{r.jira_id} | {r.status} | product={r.product!r} | {r.created_at:%Y-%m-%d}"
                      if r.created_at else f"{r.jira_id} | {r.status} | product={r.product!r}")
                print(f"    [{r.embedded_source}] {one_line(p.embed_text or '', 150)}")
        print(f"\nMore pages: {'yes' if page.get('nextPageToken') and not page.get('isLast') else 'no'}")
        return 0

    conn = open_db(s)
    try:
        res = run_ingest(s, client, conn, make_embedder(s), product_field_id,
                         restart=args.restart, limit=args.limit, rca_field_id=rca_field_id)
        if res.stale and args.prune_stale:
            conn.execute(f"DELETE FROM {db.ISSUES_TABLE} WHERE jira_id = ANY(%s)", (res.stale,))
            print(f"Pruned {len(res.stale)} stale issue(s) from the local table (Jira untouched).")
    finally:
        conn.close()
    print(
        f"\n[{s.model.key}] {'Completed' if res.completed else 'Paused'}: {res.pages} page(s), {res.seen} issues seen, "
        f"{res.embedded} embedded (new/changed), {res.unchanged} unchanged, {res.skipped} skipped, "
        f"{res.duplicates} duplicate(s) ignored{' (resumed run)' if res.resumed else ''}."
    )
    if res.stale and not args.prune_stale:
        print(f"{len(res.stale)} stored issue(s) no longer match the JQL (status/date changed). "
              "Run `ingest --prune-stale` to remove them from the local table.")
    return 0


def _print_result(s: Settings, res, full: bool) -> None:
    q = res.query
    if q.get("jira_id") or q.get("summary"):
        print(f"\nQuery: {q.get('jira_id') or '-'}  {one_line(q.get('summary') or '', 90)}"
              + (f"  [{q['status']}]" if q.get("status") else "") + (f"  product: {q['product']}" if q.get("product") else ""))
    scope = "historical ticket with RCA" if res.rca_only else "historical ticket"
    if not res.matches:
        if res.closest:
            print(f"\nNo {scope} reaches the threshold {res.threshold:.2f} ({res.model}). "
                  f"Closest: {res.closest['jira_id']} at {res.closest['similarity']:.4f}. "
                  "Use --threshold 0 to see the top matches.")
        else:
            print(f"No {scope} found (is the database populated? run `ingest`).")
        return
    plural = "historical tickets with RCA" if res.rca_only else "historical tickets"
    print(f"\nModel {res.model}: {len(res.matches)} similar {plural} (similarity >= {res.threshold:.2f}):\n")
    qp = (q.get("product") or "").strip().lower()
    for m in res.matches:
        same = " (same product)" if qp and m.product and qp in m.product.lower() else ""
        tag = "  STRONG MATCH" if m.strong else ""
        print(f"{m.rank:>2}. {m.jira_id:<10} similarity {m.similarity:.4f}{tag}   status: {m.status or '-'}   "
              f"product: {m.product or '-'}{same}")
        print(f"    summary: {one_line(m.summary or '', 110)}")
        if m.rca:
            if full:
                for line in m.rca.splitlines():
                    print(f"    RCA | {line}")
            else:
                print(f"    RCA: {one_line(m.rca, 200)}")
        if m.url:
            print(f"    {m.url}")
        print()


def cmd_search(s: Settings, args) -> int:
    from .service import EmptyTicket, SimilarityService, TicketNotFound, single_connection

    conn = open_db(s)
    require_embeddings(conn, s)

    def jira():
        client = make_client(s)
        return (client, *resolve_fields(client, s))

    service = SimilarityService(s, make_embedder(s), lambda: single_connection(conn), client_factory=jira)
    ticket = args.ticket or (args.jira_id if not (args.description or args.description_file or args.summary) else None)
    interactive = not ticket and not args.description and not args.description_file and not args.summary
    rca_only = False if args.all_tickets else None          # None = REQUIRE_RCA setting (default true)
    try:
        while True:
            try:
                if ticket:                                   # fetch from Jira by ID
                    res = service.search_ticket(ticket, top_k=args.top_k, rca_only=rca_only)
                else:
                    if interactive:
                        jira_id = input("New Jira ID (e.g. CS-4400; Enter = fetch nothing): ").strip() or None
                        summary = input("Summary (optional, Enter to skip): ").strip() or None
                        description = read_multiline("Description:")
                        product = input("Product: ").strip() or None
                        if jira_id and not summary and not description:
                            res = service.search_ticket(jira_id, top_k=args.top_k, rca_only=rca_only)
                            jira_id = None
                    else:
                        jira_id, summary, product = args.jira_id, args.summary, args.product
                        if args.description_file:
                            with open(args.description_file, encoding="utf-8") as fh:
                                description = fh.read().strip()
                        else:
                            description = (args.description or "").strip()
                    if not interactive or summary or description:
                        if args.show_query_text:
                            src, text = build_embed_text(summary, description)
                            print(f"\n--- text embedded for the query ({src}) ---\n{text}\n---")
                        res = service.search_text(summary, description, product, jira_id, top_k=args.top_k,
                                                  rca_only=rca_only)
            except (TicketNotFound, EmptyTicket, ValueError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                if not interactive:
                    return 2
                continue
            if args.format == "json":
                rendered = json.dumps(res.to_dict(), indent=2, ensure_ascii=False, default=str)
                print(rendered)
                if args.save_dir:
                    out_dir = Path(args.save_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    name = re.sub(r"[^\w.-]", "_", res.query.get("jira_id") or datetime.now().strftime("query_%Y%m%d_%H%M%S"))
                    (out_dir / f"{name}.json").write_text(rendered + "\n", encoding="utf-8")
                    print(f"Saved: {out_dir / f'{name}.json'}", file=sys.stderr)
            else:
                _print_result(s, res, args.full)
            if not interactive:
                return 0
            if input("Search another issue? [y/N]: ").strip().lower() not in {"y", "yes"}:
                return 0
    finally:
        conn.close()


def cmd_evaluate(s: Settings, args) -> int:
    from datetime import date as _date

    from .evaluate import default_since, load_report_rows, run_eval
    from .report import write_eval_workbook

    since = _date.fromisoformat(args.since) if args.since else default_since(s)
    until = _date.fromisoformat(args.until) if args.until else None
    client = make_client(s)
    product_field_id, _ = resolve_fields(client, s)
    conn = open_db(s)
    try:
        require_embeddings(conn, s)
        run = run_eval(s, client, conn, make_embedder(s), product_field_id, since, until,
                       statuses=args.status, top_k=args.top_k)
        tickets = load_report_rows(conn, run.jira_ids, s.model.key)
        historical = conn.execute(f"SELECT count(*) AS n FROM {db.ISSUES_TABLE}").fetchone()["n"]
    finally:
        conn.close()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else Path("reports") / f"new_tickets_top{args.top_k}_{s.model.key}_{stamp}.xlsx"
    if out.exists():  # never overwrite a workbook that may already contain labels
        out = out.with_name(f"{out.stem}_{stamp}{out.suffix}")
    by_status = dict(sorted(run.by_status.items(), key=lambda kv: -kv[1]))
    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "historical_count": historical,
        "cutoff": s.jira_created_on_or_before.isoformat(), "historical_statuses": list(s.jira_statuses),
        "since": since.isoformat(), "until": until.isoformat() if until else None,
        "new_count": len(run.jira_ids), "by_status": by_status,
        "model": f"{s.model.label} ({s.model.key})", "threshold": s.similarity_threshold,
        "strong_threshold": s.model.strong_threshold,
        "above_threshold": sum(1 for t in tickets if t["matches"] and t["matches"][0]["similarity"] >= s.similarity_threshold),
    }
    path = write_eval_workbook(tickets, out, s.jira_base_url, args.top_k, meta, not_a_bug_status=s.jira_status)
    print(f"\nNew tickets created {since} to {until or 'today'}: {len(run.jira_ids)} "
          f"({', '.join(f'{k} {v}' for k, v in by_status.items())}), {len(run.skipped)} skipped")
    for key, reason in run.skipped:
        print(f"  skipped {key}: {reason}")
    print(f"Model {s.model.key}: searched against {historical} historical issues. Embedded {run.embedded} "
          f"(unchanged {run.unchanged}); top-{args.top_k} matches stored in table new_matches.")
    print(f"{meta['above_threshold']} of {len(run.jira_ids)} tickets have a match at or above the threshold "
          f"{s.similarity_threshold:.2f} (strong >= {s.model.strong_threshold:.2f}).")
    print(f"Workbook: {path.resolve()}\nCSV:      {path.with_suffix('.csv').resolve()}")
    return 0


def cmd_reembed(s: Settings, args) -> int:
    from .ingest import run_reembed

    conn = open_db(s)
    try:
        res = run_reembed(s, conn, make_embedder(s), force=args.force)
    finally:
        conn.close()
    print(f"\n[{s.model.key}] re-embed done: {res.embedded} embedded, {res.unchanged} already up to date, "
          f"{res.skipped} skipped, {res.total} total. (No Jira calls were made.)")
    return 0


def cmd_api(s: Settings, args) -> int:
    from .api import serve

    serve(s)
    return 0


def cmd_scheduler(s: Settings, args) -> int:
    from .sync import run_scheduler

    run_scheduler(s)
    return 0


def cmd_sync(s: Settings, args) -> int:
    from datetime import date as _date

    from .sync import run_once

    res = run_once(s, since=_date.fromisoformat(args.since) if args.since else None)
    print(f"\n[{s.model.key}] sync done ({res.window}): {res.fetched} tickets with RCA fetched, "
          f"{res.embedded} embedded (new/changed), {res.unchanged} unchanged, {len(res.skipped)} skipped.")
    for key, reason in res.skipped:
        print(f"  skipped {key}: {reason}")
    return 0


def cmd_models(s: Settings, args) -> int:
    counts: dict[str, int] = {}
    total = None
    try:
        conn = open_db(s)
        counts = {r["model"]: r["embedded"] for r in db.stats(conn)["models"]}
        total = conn.execute(f"SELECT count(*) AS n FROM {db.ISSUES_TABLE}").fetchone()["n"]
        conn.close()
    except db.DatabaseError as exc:
        print(f"(database not reachable: {exc})\n")
    print(f"{'model':<16} {'threshold':>9} {'strong':>7}  {'verified':<8} {'stored':>11}  Hugging Face id")
    for key, m in MODEL_PRESETS.items():
        stored = f"{counts.get(key, 0)}/{total}" if total is not None else "-"
        mark = "*" if key == s.model.key else " "
        print(f"{mark}{key:<15} {m.threshold:>9.2f} {m.strong_threshold:>7.2f}  {'yes' if m.verified else 'no':<8} "
              f"{stored:>11}  {m.hf_id}")
    if s.model.key not in MODEL_PRESETS:
        print(f"*{s.model.key:<15} {s.model.threshold:>9.2f} {s.model.strong_threshold:>7.2f}  custom   "
              f"{counts.get(s.model.key, 0)}/{total}  {s.model.hf_id}")
    print(f"\n* = default (EMBEDDING_MODEL). Threshold in use: {s.similarity_threshold:.2f}"
          + (" (from SIMILARITY_THRESHOLD)" if s.threshold_from_env is not None else " (model default)"))
    print("Thresholds apply to the rank-1 similarity; 'verified' = checked by hand (reports/final_reports/).")
    print("Add a model's vectors without Jira: python -m notbug reembed --model <key>")
    return 0


def cmd_stats(s: Settings, args) -> int:
    conn = open_db(s)
    st = db.stats(conn)
    conn.close()
    i = st["issues"]
    print(f"Stored issues:        {i['total']}")
    print(f"  embedded as summary + cleaned description: {i['summary_and_description']}")
    print(f"  embedded from summary only:                {i['summary_only']}")
    if i["old_format"]:
        print(f"  OLD format (description only) - run `reembed`: {i['old_format']}")
    print(f"Skipped issues:       {st['skipped']}")
    print(f"Distinct products:    {i['products']}")
    print(f"Created range:        {i['oldest']}  ->  {i['newest']}")
    print(f"Last synced:          {i['last_synced']}")
    print(f"\nEmbeddings per model (default: {s.model.key}):")
    for m in st["models"]:
        extra = f", {m['outdated']} outdated (run reembed --model {m['model']})" if m["outdated"] else ""
        print(f"  {m['model']:<16} {m['embedded']:>5} of {i['total']}{extra}")
    if not st["models"]:
        print("  (none yet - run ingest or reembed)")
    if st["by_status"]:
        print("\nBy status:")
        for row in st["by_status"]:
            print(f"  {row['n']:>5}  {row['status']}")
    if st["by_product"]:
        print("\nBy product:")
        for row in st["by_product"]:
            print(f"  {row['n']:>5}  {row['product']}")
    for r in st["runs"]:
        print(f"\nIngest run {r['run_key']}: {r['status']}, pages {r['pages_done']}, seen {r['issues_seen']}, "
              f"embedded {r['issues_embedded']}, unchanged {r['issues_unchanged']}, skipped {r['issues_skipped']}, "
              f"updated {r['updated_at']:%Y-%m-%d %H:%M}"
              + (f"\n  last error: {r['last_error']}" if r["last_error"] else ""))
    return 0


# --- entry point ------------------------------------------------------------------

def _model_arg(parser: argparse.ArgumentParser, threshold: bool = False) -> None:
    parser.add_argument("--model", help=f"embedding model: {', '.join(MODEL_PRESETS)} (or bge, qwen, arctic, gte); "
                                        "default EMBEDDING_MODEL from .env")
    if threshold:
        parser.add_argument("--threshold", type=float,
                            help="minimum similarity of the rank-1 match (default SIMILARITY_THRESHOLD or the "
                                 "model's tuned value; 0 = show everything)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="notbug", description="Find similar historical Jira issues (local, read-only).")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="verify Jira read access and the database")
    f = sub.add_parser("fields", help="list Jira fields (to find the Product field id)")
    f.add_argument("--search", help="filter by name/id substring, e.g. product")
    sub.add_parser("init-db", help="create tables")

    i = sub.add_parser("ingest", help="fetch historical issues (JIRA_STATUSES, <= cutoff), embed and store (resumable)")
    i.add_argument("--restart", action="store_true", help="ignore saved checkpoint and start from page 1")
    i.add_argument("--limit", type=int, help="stop after about N issues (resume later)")
    i.add_argument("--dry-run", action="store_true", help="show the first page as parsed; store nothing")
    i.add_argument("--prune-stale", action="store_true",
                   help="after a completed run, delete LOCAL rows whose Jira status/date no longer matches the JQL")
    _model_arg(i)

    q = sub.add_parser("search", help="find similar past tickets: `search CS-1234` fetches the ticket from Jira; "
                                      "or give --summary/--description; interactive without arguments")
    q.add_argument("ticket", nargs="?", help="Jira key to fetch and search, e.g. CS-1234")
    q.add_argument("--jira-id", help="with --summary/--description: the ticket's ID (excluded from results); "
                                     "alone: same as the positional ticket")
    q.add_argument("--description", help="description text")
    q.add_argument("--description-file", help="read the description from a file")
    q.add_argument("--product", help="product of the new issue")
    q.add_argument("--top-k", type=int, help="maximum number of matches (default TOP_K = 3)")
    q.add_argument("--format", choices=["text", "json"], default="text",
                   help="text (default): readable list; json: matches as JSON")
    q.add_argument("--save-dir", help="with --format json: also save each result to <dir>/<JIRA_ID>.json")
    q.add_argument("--same-product", action="store_true", help="only return issues whose product matches --product")
    q.add_argument("--full", action="store_true", help="with --format text: print full descriptions")
    q.add_argument("--summary", help="summary/title of the new issue (recommended)")
    q.add_argument("--show-query-text", action="store_true", help="print the cleaned text that is embedded")
    q.add_argument("--all-tickets", action="store_true",
                   help="also return past tickets without RCA (default: only tickets with RCA, see REQUIRE_RCA)")
    _model_arg(q, threshold=True)

    r = sub.add_parser("reembed", help="rebuild embeddings from stored summary+description (no Jira calls)")
    r.add_argument("--force", action="store_true", help="re-embed every issue even if unchanged")
    _model_arg(r)

    e = sub.add_parser("evaluate", help="search new tickets (created after the cutoff); write an Excel for review")
    e.add_argument("--since", help="new tickets created on/after YYYY-MM-DD (default: day after the cutoff)")
    e.add_argument("--until", help="new tickets created on/before YYYY-MM-DD (default: no end date)")
    e.add_argument("--status", action="append",
                   help="only new tickets in this status (repeatable; default: every status)")
    e.add_argument("--top-k", type=int, default=3)
    e.add_argument("--out", help="output .xlsx path (default reports/new_tickets_top3_<model>_<timestamp>.xlsx; "
                                 "never overwrites)")
    _model_arg(e, threshold=True)

    sub.add_parser("models", help="list embedding models, their thresholds and what is stored for each")
    sub.add_parser("api", help="run the HTTP API (API_HOST:API_PORT, default 0.0.0.0:8000)")
    sub.add_parser("scheduler", help="run the nightly RCA sync forever at SYNC_TIME (SYNC_TIMEZONE)")
    y = sub.add_parser("sync", help="run the nightly RCA sync once now (tickets updated since the last run)")
    y.add_argument("--since", help="instead: tickets updated on/after YYYY-MM-DD (e.g. a one-time backfill)")
    _model_arg(y)

    sub.add_parser("stats", help="show what is stored")
    return p


COMMANDS = {
    "check": cmd_check, "fields": cmd_fields, "init-db": cmd_init_db,
    "ingest": cmd_ingest, "search": cmd_search, "stats": cmd_stats, "reembed": cmd_reembed,
    "evaluate": cmd_evaluate, "models": cmd_models, "api": cmd_api, "scheduler": cmd_scheduler,
    "sync": cmd_sync,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S",
    )
    for noisy in ("urllib3", "sentence_transformers", "transformers", "huggingface_hub", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    try:
        settings = load_settings()
        if getattr(args, "model", None) or getattr(args, "threshold", None) is not None:
            settings = settings.with_model(getattr(args, "model", None), getattr(args, "threshold", None))
        if args.command == "search" and args.top_k is not None and not 1 <= args.top_k <= 50:
            raise ConfigError("--top-k must be between 1 and 50")
        return COMMANDS[args.command](settings, args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except (ConfigError, JiraError, db.DatabaseError, EmbeddingError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
