"""POC: compare embedding models on the same historical / new tickets, using the manual labels.

NO Jira calls: all ticket text comes from the local database (historical_issues, new_issues),
exactly the cleaned "summary + description" text the Qwen run embedded.

    .venv/bin/python -m poc.compare_models embed --models bge-m3,arctic-l-v2,gte-large-v1.5
    .venv/bin/python -m poc.compare_models report
    .venv/bin/python -m poc.compare_models verify-sheet --models gte-large-v1.5
    .venv/bin/python -m poc.compare_models to-db --models bge-m3

embed         embeds historical + new tickets with each model -> poc/cache/<model>/ (resumable)
to-db         copies cached vectors into the app database, so `notbug search --model <key>` works at once
report        working files in reports/model_poc/ (raw_<model>.csv, metrics_<model>.csv, model_comparison.*)
verify-sheet  reports/final_reports/manual_labels/verify_<model>.xlsx: that model's top 3 for you to check,
              reusing every label you already gave (Qwen CSV + other filled verify sheets)
Final results: `python -m poc.final_reports` (see poc/final_reports.py).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from notbug import db
from notbug.clean import clean_summary, clean_text
from notbug.config import MODEL_PRESETS, PROJECT_ROOT, load_settings

log = logging.getLogger("poc")

OUT = PROJECT_ROOT / "reports" / "model_poc"
CACHE = PROJECT_ROOT / "poc" / "cache"
LABELS_DIR = PROJECT_ROOT / "reports" / "final_reports" / "manual_labels"   # your manual labels (inputs)
LABELS_CSV = LABELS_DIR / "jira_tickets_qwen_embedding.csv"
PAIRS_CSV = OUT / "pairs_to_verify.csv"
MAX_SEQ = 2048          # same cap for every model (Qwen ran with 2048)
CHUNK = 128             # docs per cached chunk (resumable)
TOP_K = 3


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    hf_id: str
    query_prompt: str | None = None   # prefix / instruction for the new-ticket (query) side
    doc_prompt: str | None = None
    trust_remote_code: bool = False
    from_db: bool = False             # Qwen: reuse the vectors the app already stored


# Same models as the app (notbug.config.MODEL_PRESETS). Qwen was embedded by the app itself, so its
# vectors are read from the database; the others are embedded here and cached in poc/cache/<key>/.
REFERENCE_MODEL = "qwen3-0.6b"
MODELS: dict[str, ModelSpec] = {
    k: ModelSpec(k, m.label, m.hf_id, query_prompt=m.query_prompt, doc_prompt=m.doc_prompt,
                 trust_remote_code=m.trust_remote_code, from_db=(k == REFERENCE_MODEL))
    for k, m in MODEL_PRESETS.items()
}


# ----------------------------------------------------------------------------- data

# The verified comparison used the history created on/before this day. The nightly sync keeps adding
# newer tickets to historical_issues; they are left out here so the final reports stay reproducible.
POC_HISTORY_CUTOFF = "2026-09-30"


def load_tickets(conn):
    """Historical (<= POC_HISTORY_CUTOFF) + new tickets; rows carry the reference model's (Qwen) vectors."""
    db.init_schema(conn)
    hist = conn.execute(
        f"""SELECT h.jira_id, h.summary, h.description, h.product, h.status, h.embedded_text, e.embedding
            FROM {db.ISSUES_TABLE} h LEFT JOIN issue_embeddings e ON e.jira_id = h.jira_id AND e.model = %s
            WHERE h.created_at < (%s::date + 1) ORDER BY h.jira_id""",
        (REFERENCE_MODEL, POC_HISTORY_CUTOFF)).fetchall()
    new = conn.execute(
        """SELECT n.jira_id, n.summary, n.description, n.product, n.status, n.embedded_text, e.embedding
           FROM new_issues n LEFT JOIN new_issue_embeddings e ON e.jira_id = n.jira_id AND e.model = %s
           ORDER BY n.jira_id""", (REFERENCE_MODEL,)).fetchall()
    return hist, new


def load_labels() -> tuple[dict[str, str], dict[str, str]]:
    """jira_id -> 'Similar' | 'Not Similar' | 'N/A' | ''   and   jira_id -> free-text note (rank hints)."""
    labels, notes = {}, {}
    with LABELS_CSV.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    col = next(k for k in rows[0] if k and "manual" in k.lower())
    for r in rows:
        labels[r["new_jira_id"]] = (r.get(col) or "").strip()
        notes[r["new_jira_id"]] = " ".join(v for k, v in r.items() if not k and v).strip()
    return labels, notes


def load_pair_labels() -> dict[tuple[str, str], bool]:
    """Extra labels from pairs_to_verify.csv (same_issue = Yes/No), if the user filled any."""
    out: dict[tuple[str, str], bool] = {}
    if PAIRS_CSV.exists():
        with PAIRS_CSV.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                v = (r.get("same_issue") or "").strip().lower()
                if v in {"yes", "y", "similar"}:
                    out[(r["new_jira_id"], r["candidate_jira_id"])] = True
                elif v in {"no", "n", "not similar"}:
                    out[(r["new_jira_id"], r["candidate_jira_id"])] = False
    return out


# ----------------------------------------------------------------------------- embedding

def _load_model(spec: ModelSpec):
    import torch
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(spec.hf_id, device="cpu", trust_remote_code=spec.trust_remote_code,
                            model_kwargs={"dtype": torch.float32})
    m.max_seq_length = MAX_SEQ
    return m


def _encode(model, texts: list[str], prompt: str | None) -> np.ndarray:
    kw = {"prompt": prompt} if prompt else {}
    return np.asarray(model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False, **kw),
                      dtype=np.float32)


def embed_model(spec: ModelSpec, hist, new) -> None:
    """Embed all historical docs (chunked, resumable) and all new-ticket queries for one model."""
    d = CACHE / spec.key
    d.mkdir(parents=True, exist_ok=True)
    texts = [h["embedded_text"] or "" for h in hist]
    sig = hashlib.sha256(("\n".join(h["jira_id"] for h in hist) + "\x00" + "\n".join(texts)).encode()).hexdigest()
    meta_path = d / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()).get("sig") != sig:
        log.warning("%s: historical texts changed since the cache was built - rebuilding", spec.key)
        for p in d.glob("docs_*.npy"):
            p.unlink()
    meta_path.write_text(json.dumps({"sig": sig, "hf_id": spec.hf_id, "max_seq": MAX_SEQ}))

    model = None
    n_chunks = (len(texts) + CHUNK - 1) // CHUNK
    t0 = time.time()
    for i in range(n_chunks):
        p = d / f"docs_{i:04d}.npy"
        if p.exists():
            continue
        model = model or _load_model(spec)
        np.save(p, _encode(model, texts[i * CHUNK:(i + 1) * CHUNK], spec.doc_prompt))
        done = i + 1
        rate = (time.time() - t0) / max(1, sum(1 for j in range(done) if (d / f"docs_{j:04d}.npy").exists()))
        log.info("%s: docs chunk %d/%d saved (~%.0fs/chunk)", spec.key, done, n_chunks, rate)

    q_path = d / "queries.npz"
    q_ids = [n["jira_id"] for n in new]
    if not q_path.exists() or list(np.load(q_path)["ids"]) != q_ids:
        model = model or _load_model(spec)
        np.savez(q_path, ids=np.array(q_ids), vecs=_encode(model, [n["embedded_text"] or "" for n in new],
                                                         spec.query_prompt))
        log.info("%s: %d queries embedded", spec.key, len(q_ids))
    log.info("%s: embeddings complete (%.1f min)", spec.key, (time.time() - t0) / 60)


def _vec(v) -> np.ndarray:
    return np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, dtype=np.float32)


def vectors(spec: ModelSpec, hist, new) -> tuple[np.ndarray, np.ndarray] | None:
    if spec.from_db:
        if any(h["embedding"] is None for h in hist) or any(n["embedding"] is None for n in new):
            return None
        return (np.stack([_vec(h["embedding"]) for h in hist]), np.stack([_vec(n["embedding"]) for n in new]))
    d = CACHE / spec.key
    n_chunks = (len(hist) + CHUNK - 1) // CHUNK
    paths = [d / f"docs_{i:04d}.npy" for i in range(n_chunks)]
    if not all(p.exists() for p in paths) or not (d / "queries.npz").exists():
        return None
    q = np.load(d / "queries.npz")
    if list(q["ids"]) != [n["jira_id"] for n in new]:
        return None
    return np.concatenate([np.load(p) for p in paths]), q["vecs"]


# ----------------------------------------------------------------------------- results + metrics

def top_matches(H: np.ndarray, Q: np.ndarray, hist, new, k: int = TOP_K) -> dict[str, list[dict]]:
    sims = Q @ H.T
    hist_ids = [h["jira_id"] for h in hist]
    out = {}
    for qi, n in enumerate(new):
        order = np.argsort(-sims[qi])
        res = []
        for hi in order:
            if hist_ids[hi] == n["jira_id"]:
                continue
            h = hist[hi]
            res.append({"jira_id": h["jira_id"], "similarity": float(sims[qi, hi]), "status": h["status"],
                        "summary": h["summary"]})
            if len(res) == k:
                break
        out[n["jira_id"]] = res
    return out


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def confusion(scores: dict[str, float], truth: dict[str, bool], t: float) -> dict:
    tp = sum(1 for j, y in truth.items() if y and scores[j] >= t)
    fp = sum(1 for j, y in truth.items() if not y and scores[j] >= t)
    P = sum(truth.values())
    fn, tn = P - tp, len(truth) - P - fp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / P if P else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(threshold=round(t, 4), flagged=tp + fp, tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec,
                f1=f1, accuracy=(tp + tn) / len(truth) if truth else 0.0)


def threshold_table(scores, truth, grid) -> list[dict]:
    return [confusion(scores, truth, t) for t in grid]


def best_by(rows: list[dict], key, cond=lambda r: True) -> dict | None:
    ok = [r for r in rows if cond(r)]
    return max(ok, key=key) if ok else None


# ----------------------------------------------------------------------------- report

def build_report(models: list[ModelSpec]) -> None:
    settings = load_settings()
    conn = db.connect(settings.database_url)
    hist, new = load_tickets(conn)
    conn.close()
    labels, notes = load_labels()
    pair_labels = load_pair_labels()
    newmap = {n["jira_id"]: n for n in new}
    OUT.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, list[dict]]] = {}
    for spec in models:
        v = vectors(spec, hist, new)
        if v is None:
            log.warning("%s: embeddings not ready - skipped in the report (run `embed` first)", spec.key)
            continue
        results[spec.key] = top_matches(v[0], v[1], hist, new)
    if "qwen3-0.6b" not in results:
        sys.exit("Qwen vectors not available from the database")
    qwen = results["qwen3-0.6b"]

    # sanity: our Qwen top-3 must equal the CSV you labelled
    with LABELS_CSV.open(encoding="utf-8-sig") as fh:
        csv_ids = {r["new_jira_id"]: [x.strip() for x in (r.get("match_ids") or "").split(",") if x.strip()]
                   for r in csv.DictReader(fh)}
    mism = [j for j, ids in csv_ids.items() if ids and {m["jira_id"] for m in qwen.get(j, [])} != set(ids)]
    if mism:
        log.warning("Qwen top-3 differs from the labelled CSV for %d tickets: %s", len(mism), mism[:10])

    truth = {j: (lab == "Similar") for j, lab in labels.items() if lab in ("Similar", "Not Similar") and j in newmap}
    skipped = {j: lab for j, lab in labels.items() if j in newmap and lab not in ("Similar", "Not Similar")}

    # known exact matches: rank hints in your notes ("second one", "last one") + Yes pairs
    rank_hint = {"first": 1, "second": 2, "last": 3, "third": 3}
    known_match: dict[str, set[str]] = {}
    for j, note in notes.items():
        for word, rk in rank_hint.items():
            if word in note.lower() and j in qwen and len(qwen[j]) >= rk:
                known_match.setdefault(j, set()).add(qwen[j][rk - 1]["jira_id"])
    for (j, c), yes in pair_labels.items():
        if yes:
            known_match.setdefault(j, set()).add(c)

    # ---------- per model: raw csv + metrics
    summary_rows, all_tables = [], {}
    for spec in models:
        if spec.key not in results:
            continue
        res = results[spec.key]
        own = load_model_labels(spec.key) if not spec.from_db else None
        tm = {j: ((own[j] == "Similar") if own and j in own else y) for j, y in truth.items()}
        label_source = (f"own top-3 checked ({sum(1 for j in truth if j in own)}/{len(truth)})" if own
                        else ("your labels" if spec.from_db else "Qwen's labels (not checked)"))
        scores = {j: res[j][0]["similarity"] for j in res}
        _write_raw(spec, res, newmap, labels, qwen)

        grid = sorted({round(x, 2) for x in np.arange(0.30, 0.99, 0.01)})
        table = threshold_table(scores, tm, grid)
        all_tables[spec.key] = table
        _write_csv(OUT / f"metrics_{spec.key}.csv", table)

        pos = [scores[j] for j, y in tm.items() if y]
        neg = [scores[j] for j, y in tm.items() if not y]
        fine = threshold_table(scores, tm, sorted(set(scores[j] for j in tm)))
        bf1 = best_by(fine, key=lambda r: (r["f1"], r["precision"]))
        p80 = best_by(fine, key=lambda r: r["recall"], cond=lambda r: r["precision"] >= 0.80 and r["flagged"] >= 3)
        r90 = best_by(fine, key=lambda r: r["precision"], cond=lambda r: r["recall"] >= 0.90)
        # equal volume: each model flags its N most confident tickets (N = Qwen's count at 0.70 / 0.76 / 0.80)
        ranked = sorted(tm, key=lambda j: -scores[j])
        vol = {n: sum(tm[j] for j in ranked[:n]) for n in (14, 26, 38)}

        # retrieval agreement with what you verified
        sim_ids = [j for j, y in tm.items() if y]
        overlap_any = sum(1 for j in sim_ids if {m["jira_id"] for m in res[j]} & {m["jira_id"] for m in qwen[j]})
        avg_overlap = np.mean([len({m["jira_id"] for m in res[j]} & {m["jira_id"] for m in qwen[j]}) / TOP_K
                               for j in tm])
        km = [j for j in known_match if j in tm]
        km_hit = sum(1 for j in km if known_match[j] & {m["jira_id"] for m in res[j]})
        # fully verified hit@3: Qwen-labelled pairs + your extra pair labels
        verified, unknown, hits = 0, 0, 0
        for j, y in tm.items():
            ids = [m["jira_id"] for m in res[j]]
            if any(pair_labels.get((j, c)) for c in ids) or (known_match.get(j, set()) & set(ids)):
                verified += 1; hits += 1; continue
            q_ids = {m["jira_id"] for m in qwen[j]}
            # every candidate judged? (in Qwen's list -> judged by the ticket label only if label is Not Similar)
            judged = all(((c in q_ids) and not y) or ((j, c) in pair_labels) for c in ids)
            if spec.key == "qwen3-0.6b":
                verified += 1; hits += int(y)
            elif judged:
                verified += 1
            else:
                unknown += 1

        summary_rows.append(dict(
            model=spec.label, key=spec.key, labels=label_source,
            auc=auc(pos, neg),
            mean_sim_similar=float(np.mean(pos)), mean_sim_not=float(np.mean(neg)),
            separation=float(np.mean(pos) - np.mean(neg)),
            bestf1_threshold=bf1["threshold"], bestf1_f1=bf1["f1"], bestf1_precision=bf1["precision"],
            bestf1_recall=bf1["recall"], bestf1_flagged=bf1["flagged"],
            p80_threshold=p80["threshold"] if p80 else None, p80_recall=p80["recall"] if p80 else 0.0,
            r90_threshold=r90["threshold"] if r90 else None, r90_precision=r90["precision"] if r90 else 0.0,
            top14_similar=vol[14], top26_similar=vol[26], top38_similar=vol[38],
            similar_overlap_with_qwen=overlap_any, similar_total=len(sim_ids), avg_top3_overlap=float(avg_overlap),
            known_match_found=km_hit, known_match_total=len(km),
            hit3_verified=hits, verified=verified, unverified=unknown,
        ))

    _write_pairs(results, truth, qwen, newmap, pair_labels)
    decision = _decide(summary_rows)
    _write_workbook(summary_rows, all_tables, results, truth, labels, newmap, decision, len(skipped))
    _write_markdown(summary_rows, decision, len(truth), sum(truth.values()), len(skipped), len(hist), len(new))
    print((OUT / "model_comparison.md").read_text())


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def _write_raw(spec, res, newmap, labels, qwen) -> None:
    rows = []
    for j, ms in sorted(res.items(), key=lambda kv: -kv[1][0]["similarity"]):
        n = newmap[j]
        q_ids = {m["jira_id"] for m in qwen[j]}
        rows.append({
            "new_jira_id": j, "new_status (now)": n["status"] or "", "product": n["product"] or "",
            "new_summary": clean_summary(n["summary"]), "new_description": clean_text(n["description"])[:900],
            "max_similarity": round(ms[0]["similarity"], 4),
            "top_matches (id - similarity - status)": "\n".join(
                f"{m['jira_id']} - {m['similarity']:.3f} - {m['status'] or '?'}" for m in ms),
            "match summaries": "\n".join(f"{i}. {m['jira_id']}: {clean_summary(m['summary'])}"
                                         for i, m in enumerate(ms, 1)),
            "top1_status": ms[0]["status"] or "",
            "Not a bug in top 3": sum(1 for m in ms if (m["status"] or "").lower() == "not a bug"),
            "gap top1-top2": round(ms[0]["similarity"] - ms[1]["similarity"], 4) if len(ms) > 1 else "",
            "match_ids": ", ".join(m["jira_id"] for m in ms),
            "same_as_qwen_top3": len({m["jira_id"] for m in ms} & q_ids),
            "Manual-Verification": labels.get(j, ""),
        })
    _write_csv(OUT / f"raw_{spec.key}.csv", rows)


def _write_pairs(results, truth, qwen, newmap, pair_labels) -> None:
    """Pairs that some other model put in its top 3 but Qwen did not - only these need a new label."""
    pairs: dict[tuple[str, str], dict] = {}
    for key, res in results.items():
        if key == "qwen3-0.6b":
            continue
        for j in truth:
            q_ids = {m["jira_id"] for m in qwen[j]}
            for m in res[j]:
                if m["jira_id"] in q_ids:
                    continue
                p = pairs.setdefault((j, m["jira_id"]), {
                    "new_jira_id": j, "new_label_with_qwen": "Similar" if truth[j] else "Not Similar",
                    "new_summary": clean_summary(newmap[j]["summary"]),
                    "candidate_jira_id": m["jira_id"], "candidate_status": m["status"] or "",
                    "candidate_summary": clean_summary(m["summary"]), "found_by": set(),
                })
                p["found_by"].add(key)
    rows = []
    for (j, c), p in sorted(pairs.items()):
        prev = pair_labels.get((j, c))
        rows.append({**p, "found_by": ", ".join(sorted(p["found_by"])),
                     "same_issue": "" if prev is None else ("Yes" if prev else "No")})
    if rows:
        _write_csv(PAIRS_CSV, rows)


def _decide(rows: list[dict]) -> dict:
    """Rank on what the labels support: AUC (score separates Similar from Not Similar),
    best F1, and how many Similar tickets each model puts in its 26 most confident."""
    def norm(vals):
        lo, hi = min(vals), max(vals)
        return [0.5 if hi == lo else (v - lo) / (hi - lo) for v in vals]
    a = norm([r["auc"] for r in rows])
    f = norm([r["bestf1_f1"] for r in rows])
    v = norm([r["top26_similar"] for r in rows])
    for r, x, y, z in zip(rows, a, f, v):
        r["score"] = 0.5 * x + 0.3 * y + 0.2 * z
    ranked = sorted(rows, key=lambda r: -r["score"])
    return {"ranked": [r["key"] for r in ranked], "winner": ranked[0]["model"], "winner_key": ranked[0]["key"]}


def _pct(x):
    return f"{x:.0%}"


def _write_markdown(rows, decision, n_lab, n_pos, n_skip, n_hist, n_new) -> None:
    by = {r["key"]: r for r in rows}
    order = decision["ranked"]
    L = [f"# Embedding model POC\n",
         f"- Historical tickets searched: **{n_hist}**; new tickets: **{n_new}**",
         f"- Labelled tickets used: **{n_lab}** ({n_pos} Similar, {n_lab - n_pos} Not Similar); skipped (N/A or blank): {n_skip}",
         "- Same cleaned text (summary + description), same 2048-token cap, top 3 per ticket, no Jira calls.\n",
         "## Results (ranked)\n",
         "| Rank | Model | Labels used | AUC | Avg max sim Similar / Not | Best-F1 threshold | Precision | Recall | F1 | Similar in its 26 most confident | Similar tickets sharing a top-3 ID with Qwen |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, k in enumerate(order, 1):
        r = by[k]
        L.append(f"| {i} | {r['model']} | {r['labels']} | {r['auc']:.3f} | {r['mean_sim_similar']:.3f} / {r['mean_sim_not']:.3f} | "
                 f"{r['bestf1_threshold']:.3f} | {_pct(r['bestf1_precision'])} | {_pct(r['bestf1_recall'])} | "
                 f"{r['bestf1_f1']:.2f} | {r['top26_similar']} / 26 | "
                 f"{r['similar_overlap_with_qwen']} / {r['similar_total']} |")
    L += ["", f"**Decision: {decision['winner']}** (weighted: 50% AUC, 30% best F1, 20% Similar in top-26).", "",
          "Caveat: the labels judge Qwen's top 3. A 'Not Similar' ticket may have a real match that another model "
          "found, which these numbers count against it - so they slightly favour Qwen. Label `pairs_to_verify.csv` "
          "(only the pairs Qwen never showed you) and re-run `report` for a fully fair comparison."]
    (OUT / "model_comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _write_workbook(rows, tables, results, truth, labels, newmap, decision, n_skip) -> None:
    from openpyxl import Workbook
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.styles import Alignment, Font, PatternFill

    hdr_fill, hdr_font = PatternFill("solid", fgColor="1F3864"), Font(bold=True, color="FFFFFF")
    win_fill = PatternFill("solid", fgColor="E2EFDA")
    wrap = Alignment(wrap_text=True, vertical="top")

    def header(ws, names, widths):
        for i, (n, w) in enumerate(zip(names, widths), 1):
            c = ws.cell(row=1, column=i, value=n)
            c.fill, c.font, c.alignment = hdr_fill, hdr_font, Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[c.column_letter].width = w
        ws.row_dimensions[1].height = 45
        ws.freeze_panes = "B2"

    wb = Workbook()
    ws = wb.active
    ws.title = "Comparison"
    by = {r["key"]: r for r in rows}
    cols = [("Rank", 6), ("Model", 30), ("AUC (higher = scores separate Similar vs Not)", 14),
            ("Avg max sim - Similar", 11), ("Avg max sim - Not Similar", 11), ("Separation", 10),
            ("Best-F1 threshold", 10), ("Precision @best F1", 10), ("Recall @best F1", 10), ("Best F1", 8),
            ("Flagged @best F1", 9), ("Threshold for precision>=80%", 11), ("Recall at precision>=80%", 11),
            ("Threshold for recall>=90%", 11), ("Precision at recall>=90%", 11),
            ("Similar in 14 most confident", 10), ("Similar in 26 most confident", 10),
            ("Similar in 38 most confident", 10),
            ("Similar tickets sharing a top-3 ID with Qwen", 12), ("Avg top-3 overlap with Qwen", 10),
            ("Known exact match found (from your notes)", 12), ("Overall score", 9)]
    header(ws, [c for c, _ in cols], [w for _, w in cols])
    for i, k in enumerate(decision["ranked"], 2):
        r = by[k]
        vals = [i - 1, r["model"], r["auc"], r["mean_sim_similar"], r["mean_sim_not"], r["separation"],
                r["bestf1_threshold"], r["bestf1_precision"], r["bestf1_recall"], r["bestf1_f1"], r["bestf1_flagged"],
                r["p80_threshold"], r["p80_recall"], r["r90_threshold"], r["r90_precision"],
                r["top14_similar"], r["top26_similar"], r["top38_similar"],
                f"{r['similar_overlap_with_qwen']}/{r['similar_total']}", r["avg_top3_overlap"],
                f"{r['known_match_found']}/{r['known_match_total']}", r["score"]]
        for c, v in enumerate(vals, 1):
            cell = ws.cell(row=i, column=c, value=v)
            if i == 2:
                cell.fill = win_fill
        for c in (3, 4, 5, 6, 7, 10, 12, 14, 22):
            ws.cell(row=i, column=c).number_format = "0.000"
        for c in (8, 9, 13, 15, 20):
            ws.cell(row=i, column=c).number_format = "0%"
    n = len(rows) + 1
    ws.conditional_formatting.add(f"C2:C{n}", ColorScaleRule(start_type="min", start_color="F8696B",
                                                             end_type="max", end_color="63BE7B"))
    notes = [
        f"DECISION: {decision['winner']}  (overall score = 50% AUC + 30% best F1 + 20% Similar in its 26 most confident).",
        f"Labelled tickets: {len(truth)} ({sum(truth.values())} Similar / {len(truth) - sum(truth.values())} Not Similar); "
        f"N/A or blank skipped: {n_skip}.",
        "Each model has its own similarity scale (e.g. BGE-M3 scores run higher than Qwen), so compare AUC, F1 and "
        "the 'N most confident' columns - not raw thresholds. Use each model's own best threshold.",
        "'N most confident' = if every model flags the same number of tickets (14 / 26 / 38 = what Qwen flags at "
        "0.80 / 0.76 / 0.70), how many of them are Similar.",
        "Caveat: Manual-Verification judges Qwen's top 3. Other models' new candidates are listed in "
        "pairs_to_verify.csv - mark them Yes/No and re-run the report for a fully fair hit@3.",
    ]
    for i, t in enumerate(notes, n + 2):
        ws.cell(row=i, column=1, value=t).alignment = wrap
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=15)
        ws.row_dimensions[i].height = 30
    ws.cell(row=n + 2, column=1).font = Font(bold=True, size=12)

    # thresholds per model
    for k in decision["ranked"]:
        t = wb.create_sheet(f"Thr {k}"[:31])
        names = ["threshold", "flagged", "TP", "FP", "FN", "TN", "precision", "recall", "F1", "accuracy"]
        header(t, names, [10] * len(names))
        for i, r in enumerate([r for r in tables[k] if r["flagged"] > 0], 2):
            for c, key in enumerate(["threshold", "flagged", "tp", "fp", "fn", "tn", "precision", "recall", "f1",
                                     "accuracy"], 1):
                cell = t.cell(row=i, column=c, value=r[key])
                if key in ("precision", "recall", "accuracy"):
                    cell.number_format = "0%"
                elif key in ("f1", "threshold"):
                    cell.number_format = "0.00" if key == "threshold" else "0.000"

    # per-ticket side by side
    p = wb.create_sheet("Per ticket")
    keys = decision["ranked"]
    names = ["new_jira_id", "Manual-Verification", "new_summary"]
    for k in keys:
        names += [f"{k} max sim", f"{k} top 3"]
    header(p, names, [12, 12, 40] + [10, 30] * len(keys))
    order = sorted(newmap, key=lambda j: (labels.get(j, "") not in ("Similar", "Not Similar"), labels.get(j, ""), j))
    for i, j in enumerate(order, 2):
        vals = [j, labels.get(j, ""), clean_summary(newmap[j]["summary"])]
        for k in keys:
            ms = results[k][j]
            vals += [round(ms[0]["similarity"], 4),
                     "\n".join(f"{m['jira_id']} - {m['similarity']:.3f} - {m['status'] or '?'}" for m in ms)]
        for c, v in enumerate(vals, 1):
            p.cell(row=i, column=c, value=v).alignment = wrap
        p.row_dimensions[i].height = 48

    wb.save(OUT / "model_comparison.xlsx")


# ----------------------------------------------------------------------------- cli

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="poc.compare_models")
    ap.add_argument("command", choices=["embed", "report", "verify-sheet", "to-db"])
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated keys: " + ", ".join(MODELS))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("urllib3", "sentence_transformers", "transformers", "huggingface_hub", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    specs = [MODELS[k.strip()] for k in args.models.split(",") if k.strip()]
    if args.command == "embed":
        settings = load_settings()
        conn = db.connect(settings.database_url)
        hist, new = load_tickets(conn)
        conn.close()
        for spec in specs:
            if spec.from_db:
                log.info("%s: using the vectors already stored by the app", spec.key)
                continue
            log.info("%s: embedding %d historical + %d new tickets", spec.key, len(hist), len(new))
            embed_model(spec, hist, new)
        return 0
    if args.command == "to-db":
        for spec in specs:
            if not spec.from_db:
                copy_cache_to_db(spec)
        return 0
    if args.command == "verify-sheet":
        for spec in specs:
            if not spec.from_db:
                write_verify_sheet(spec.key)
        return 0
    build_report(specs)
    return 0



# ----------------------------------------------------------------------------- per-model verification sheet

def copy_cache_to_db(spec: ModelSpec) -> None:
    """Copy this model's cached vectors into issue_embeddings / new_issue_embeddings (app database),
    so `notbug search --model <key>` and `evaluate --model <key>` work without re-embedding."""
    from notbug.ingest import text_hash
    settings = load_settings()
    conn = db.connect(settings.database_url)
    hist, new = load_tickets(conn)
    d = CACHE / spec.key
    texts = [h["embedded_text"] or "" for h in hist]
    sig = hashlib.sha256(("\n".join(h["jira_id"] for h in hist) + "\x00" + "\n".join(texts)).encode()).hexdigest()
    meta = d / "meta.json"
    if not meta.exists() or json.loads(meta.read_text()).get("sig") != sig:
        sys.exit(f"{spec.key}: cache missing or built from older ticket text - run `embed --models {spec.key}` first")
    v = vectors(spec, hist, new)
    if v is None:
        sys.exit(f"{spec.key}: embeddings incomplete - run `embed --models {spec.key}` first")
    H, Q = v
    hashes = {r["jira_id"]: r for r in conn.execute(
        f"SELECT jira_id, content_hash, embedded_source, embedded_text FROM {db.ISSUES_TABLE}")}
    new_hashes = {r["jira_id"]: r["content_hash"] for r in conn.execute("SELECT jira_id, content_hash FROM new_issues")}
    with conn.transaction():
        for h, vec in zip(hist, H):
            r = hashes[h["jira_id"]]
            # the cache was built from exactly this embedded_text (signature checked above)
            db.save_embedding(conn, spec.key, h["jira_id"], text_hash(r["embedded_source"], r["embedded_text"]), vec)
        for n, vec in zip(new, Q):
            db.save_embedding(conn, spec.key, n["jira_id"], new_hashes[n["jira_id"]], vec, table="new_issue_embeddings")
    cov = db.model_coverage(conn, spec.key)
    conn.close()
    print(f"{spec.key}: {cov['embedded']}/{cov['total']} historical + {len(new)} new-ticket vectors copied to the "
          f"database ({cov['outdated']} outdated). Try: python -m notbug search --model {spec.key}")


def verify_path(key: str) -> Path:
    return LABELS_DIR / f"verify_{key}.xlsx"


def write_verify_sheet(key: str) -> None:
    """One row per labelled ticket whose top 3 under `key` cannot be decided from what you already checked
    (Qwen's top 3 via the CSV + every other model's filled verify sheet). Decidable rows are pre-filled."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    settings = load_settings()
    conn = db.connect(settings.database_url)
    hist, new = load_tickets(conn)
    conn.close()
    histmap = {h["jira_id"]: h for h in hist}
    newmap = {n["jira_id"]: n for n in new}
    labels, notes = load_labels()
    spec = MODELS[key]
    v_m = vectors(spec, hist, new)
    if v_m is None:
        sys.exit(f"{key}: embeddings not ready - run `embed --models {key}` first")
    res = top_matches(*v_m, hist, new)

    # what you already checked: Qwen (CSV) + any other model with a filled verify sheet
    refs: dict[str, tuple[str, dict[str, list[str]], dict[str, str]]] = {}
    refs["qwen3-0.6b"] = ("Qwen", {j: [m["jira_id"] for m in ms]
                                   for j, ms in top_matches(*vectors(MODELS["qwen3-0.6b"], hist, new), hist, new).items()},
                          labels)
    for k, other in MODELS.items():
        if k in (key, "qwen3-0.6b"):
            continue
        own, v = load_model_labels(k), vectors(other, hist, new)
        if own and v is not None:
            refs[k] = (other.label, {j: [m["jira_id"] for m in ms] for j, ms in top_matches(*v, hist, new).items()},
                       own)
    ref_names = " + ".join(r[0] for r in refs.values())

    rank_hint = {"first": 1, "second": 2, "last": 3, "third": 3}
    q_top = refs["qwen3-0.6b"][1]
    todo, auto = [], []
    seen_by: dict[str, dict[str, list[str]]] = {}      # j -> candidate -> [model names that showed it]
    not_same: dict[str, set[str]] = {}
    maybe: dict[str, set[str]] = {}
    for j in sorted(newmap):
        lab = labels.get(j, "")
        if lab not in ("Similar", "Not Similar"):
            continue
        m_ids = [m["jira_id"] for m in res[j]]
        same = {q_top[j][rk - 1] for w, rk in rank_hint.items() if w in notes.get(j, "").lower() and len(q_top[j]) >= rk}
        ns, mb, sb = set(), set(), {}
        for name, tops, labs in refs.values():
            for c in tops[j]:
                sb.setdefault(c, []).append(name)
            (ns if labs.get(j) == "Not Similar" else mb).update(tops[j])
        mb -= ns
        not_same[j], maybe[j], seen_by[j] = ns, mb, sb
        same_set = next(((name, labs[j]) for name, tops, labs in refs.values()
                         if set(tops[j]) == set(m_ids) and labs.get(j) in ("Similar", "Not Similar")), None)
        if same & set(m_ids):
            auto.append((j, "Similar", f"your note says {', '.join(sorted(same))} matched, and {spec.label} also has it"))
        elif all(c in ns for c in m_ids):
            auto.append((j, "Not Similar", f"all 3 already checked as NOT the same issue ({ref_names})"))
        elif same_set:
            auto.append((j, same_set[1], f"same 3 tickets as {same_set[0]} -> your {same_set[0]} label"))
        else:
            todo.append(j)

    hdr_fill, hdr_font = PatternFill("solid", fgColor="1F3864"), Font(bold=True, color="FFFFFF")
    new_font, seen_font = Font(bold=True, color="C00000"), Font(color="7F7F7F")
    maybe_font = Font(bold=True, color="1F4E79")
    yellow, wrap = PatternFill("solid", fgColor="FFF2CC"), Alignment(wrap_text=True, vertical="top")

    wb = Workbook()
    ws = wb.active
    ws.title = "To check"
    cols = [("new_jira_id", 12), ("your labels so far", 14), ("new ticket: summary + description", 60)]
    for i in (1, 2, 3):
        cols.append((f"{spec.label} match {i}", 46))
    cols += [(f"{spec.label} verification (pick)", 16), ("notes", 24), ("what to look at", 30)]
    for c, (name, w) in enumerate(cols, 1):
        cell = ws.cell(row=1, column=c, value=name)
        cell.fill, cell.font, cell.alignment = hdr_fill, hdr_font, Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[cell.column_letter].width = w
    ws.row_dimensions[1].height = 40
    ws.freeze_panes = "D2"
    dv = DataValidation(type="list", formula1='"Similar,Not Similar"', allow_blank=True)
    ws.add_data_validation(dv)
    pick_col = 7

    for r, j in enumerate(todo, 2):
        n = newmap[j]
        desc = clean_text(n["description"])
        ws.cell(row=r, column=1, value=j).hyperlink = f"{settings.jira_base_url}/browse/{j}" if settings.jira_base_url else None
        ws.cell(row=r, column=2, value="\n".join(f"{name}: {labs.get(j, '')}" for name, _, labs in refs.values()))
        ws.cell(row=r, column=3, value=f"{clean_summary(n['summary'])}\n\n{desc[:700]}{' …' if len(desc) > 700 else ''}")
        n_new = n_maybe = 0
        for i, m in enumerate(res[j]):
            c_id = m["jira_id"]
            h = histmap[c_id]
            by = "/".join(seen_by[j].get(c_id, []))
            if c_id in not_same[j]:
                tag, font = f"(already seen in {by} - NOT the same issue)", seen_font
            elif c_id in maybe[j]:
                tag, font = f"(seen in {by} - ticket was Similar there: may be the match)", maybe_font
                n_maybe += 1
            else:
                tag, font = "NEW - not seen before", new_font
                n_new += 1
            hd = clean_text(h["description"])
            txt = (f"{tag}\n{c_id} - {m['similarity']:.3f} - {m['status'] or '?'}\n"
                   f"{clean_summary(h['summary'])}\n\n{hd[:450]}{' …' if len(hd) > 450 else ''}")
            cell = ws.cell(row=r, column=4 + i, value=txt)
            cell.font = font
            if settings.jira_base_url:
                cell.hyperlink = f"{settings.jira_base_url}/browse/{c_id}"
        parts = []
        if n_new:
            parts.append(f"{n_new} red NEW candidate(s) - check them")
        if n_maybe:
            parts.append(f"{n_maybe} blue candidate(s) from a ticket you marked Similar - is it the matching one?")
        hint = "; ".join(parts) + " - Grey ones are already known NOT the same issue - skip them. If none match, pick Not Similar."
        ws.cell(row=r, column=9, value=hint)
        dv.add(ws.cell(row=r, column=pick_col))
        ws.cell(row=r, column=pick_col).fill = yellow
        ws.cell(row=r, column=8).fill = yellow
        for c in range(1, 10):
            ws.cell(row=r, column=c).alignment = wrap
        ws.row_dimensions[r].height = 190

    a = wb.create_sheet("Auto-filled")
    for c, (name, w) in enumerate([("new_jira_id", 12), (f"{spec.label} verification", 16), ("why", 80)], 1):
        cell = a.cell(row=1, column=c, value=name)
        cell.fill, cell.font = hdr_fill, hdr_font
        a.column_dimensions[cell.column_letter].width = w
    for r, (j, lab, why) in enumerate(auto, 2):
        for c, v in enumerate((j, lab, why), 1):
            a.cell(row=r, column=c, value=v)

    h = wb.create_sheet("How to use", 0)
    h.column_dimensions["A"].width = 120
    for i, t in enumerate([
        f"Checking {spec.label}'s top 3 for {len(todo)} tickets (what you already checked: {ref_names})",
        "",
        f"Same rule as before: if ANY of {spec.label}'s 3 matches is the same issue -> Similar, otherwise Not Similar.",
        f"Grey '(already seen ... NOT the same issue)' = you rejected it before ({ref_names}) - skip it.",
        "Blue '(seen ... may be the match)' = shown to you on a ticket you marked Similar - it may be the one that matched.",
        "Red 'NEW - not seen before' = no model showed you this ticket yet - read it.",
        "Column 'your labels so far' shows what you picked for the same ticket with the other models.",
        f"Pick in the yellow '{spec.label} verification' column. Every ID is a Jira link.",
        f"{len(auto)} other labelled tickets were filled in automatically (sheet 'Auto-filled'). N/A tickets stay skipped.",
        "When done, save this file (keep the name) and ask for the final reports to be re-run.",
    ], 1):
        c = h.cell(row=i, column=1, value=t)
        c.alignment = Alignment(wrap_text=True)
        if i == 1:
            c.font = Font(bold=True, size=13)
    wb.active = 1
    out = verify_path(key)
    if out.exists():
        out = out.with_name(f"{out.stem}_{time.strftime('%Y%m%d_%H%M%S')}{out.suffix}")
        log.warning("verify file exists; not overwriting - wrote %s", out)
    wb.save(out)
    print(f"{len(todo)} tickets to check, {len(auto)} auto-filled -> {out}")


def load_model_labels(key: str) -> dict[str, str] | None:
    """Labels for this model's own top 3 from verify_<key>.xlsx (checked + auto-filled), if any were filled."""
    p = verify_path(key)
    if not p.exists():
        return None
    from openpyxl import load_workbook
    wb = load_workbook(p, data_only=True)
    out: dict[str, str] = {}
    ws = wb["To check"]
    hdr = [c.value for c in ws[1]]
    pick = next(i for i, v in enumerate(hdr) if v and "verification" in str(v).lower())
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] and row[pick] in ("Similar", "Not Similar"):
            out[row[0]] = row[pick]
    filled = len(out)
    for row in wb["Auto-filled"].iter_rows(min_row=2, values_only=True):
        if row[0] and row[1] in ("Similar", "Not Similar"):
            out[row[0]] = row[1]
    return out if filled else None


if __name__ == "__main__":
    raise SystemExit(main())
