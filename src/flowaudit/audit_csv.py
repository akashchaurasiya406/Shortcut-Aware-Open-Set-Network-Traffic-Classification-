"""Run FlowAudit on ANY flow dataset given as CSV file(s) - no code changes needed.

Usage (from the Work/ folder, with the virtual environment active):
    python -m src.flowaudit.audit_csv <file.csv | folder> [options]

Examples
    python -m src.flowaudit.audit_csv data/new/flows.csv
    python -m src.flowaudit.audit_csv data/new/ --label "Traffic Type" --name mydata
    python -m src.flowaudit.audit_csv data/new/flows.csv --host "Source IP" --time "Timestamp" --sample 50000

Column roles are detected automatically (common CICFlowMeter / ISCXFlowMeter / DoHLyzer names);
override any of them with the options below. Everything that is not the label, host, time, an
identifier (IP, port, protocol, flow id) or non-numeric becomes a behavioural feature.

Output (does NOT change the thesis report card):
    results/flowaudit/custom/<name>.json   all findings + accuracy
    results/flowaudit/custom/<name>.txt    the same as readable text (also printed on screen)
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .audit import audit
from .datasets import ROOT, FlowData

OUT = ROOT / "results" / "flowaudit" / "custom"

LABEL_NAMES = ["label", "class", "category", "traffic type", "target", "app", "application", "y"]
HOST_NAMES = ["src ip", "source ip", "sourceip", "src_ip", "srcip", "src addr", "source address"]
TIME_NAMES = ["timestamp", "time stamp", "start time", "starttime", "start", "time", "date"]
ID_WORDS = ["flow id", "flow_id", "flowid", "dst ip", "destination ip", "destinationip", "dst_ip", "dstip"]
# alternative spellings -> names used by the extractor checks E1 / E2
ALIASES = {"Idle Max": ["idle max", "idle_max"], "Flow Duration": ["flow duration", "flow_duration", "duration"],
           "Flow Packets/s": ["flow packets/s", "flow pkts/s", "flow_pkts_s", "flow packets per second"],
           "Total Fwd Packet": ["total fwd packet", "total fwd packets", "tot fwd pkts", "total_fwd_packets"],
           "Total Bwd packets": ["total bwd packets", "total backward packets", "tot bwd pkts", "total_bwd_packets"]}


def find(cols, wanted, given=None):
    if given:
        if given not in cols:
            raise SystemExit(f"Column '{given}' not found. Available: {list(cols)[:30]} ...")
        return given
    low = {c.lower().strip(): c for c in cols}
    for w in wanted:
        if w in low:
            return low[w]
    return None


def load(path, sample, label_col):
    p = Path(path)
    files = sorted(p.glob("*.csv")) if p.is_dir() else [p]
    if not files:
        raise SystemExit(f"No CSV files found at {path}")
    parts = []
    for f in files:
        d = pd.read_csv(f, low_memory=False, encoding_errors="replace")
        d.columns = [c.strip() for c in d.columns]
        d["__file__"] = f.stem
        parts.append(d)
        print(f"  read {f.name}: {len(d):,} rows, {d.shape[1] - 1} columns")
    d = pd.concat(parts, ignore_index=True)
    lab = find(d.columns, LABEL_NAMES, label_col)
    if lab is None:
        raise SystemExit("Could not find the label column; give it with --label \"<column name>\"")
    d = d[d[lab].notna()]
    if sample and len(d) > sample:   # keep every class, up to an equal share each
        per = max(1, sample // d[lab].nunique())
        d = d.sample(frac=1, random_state=42).groupby(lab, group_keys=False).head(per)
        print(f"  sampled {len(d):,} flows ({per:,} max per class)")
    return d, lab, len(files)


def build(d, lab, args):
    cols = list(d.columns)
    host = find(cols, HOST_NAMES, args.host)
    tcol = find(cols, TIME_NAMES, args.time)
    port_cols = [c for c in cols if "port" in c.lower()] + [c for c in cols if c.lower().strip() in ("protocol", "proto")]
    if args.ports is not None:
        port_cols = [c.strip() for c in args.ports.split(",") if c.strip()]
    id_cols = [c for c in cols if c.lower().strip() in ID_WORDS] + [c for c in (args.drop or "").split(",") if c.strip()]
    drop = set([lab, "__file__"] + port_cols + id_cols + [c for c in (host, tcol) if c])
    X = d.drop(columns=[c for c in drop if c in d]).apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]
    ren = {}
    for std, alts in ALIASES.items():
        if std not in X:
            hit = next((c for c in X.columns if c.lower().strip() in alts), None)
            if hit:
                ren[hit] = std
    X = X.rename(columns=ren)
    ts = None
    if tcol:
        ts = pd.to_datetime(d[tcol], errors="coerce", format="mixed", dayfirst=args.dayfirst)
        if ts.notna().mean() < 0.5:   # numbers: try Unix seconds
            ts = pd.to_datetime(pd.to_numeric(d[tcol], errors="coerce"), unit="s", errors="coerce")
    hosts = d[host].astype(str) if host else (d["__file__"] if args.host_from_file else None)
    ident = d[port_cols].apply(pd.to_numeric, errors="coerce") if port_cols else None
    print(f"  label: {lab} ({d[lab].nunique()} classes) | host: {host or ('file name' if hosts is not None else 'none')} | "
          f"time: {tcol or 'none'} | identifiers: {port_cols or 'none'} | features: {X.shape[1]}")
    if ren:
        print(f"  renamed for extractor checks: {ren}")
    return FlowData(args.name, args.task or f"classify '{lab}'", X, d[lab].astype(str).str.strip(),
                    ident=ident, host=hosts, time=ts, extractor=args.extractor)


def main():
    ap = argparse.ArgumentParser(description="FlowAudit on any CSV flow dataset")
    ap.add_argument("path", help="CSV file or folder of CSV files")
    ap.add_argument("--name", help="short name for the output files (default: file/folder name)")
    ap.add_argument("--task", help="description of the task, e.g. 'VPN vs non-VPN'")
    ap.add_argument("--label", help="label column (auto-detected if omitted)")
    ap.add_argument("--host", help="capture-host column, e.g. 'Src IP' (auto-detected)")
    ap.add_argument("--host-from-file", action="store_true", help="use each CSV file as one capture session/host")
    ap.add_argument("--time", help="timestamp column (auto-detected)")
    ap.add_argument("--dayfirst", action="store_true", help="dates are written day/month/year")
    ap.add_argument("--ports", help="comma-separated identifier columns (default: every column containing 'port' + Protocol)")
    ap.add_argument("--drop", help="comma-separated extra columns to ignore")
    ap.add_argument("--extractor", default="unknown", help="tool that made the features, e.g. CICFlowMeter-V3")
    ap.add_argument("--sample", type=int, default=150_000, help="max flows to use (default 150000; 0 = all)")
    args = ap.parse_args()
    args.name = args.name or Path(args.path).stem.replace(" ", "_")

    t = time.time()
    print(f"FlowAudit on {args.path}")
    d, lab, nfiles = load(args.path, args.sample, args.label)
    fd = build(d, lab, args)
    rep = audit(fd)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(OUT / f"{args.name}.json", "w"), indent=1, default=str)
    a = rep["accuracy"]
    lines = [f"\n=== {rep['dataset']} – {rep['task']} ({rep['flows']:,} flows, {rep['classes']} classes, "
             f"{rep['features']} features, extractor {rep['extractor']})", "", "CHECKS"]
    for x in rep["findings"]:
        lines.append(f"  [{x['severity']:4s}] {x['code']} {x['check']}: {x['value']}  – {x['detail']}")
    lines += ["", "ACCURACY (Random Forest, macro-F1)"]
    names = {"as_published": "as published (random split, all columns)", "random_clean": "random split, duplicates + identifiers removed",
             "host_disjoint": "unseen hosts", "time_forward": "later traffic (time-forward)", "worst_honest": "worst honest test",
             "inflation": "INFLATION (as published - worst honest)"}
    for k, v in a.items():
        if k in names:
            lines.append(f"  {names[k]:48s} {v:.3f}" if isinstance(v, float) and v == v else f"  {names[k]:48s} not testable")
    fails = [x["code"] for x in rep["findings"] if x["severity"] == "FAIL"]
    lines += ["", f"FAILED CHECKS: {', '.join(fails) if fails else 'none'}",
              f"Saved: {OUT / (args.name + '.json')}  ({time.time() - t:.0f} s)"]
    text = "\n".join(lines)
    (OUT / f"{args.name}.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
