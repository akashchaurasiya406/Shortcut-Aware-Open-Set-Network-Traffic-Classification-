"""Run FlowAudit on every available dataset and write a report card.
Usage (from Work/):  python -m src.flowaudit.run_audit [name ...]
Output: results/flowaudit/<name>.json, report_card.csv, report_card.txt
"""
import json
import sys
import time

import pandas as pd

from .audit import audit
from .datasets import ADAPTERS, ROOT

OUT = ROOT / "results" / "flowaudit"
OUT.mkdir(parents=True, exist_ok=True)


def main(names):
    for name in names:
        t = time.time()
        try:
            fd = ADAPTERS[name]()
            rep = audit(fd)
        except Exception as e:  # keep going for the other datasets
            print(f"[{name}] FAILED: {e!r}", flush=True)
            continue
        json.dump(rep, open(OUT / f"{name}.json", "w"), indent=1, default=str)
        a = rep["accuracy"]
        print(f"[{name}] {rep['dataset']} – {rep['task']}: {rep['flows']:,} flows; "
              f"as published {a['as_published']:.3f} → worst honest {a['worst_honest']:.3f} "
              f"(inflation {a['inflation']:+.3f}) [{time.time() - t:.0f}s]", flush=True)
    card()


def card():
    rows, lines = [], []
    for f in sorted(OUT.glob("*.json")):
        r = json.load(open(f))
        a = r["accuracy"]
        row = {"id": f.stem, "dataset": r["dataset"], "task": r["task"], "extractor": r["extractor"], "flows": r["flows"],
               **{x["code"]: x["severity"] for x in r["findings"]},
               "as_published": a.get("as_published"), "random_clean": a.get("random_clean"),
               "host_disjoint": a.get("host_disjoint"), "time_forward": a.get("time_forward"),
               "worst_honest": a.get("worst_honest"), "inflation": a.get("inflation")}
        rows.append(row)
        lines.append(f"\n=== {r['dataset']} – {r['task']} ({r['flows']:,} flows, extractor {r['extractor']})")
        for x in r["findings"]:
            lines.append(f"  [{x['severity']:4s}] {x['code']} {x['check']}: {x['value']}  – {x['detail']}")
        lines.append("  accuracy: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in a.items()))
    pd.DataFrame(rows).round(3).to_csv(OUT / "report_card.csv", index=False)
    (OUT / "report_card.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:] or list(ADAPTERS))
