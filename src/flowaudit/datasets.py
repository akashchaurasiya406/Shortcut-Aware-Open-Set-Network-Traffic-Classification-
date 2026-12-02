"""Dataset adapters for the shortcut audit.

Every adapter returns a FlowData: numeric features X, labels y and optional
capture metadata (host, time, port) that must NEVER be used as model inputs except
in the deliberate 'as commonly published' baseline (ports/protocol columns).
"""
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external"
SEED = 42


@dataclass
class FlowData:
    name: str
    task: str
    X: pd.DataFrame                       # behavioural flow features (numeric)
    y: pd.Series
    ident: pd.DataFrame = None            # identifier columns papers often keep (ports, protocol)
    host: pd.Series = None                # capture host (source IP / device)
    time: pd.Series = None                # capture timestamp
    extractor: str = ""
    notes: list = field(default_factory=list)


def _sample(df, label, n, seed=SEED):
    if len(df) <= n:
        return df
    per = max(1, n // df[label].nunique())
    return df.sample(frac=1, random_state=seed).groupby(label, group_keys=False).head(per)


def _numeric(df, drop):
    X = df.drop(columns=[c for c in drop if c in df.columns])
    X = X.apply(pd.to_numeric, errors="coerce")
    return X.loc[:, X.notna().any()]


def _cic(df, label, name, task, extractor, n=None, notes=None):
    """CICFlowMeter-style frame with Src IP / Dst Port / Timestamp columns."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    if n:
        df = _sample(df, label, n)
    ts = pd.to_datetime(df["Timestamp"], errors="coerce", format="mixed", dayfirst=True) if "Timestamp" in df else None
    ident_cols = [c for c in ["Src Port", "Dst Port", "Protocol"] if c in df]
    drop = ["Flow ID", "Src IP", "Dst IP", "Timestamp", label] + ident_cols + [c for c in df.columns if c.startswith("Label")]
    return FlowData(name, task, _numeric(df, drop), df[label].astype(str).str.strip(),
                    ident=df[ident_cols].apply(pd.to_numeric, errors="coerce"),
                    host=df["Src IP"].astype(str) if "Src IP" in df else None, time=ts,
                    extractor=extractor, notes=notes or [])


# ---------------------------------------------------------------- adapters
def own():
    df = pd.read_csv(ROOT / "data" / "raw" / "Dataset.csv", low_memory=False)
    return _cic(df, "Label", "Own dataset (case study)", "6 protocol classes", "CICFlowMeter (two versions)",
                notes=["not public; used as the motivating case study"])


def _darknet_raw():
    d = pd.read_csv(EXT / "CIC-Darknet2020" / "Darknet.CSV", low_memory=False)
    d.columns = [c.strip() for c in d.columns[:-2]] + ["Label", "Label.1"]
    return d


def darknet_category():
    d = _darknet_raw()
    return _cic(d, "Label", "CIC-Darknet2020", "Tor / Non-Tor / VPN / NonVPN", "CICFlowMeter-V3")


def darknet_app():
    d = _darknet_raw()
    d["App"] = d["Label.1"].str.strip().str.lower().str.replace("_", "-")
    d = d.drop(columns=["Label"]).rename(columns={"App": "Label"})
    return _cic(d, "Label", "CIC-Darknet2020", "8 application categories", "CICFlowMeter-V3")


DOH_ID = ["SourceIP", "DestinationIP", "SourcePort", "DestinationPort", "TimeStamp", "Label"]


def _doh(files, n_per_file):
    parts = []
    with zipfile.ZipFile(EXT / "CIRA-CIC-DoHBrw-2020" / "CSVs" / "Total_CSVs.zip") as z:
        for name in files:
            with z.open(name) as f:
                d = pd.read_csv(f, nrows=600_000)
            parts.append(d.sample(min(len(d), n_per_file), random_state=SEED))
    return pd.concat(parts, ignore_index=True)


def _doh_frame(d, name, task):
    return FlowData(name, task, _numeric(d, DOH_ID), d["Label"].astype(str),
                    ident=d[["SourcePort", "DestinationPort"]].apply(pd.to_numeric, errors="coerce"),
                    host=d["SourceIP"].astype(str), time=pd.to_datetime(d["TimeStamp"], errors="coerce"),
                    extractor="DoHLyzer")


def doh_layer1():
    return _doh_frame(_doh(["l1-doh.csv", "l1-nondoh.csv"], 60_000), "CIRA-CIC-DoHBrw-2020", "DoH vs non-DoH")


def doh_layer2():
    return _doh_frame(_doh(["l2-benign.csv", "l2-malicious.csv"], 60_000), "CIRA-CIC-DoHBrw-2020", "benign vs malicious DoH")


def _arff(path):
    names, rows, data = [], [], False
    for line in open(path, encoding="utf-8", errors="ignore"):
        s = line.strip().rstrip(",")
        if not s:
            continue
        if s.upper().startswith("@ATTRIBUTE"):
            names.append(s.split()[1])
        elif s.upper().startswith("@DATA"):
            data = True
        elif data:
            rows.append(s.split(","))
    df = pd.DataFrame(rows, columns=names)
    lab = names[-1]
    X = df.drop(columns=lab).apply(pd.to_numeric, errors="coerce")
    return X, df[lab].str.strip()


def iscx_vpn():
    base = EXT / "ISCX VPN-nonVPN 2016"
    X, y = _arff(base / "Scenario B-ARFF" / "TimeBasedFeatures-Dataset-15s-AllinOne.arff")
    return FlowData("ISCX VPN-nonVPN 2016", "7 application categories (scenario B, 15 s)", X, y,
                    extractor="ISCXFlowMeter (time-based)",
                    notes=["released without IPs, ports or timestamps: host and time checks impossible"])


def _tor(scenario, task):
    d = pd.read_csv(EXT / "ISCX-Tor2016" / f"Scenario-{scenario}-merged_5s.csv", low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    ident = ["Source Port", "Destination Port", "Protocol"]
    return FlowData("ISCX-Tor2016", task, _numeric(d, ["Source IP", "Destination IP", "label"] + ident),
                    d["label"].astype(str).str.strip(), ident=d[ident].apply(pd.to_numeric, errors="coerce"),
                    host=d["Source IP"].astype(str), extractor="ISCXFlowMeter (5 s windows)",
                    notes=["released without timestamps: time checks impossible"])


def tor_a():
    return _tor("A", "Tor vs non-Tor (scenario A)")


def tor_b():
    return _tor("B", "8 Tor application categories (scenario B)")


VNAT_CATEGORY = {"youtube": "streaming", "vimeo": "streaming", "netflix": "streaming", "voip": "voip",
                 "skype-chat": "chat", "ssh": "command", "rdp": "command", "scp": "file_transfer",
                 "sftp": "file_transfer", "rsync": "file_transfer"}
FIRST_N = 10


def _stats(a, prefix):
    if len(a) == 0:
        return {f"{prefix}_{k}": 0.0 for k in ("max", "min", "mean", "std")}
    return {f"{prefix}_max": a.max(), f"{prefix}_min": a.min(), f"{prefix}_mean": a.mean(), f"{prefix}_std": a.std()}


def _vnat_features(ts, sz, dr):
    ts, sz, dr = np.asarray(ts, float), np.asarray(sz, float), np.asarray(dr, int)
    f, b = dr == 1, dr == 0
    dur = ts.max() - ts.min() if len(ts) > 1 else 0.0
    iat = np.diff(ts)
    row = {"n_fwd": f.sum(), "n_bwd": b.sum(), "bytes_fwd": sz[f].sum(), "bytes_bwd": sz[b].sum(), "duration": dur,
           "pkts_per_s": len(sz) / dur if dur > 0 else 0.0, "bytes_per_s": sz.sum() / dur if dur > 0 else 0.0}
    row |= _stats(sz, "len") | _stats(sz[f], "len_fwd") | _stats(sz[b], "len_bwd")
    row |= _stats(iat, "iat") | _stats(np.diff(ts[f]), "iat_fwd") | _stats(np.diff(ts[b]), "iat_bwd")
    signed = (np.where(dr[:FIRST_N] == 1, 1, -1) * sz[:FIRST_N]).tolist()
    row |= {f"first_{i}": (signed[i] if i < len(signed) else 0.0) for i in range(FIRST_N)}
    return row


def vnat():
    cache = EXT / "VNAT" / "vnat_flows.pkl"
    if cache.exists():
        d = pd.read_pickle(cache)
    else:
        raw = pd.read_hdf(EXT / "VNAT" / "VNAT_Dataframe_release_1.h5")
        feats = [_vnat_features(t, s, r) for t, s, r in zip(raw["timestamps"], raw["sizes"], raw["directions"])]
        d = pd.DataFrame(feats)
        d["file"] = raw["file_names"].values
        d["src_ip"] = raw["connection"].map(lambda c: c[0]).values
        d["src_port"] = raw["connection"].map(lambda c: c[1]).values
        d["dst_port"] = raw["connection"].map(lambda c: c[3]).values
        d["proto"] = raw["connection"].map(lambda c: c[4]).values
        d["start"] = pd.to_datetime(raw["timestamps"].map(lambda t: t[0]), unit="s").values
        app = d["file"].str.extract(r"^(?:non)?vpn_([a-z-]+)_")[0]
        d["vpn"] = d["file"].str.startswith("vpn_")
        d["Label"] = app.map(VNAT_CATEGORY)
        d = d[d["Label"].notna()].reset_index(drop=True)
        d.to_pickle(cache)
    feats = [c for c in d.columns if c not in ("file", "src_ip", "src_port", "dst_port", "proto", "start", "vpn", "Label")]
    X = d[feats].astype(float)
    return FlowData("VNAT (MIT Lincoln Lab)", "5 application categories", X, d["Label"],
                    ident=d[["src_port", "dst_port", "proto"]].astype(float),
                    host=d["file"].str.replace(r"\.pcap$", "", regex=True), time=d["start"],
                    extractor="own extraction from VNAT packet lists",
                    notes=["environment = capture session (pcap file), 165 sessions",
                           "features computed here from packet sizes/times/directions, incl. first-10 signed packet sizes"])


ADAPTERS = {
    "own": own,
    "darknet_cat": darknet_category,
    "darknet_app": darknet_app,
    "doh_l1": doh_layer1,
    "doh_l2": doh_layer2,
    "iscx_vpn": iscx_vpn,
    "tor_a": tor_a,
    "tor_b": tor_b,
    "vnat": vnat,
}



