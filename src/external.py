"""Loaders that map the public datasets onto our six classes.

Darknet2020 (CICFlowMeter-V3, same 83 columns as ours)
  Labels there are capture categories (Non-Tor / NonVPN / VPN / Tor) + application,
  not protocols. We derive protocol labels; the port is used ONLY to make the label,
  never as a feature:
    DNS   : Non-Tor/NonVPN, UDP, dst port 53
    HTTPS : Non-Tor/NonVPN, TCP, dst port 443
    SSH   : Non-Tor/NonVPN, TCP, dst port 22
    FTP   : Non-Tor/NonVPN, TCP, dst port 21
    VPN   : category VPN, excluding name-service ports (53, 5355, 137) that
            leaked outside the tunnel
    Tor   : category Tor -> used as a never-seen class in the open-set test
  The same Phase 1 cleaning (duplicates, per-row unit detection, rates) is applied.

DoHBrw-2020 (DoHLyzer, different extractor and feature names)
  Every flow is HTTPS on port 443 (DoH and ordinary HTTPS). Only a few features
  can be mapped to CICFlowMeter names -> tests a change of extraction tool.
"""
import zipfile

import numpy as np
import pandas as pd

from common import LABEL, RATE_COLS, ROOT, TIME_COLS

EXT = ROOT / "data" / "external"
DARKNET = EXT / "CIC-Darknet2020" / "Darknet.CSV"
DOH_ZIP = EXT / "CIRA-CIC-DoHBrw-2020" / "CSVs" / "Total_CSVs.zip"


def clean_cic(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the Phase 1 cleaning to any CICFlowMeter-style frame with a Label column."""
    from phase1_hygiene import detect_unit
    df = df.drop_duplicates().copy()
    df["meta_unit"] = detect_unit(df)
    df[TIME_COLS] = df[TIME_COLS].astype(float)
    us = df["meta_unit"] == "us"
    df.loc[us, TIME_COLS] = df.loc[us, TIME_COLS] / 1e6
    broken = df[["Idle Max", "Active Max"]].max(axis=1) > df["Flow Duration"] * 1.01 + 1e-6
    df.loc[broken, [c for c in TIME_COLS if c.startswith(("Idle", "Active"))]] = 0
    dur = df["Flow Duration"].replace(0, np.nan)
    nf, nb = df["Total Fwd Packet"], df["Total Bwd packets"]
    df["Flow Bytes/s"] = (df["Total Length of Fwd Packet"] + df["Total Length of Bwd Packet"]) / dur
    df["Flow Packets/s"] = (nf + nb) / dur
    df["Fwd Packets/s"] = nf / dur
    df["Bwd Packets/s"] = nb / dur
    df[RATE_COLS] = df[RATE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0)
    df["meta_host"] = df["Src IP"]
    return df


def load_darknet() -> pd.DataFrame:
    d = pd.read_csv(DARKNET, low_memory=False)
    d.columns = [c.strip() for c in d.columns[:-2]] + ["meta_category", "meta_app"]
    d = d.drop(columns=["Flow ID"])
    port, proto = d["Dst Port"], d["Protocol"]
    plain = d["meta_category"].isin(["Non-Tor", "NonVPN"])
    lab = pd.Series(pd.NA, index=d.index, dtype="object")
    lab[plain & (proto == 17) & (port == 53)] = "DNS"
    lab[plain & (proto == 6) & (port == 443)] = "HTTPS"
    lab[plain & (proto == 6) & (port == 22)] = "SSH"
    lab[plain & (proto == 6) & (port == 21)] = "FTP"
    lab[(d["meta_category"] == "VPN") & ~port.isin([53, 5355, 137])] = "VPN"
    lab[d["meta_category"] == "Tor"] = "Tor"
    d[LABEL] = lab
    d = d[d[LABEL].notna()]
    d["Bwd URG Flags"] = d.get("Bwd URG Flags", 0)
    return clean_cic(d)


# DoHLyzer -> CICFlowMeter name mapping (only features with the same meaning)
DOH_MAP = {
    "Duration": "Flow Duration",
    "FlowBytesSent": "Total Length of Fwd Packet",
    "FlowBytesReceived": "Total Length of Bwd Packet",
    "PacketLengthMean": "Packet Length Mean",
    "PacketLengthStandardDeviation": "Packet Length Std",
    "PacketLengthVariance": "Packet Length Variance",
}


def load_doh(n_per_file=40_000, seed=42) -> pd.DataFrame:
    parts = []
    with zipfile.ZipFile(DOH_ZIP) as z:
        for name in ["l1-doh.csv", "l1-nondoh.csv"]:
            with z.open(name) as f:
                d = pd.read_csv(f, usecols=list(DOH_MAP) + ["Label"], nrows=400_000)
            parts.append(d.sample(min(len(d), n_per_file), random_state=seed))
    d = pd.concat(parts, ignore_index=True)
    d["meta_doh"] = d.pop("Label")
    d = d.rename(columns=DOH_MAP)
    d[LABEL] = "HTTPS"
    return d.replace([np.inf, -np.inf], np.nan).dropna()
