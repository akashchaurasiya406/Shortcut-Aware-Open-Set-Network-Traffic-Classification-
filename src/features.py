"""Phase 5 - Environment-invariant features (objective O3).

Idea: keep what the protocol decides (packet sizes, direction balance, the
shape of timing, flag usage per packet) and drop what the environment decides
(absolute durations and rates -> link speed / RTT / extractor units; TCP initial
window -> operating system; header totals -> flow length).

First-N-packet sizes and directions need the PCAPs and will be added after
re-extraction (Phase 4/5 with the guide's PCAPs or the lab re-capture).
"""
import numpy as np
import pandas as pd

EPS = 1e-9

# Size features are set by the protocol messages -> kept as they are.
SIZE_COLS = [
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Packet Length Min", "Packet Length Max", "Packet Length Mean", "Packet Length Std",
    "Average Packet Size",
]
FLAG_COLS = ["FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
             "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count"]

# Environment-dependent: dropped from the invariant set.
ENV_COLS = ["FWD Init Win Bytes", "Bwd Init Win Bytes"]


def cv(std, mean):
    return std / (mean + EPS)


def invariant_features(df: pd.DataFrame) -> pd.DataFrame:
    nf, nb = df["Total Fwd Packet"], df["Total Bwd packets"]
    n = nf + nb
    bf, bb = df["Total Length of Fwd Packet"], df["Total Length of Bwd Packet"]
    dur = df["Flow Duration"]

    X = pd.DataFrame(index=df.index)
    for c in SIZE_COLS:
        X[c] = df[c]

    # direction balance
    X["fwd_pkt_share"] = nf / (n + EPS)
    X["fwd_byte_share"] = bf / (bf + bb + EPS)
    X["bwd_fwd_pkt_ratio"] = np.log1p(nb) - np.log1p(nf)
    X["bwd_fwd_byte_ratio"] = np.log1p(bb) - np.log1p(bf)
    X["fwd_payload_pkt_share"] = df["Fwd Act Data Pkts"] / (nf + EPS)

    # flow size (log scale so it is less sensitive to capture length)
    X["log_packets"] = np.log1p(n)
    X["log_bytes"] = np.log1p(bf + bb)

    # header overhead per packet (IP/TCP options), not header totals
    X["fwd_hdr_per_pkt"] = df["Fwd Header Length"] / (nf + EPS)
    X["bwd_hdr_per_pkt"] = df["Bwd Header Length"] / (nb + EPS)
    X["fwd_seg_size_min"] = df["Fwd Seg Size Min"]

    # timing SHAPE, not absolute time
    X["flow_iat_cv"] = cv(df["Flow IAT Std"], df["Flow IAT Mean"])
    X["fwd_iat_cv"] = cv(df["Fwd IAT Std"], df["Fwd IAT Mean"])
    X["bwd_iat_cv"] = cv(df["Bwd IAT Std"], df["Bwd IAT Mean"])
    X["iat_max_share"] = df["Flow IAT Max"] / (dur + EPS)
    X["iat_min_over_mean"] = df["Flow IAT Min"] / (df["Flow IAT Mean"] + EPS)
    X["fwd_iat_share"] = df["Fwd IAT Total"] / (dur + EPS)
    X["bwd_iat_share"] = df["Bwd IAT Total"] / (dur + EPS)
    X["idle_share"] = df["Idle Max"] / (dur + EPS)

    # flags per packet
    for c in FLAG_COLS:
        X[c.replace(" Count", "") + " per pkt"] = df[c] / (n + EPS)
    X["fwd_psh_per_pkt"] = df["Fwd PSH Flags"] / (nf + EPS)

    return X.replace([np.inf, -np.inf], np.nan).fillna(0)


def feature_sets(df: pd.DataFrame, cleaned_cols: list[str]) -> dict[str, pd.DataFrame]:
    """The feature sets compared in Phase 6."""
    base = df[cleaned_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    return {
        "cleaned (all 75)": base,
        "cleaned - init window": base.drop(columns=[c for c in ENV_COLS if c in base]),
        "invariant": invariant_features(df),
    }
