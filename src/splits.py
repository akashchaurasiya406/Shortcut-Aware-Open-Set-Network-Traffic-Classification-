"""Evaluation splits for the honest benchmark (Phase 3, reused in Phases 6-8).

Each function returns (train_index, test_index, description).

random       : 70/30 stratified random split (what most papers report).
time_forward : inside every class, train on the earliest 70% of flows and test on
               the latest 30% -> the model must work on traffic recorded later.
unseen_host  : for every class with a secondary host (>=100 flows), the class's
               secondary hosts go to test only; training sees only its main host.
unseen_day   : for every class recorded on >=2 days, its last day goes to test only.

Cross-dataset (train on ours, test on ISCX/DoHBrw/Darknet) is added once the public
datasets are in data/external/.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import LABEL, SEED


def random_split(df):
    tr, te = train_test_split(df.index, test_size=0.3, stratify=df[LABEL], random_state=SEED)
    return tr, te, "random 70/30"


def time_forward(df, frac=0.7):
    order = df.sort_values("Timestamp")
    rank = order.groupby(LABEL).cumcount() / order.groupby(LABEL)[LABEL].transform("size")
    tr = order.index[rank < frac]
    te = order.index[rank >= frac]
    return tr, te, "time-forward (earliest 70% -> latest 30%, per class)"


def unseen_host(df, min_flows=100):
    test_mask = pd.Series(False, index=df.index)
    for cls, g in df.groupby(LABEL):
        vc = g["meta_host"].value_counts()
        other = vc.index[1:][vc.iloc[1:] >= min_flows]
        test_mask |= (df[LABEL] == cls) & df["meta_host"].isin(other)
    # also drop the tiny secondary hosts from training so they never leak
    main = df.groupby(LABEL)["meta_host"].agg(lambda s: s.value_counts().index[0])
    train_mask = ~test_mask & (df["meta_host"] == df[LABEL].map(main))
    return df.index[train_mask], df.index[test_mask], "unseen host (train on each class's main host)"


def unseen_day(df):
    test_mask = pd.Series(False, index=df.index)
    for cls, g in df.groupby(LABEL):
        days = sorted(g["meta_day"].unique())
        if len(days) >= 2:
            test_mask |= (df[LABEL] == cls) & (df["meta_day"] == days[-1])
    return df.index[~test_mask], df.index[test_mask], "unseen day (last capture day of each multi-day class)"


ALL_SPLITS = [random_split, time_forward, unseen_host, unseen_day]
