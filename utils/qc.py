'''
Does each EMG trial belong to the behaviour trial it is labelled with?

Time matching (utils/alignment_audit) only says that a trigger happened when a
.dat trial happened. This checks the signals: if the labels are right, the
chord of a trial can be read off its hold-window muscle pattern. For each
subject-day, chords are decoded block by block with leave-one-block-out
cross-validation (prewhitened nearest centroid on log hold EMG, correct trials
of the 8 four-finger chords). A block with wrong labels — e.g. EMG from a
different block — decodes at chance (1/8) even when its neighbours decode well.
'''
import numpy as np
import pandas as pd

from utils.preprocess import U_HOLD_COLS


def _whitener(R, shrink=.1):
    S = np.cov(R, rowvar=False)
    S = (1 - shrink) * S + shrink * np.diag(np.diag(S))
    w, V = np.linalg.eigh(S)
    return V @ np.diag(1 / np.sqrt(w)) @ V.T


def block_decoding(df, label_col='chordID'):
    '''
        df: trials of one subject-day (s{sn}.csv rows) with u_hold columns.
        Returns one row per held-out block: accuracy, n trials.
    '''
    d = df[(df.correct == 1) & df.role.isin(['trained', 'untrained'])].dropna(subset=U_HOLD_COLS)
    X = np.log(d[U_HOLD_COLS].to_numpy(float))
    y = d[label_col].to_numpy()
    bn = d['BN'].to_numpy()
    rows = []
    for b in np.unique(bn):
        tr, te = bn != b, bn == b
        classes = np.unique(y[tr])
        mu = np.vstack([X[tr][y[tr] == c].mean(0) for c in classes])
        R = X[tr] - mu[np.searchsorted(classes, y[tr])]
        W = _whitener(R)
        dist = (((X[te] @ W)[:, None, :] - (mu @ W)[None]) ** 2).sum(-1)
        pred = classes[np.argmin(dist, axis=1)]
        rows.append(dict(BN=int(b), n=int(te.sum()), acc=float((pred == y[te]).mean())))
    return pd.DataFrame(rows)
