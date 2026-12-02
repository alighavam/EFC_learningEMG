'''
EMG ↔ behaviour alignment by wall-clock time.

Pairing EMG file EFC_learningEMG_{sn}_{BN}.csv with behaviour block BN by file
name is only correct if one EMG recording was started per behaviour block and no
block was ever restarted or renumbered. In this dataset that is not always true
(s100 day 5: block 7 was aborted and rerun, shifting EMG files 08-11 by one
block; s101 day 1: the folder holds renamed copies of the day-5 recordings).

So trials are matched by time instead:

  EMG:        header "Date/Time" (recording start, 1 s resolution) + trigger
              rise times (DIO rise at WAIT_PLAN onset).
  behaviour:  .dat DateTime, written once per trial at trial end, i.e.
              plan + exec + feedback after the trigger rise.

For each EMG file the clock offset between the two PCs is estimated as the
median (expected − observed) over its triggers, and every trigger that sits
within TOL_S of that offset is assigned to the nearest behaviour trial of the
cleaned .dat. Files whose triggers do not line up with any cleaned trial
(aborted / rerun blocks, recordings from another day) get no trials.
'''
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from utils import emg_functions

FS_TRIGGER = 2222.2222
MAX_OFFSET_S = 4.0    # |PC clock offset| accepted for a file
TOL_S = 1.5           # per-trigger tolerance around the file's offset
MIN_MATCH_FRAC = .8   # share of a file's triggers that must line up


def read_emg_header_time(fpath):
    with open(fpath, 'r', errors='replace') as f:
        lines = [next(f) for _ in range(3)]
    stamp = lines[1].split(',', 1)[1].strip()
    length = float(lines[2].split(',', 1)[1].strip())
    return datetime.strptime(stamp, '%Y-%m-%d %I:%M:%S %p'), length


def read_trigger_edges(fpath, fs_trigger=FS_TRIGGER):
    '''Trigger rise / fall times (s from recording start). Columns are found by
    name: the sensor order (and the trigger's position) differs between files.'''
    header = pd.read_csv(fpath, skiprows=5, nrows=1, header=None).iloc[0]
    header = [str(h).strip() for h in header]
    i_t, i_v = header.index('Analog 1 Time Series (s)'), header.index('Analog 1 (V)')
    d = pd.read_csv(fpath, skiprows=8, header=None, usecols=[i_t, i_v], low_memory=False)
    t = pd.to_numeric(d[i_t], errors='coerce').to_numpy()
    v = pd.to_numeric(d[i_v], errors='coerce').to_numpy()
    n = int(np.sum(~np.isnan(t)))
    t, v = t[:n], v[:n]
    rise, fall = emg_functions.find_trigger_rise_edge(v, fs_trigger)
    return t[rise], t[fall]


def load_dat(path):
    d = pd.read_table(path)
    d = d.loc[:, ~d.columns.astype(str).str.startswith('Unnamed')]
    d['DateTime'] = pd.to_datetime(d['DateTime'], format='%d-%m-%Y,%H:%M:%S')
    # DateTime is written at trial end: rise = end − (plan + exec + feedback)
    dur = (d['planTime'] + d['execMaxTime'] + d['feedbackTime']) / 1000.0
    d['expected_rise'] = d['DateTime'] - pd.to_timedelta(dur, unit='s')
    return d


def match_file(fpath, dat):
    '''
        Match the triggers of one EMG file to trials of the cleaned .dat.

        Returns (summary dict, DataFrame of matched triggers with columns
        trig_idx, BN, TN, residual_s).
    '''
    t0, length = read_emg_header_time(fpath)
    rise, fall = read_trigger_edges(fpath)
    summary = dict(emg_start=t0, emg_len_s=length, n_trig=len(rise),
                   offset_s=np.nan, n_matched=0, BN=np.nan, n_block_trials=np.nan,
                   status='no triggers')
    empty = pd.DataFrame(columns=['trig_idx', 'BN', 'TN', 'residual_s', 't_rise', 't_fall'])
    if len(rise) == 0:
        return summary, empty

    obs = np.array([t0 + timedelta(seconds=float(r)) for r in rise], dtype='datetime64[ns]')
    exp = dat['expected_rise'].to_numpy(dtype='datetime64[ns]')
    # nearest cleaned trial for every trigger
    diff = (exp[None, :] - obs[:, None]) / np.timedelta64(1, 's')     # triggers × trials
    j = np.argmin(np.abs(diff), axis=1)
    d = diff[np.arange(len(rise)), j]
    offset = float(np.median(d))
    ok = np.abs(d - offset) < TOL_S
    summary['offset_s'] = offset

    if abs(offset) > MAX_OFFSET_S or ok.mean() < MIN_MATCH_FRAC:
        summary['status'] = 'no matching cleaned block (aborted/rerun block or wrong day)'
        return summary, empty

    m = pd.DataFrame(dict(trig_idx=np.where(ok)[0],
                          BN=dat['BN'].to_numpy()[j[ok]], TN=dat['TN'].to_numpy()[j[ok]],
                          residual_s=d[ok] - offset, t_rise=rise[ok], t_fall=fall[ok]))
    if m.duplicated(['BN', 'TN']).any():
        summary['status'] = 'ambiguous: several triggers on one trial'
        return summary, empty
    if m['BN'].nunique() != 1:
        summary['status'] = f'triggers span blocks {sorted(m.BN.unique())}'
        return summary, empty

    bn = int(m['BN'].iloc[0])
    n_block = int((dat['BN'] == bn).sum())
    summary.update(n_matched=len(m), BN=bn, n_block_trials=n_block,
                   status='ok' if len(m) == n_block else f'partial: {len(m)}/{n_block} trials')
    return summary, m


def trial_map(emg_dir, dat_path, sn, day):
    '''
        All EMG files of one subject-day matched to the cleaned .dat.

        Returns (files, trials):
          files  — one row per EMG file: offset, n triggers, matched block, status
          trials — one row per matched trigger: emg_file, trig_idx, BN, TN, t_rise, t_fall
    '''
    dat = load_dat(dat_path)
    files, trials = [], []
    names = sorted(f for f in os.listdir(emg_dir)
                   if f.startswith(f'EFC_learningEMG_{sn}_') and f.endswith('.csv'))
    for fname in names:
        s, m = match_file(os.path.join(emg_dir, fname), dat)
        s.update(sn=sn, day=day, emg_file=fname,
                 BN_by_name=int(fname.split('_')[-1].replace('.csv', '')))
        files.append(s)
        if len(m):
            m.insert(0, 'emg_file', fname)
            m.insert(0, 'day', day)
            m.insert(0, 'sn', sn)
            trials.append(m)
    files = pd.DataFrame(files)
    files['name_matches_time'] = files['BN_by_name'] == files['BN']
    trials = pd.concat(trials, ignore_index=True) if trials else pd.DataFrame()

    # cleaned blocks that no EMG file covers
    covered = set(files['BN'].dropna().astype(int))
    missing = sorted(set(dat['BN']) - covered)
    return files, trials, missing
