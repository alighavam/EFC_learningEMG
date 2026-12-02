'''
Preprocessing of one subject: behaviour (days 0-5) and EMG (days 1 and 5).

Outputs in analysis/:
  s{sn}.csv         one row per trial (every day): the cleaned .dat plus
                    role, correct, MD, the hold window, mean force and mean
                    EMG in it, and which EMG file / trigger the trial came from
  s{sn}_behav.pkl   per-trial force traces (.mov, gain-applied) and states
  s{sn}_emg.pkl     per-trial EMG envelopes (trigger rise → fall), states on
                    the EMG clock

EMG trials are matched to behaviour by wall-clock time (utils/alignment_audit),
not by file name; see analysis/emg_file_map.csv for what was matched and why.

Day structure (per subject):
  day 0   pre-training   BN 1-10   all 8 chords, no EMG
  day 1   pre-test (EMG) BN 1      single-finger block (10 chords x 5)
                         BN 2-11   all 8 chords
  day 2-4 training       BN 1-10   the 4 trained chords
  day 5   post-test (EMG) as day 1

Times in the hold-window columns are ms from WAIT_EXEC onset (go cue).
'''
import os

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from utils import alignment_audit, behaviour_functions, emg_functions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
ANALYSIS = os.path.join(ROOT, 'analysis')

CHANNELS = ['flx_D1', 'flx_D2', 'flx_D3', 'flx_D4', 'flx_D5',
            'ext_D1', 'ext_D2', 'ext_D3', 'ext_D4', 'ext_D5']
EMG_SUFFIXES = [f'f{i}' for i in range(1, 6)] + [f'e{i}' for i in range(1, 6)]
U_HOLD_COLS = [f'u_hold_{s}' for s in EMG_SUFFIXES]
U_BASELINE_COLS = [f'u_baseline_{s}' for s in EMG_SUFFIXES]
F_HOLD_COLS = [f'F_hold_{i}' for i in range(1, 6)]
FORCE_CHANNELS = ['digit1', 'digit2', 'digit3', 'digit4', 'digit5']

FS_EMG = 2148.1481
FS_TRIGGER = 2222.2222
FS_FORCE = 500.0
DAYS_BEHAV = (0, 1, 2, 3, 4, 5)
DAYS_EMG = (1, 5)
PHASE = {0: 'pre-training', 1: 'pre-test', 2: 'training', 3: 'training',
         4: 'training', 5: 'post-test'}
ERROR_HOLD_MS = 500.0     # error trials: last 500 ms of WAIT_EXEC

# Electrodes placed on each other's site, found from the data (rsa.ipynb, step 5):
#   s105 day 5: flx_D2 and flx_D3 swapped. Swapping them back raises the mean
#   day-1 vs day-5 chord-pattern correlation from 0.62 to 0.88 (no other swap in
#   any subject gains more than 0.06), and on day 5 the channel labelled flx_D2
#   responds most to single middle-finger flexion (99299), as flx_D3 does on day 1.
#   The Trigno sensor labels are the same on both days, so the swap was in
#   placement. Within-day analyses (RDMs, decoding) are unaffected either way.
CHANNEL_SWAPS = {(105, 5): [('flx_D2', 'flx_D3')]}
STATE_PLAN, STATE_EXEC = 3, 4


# ---------------------------------------------------------------------------
# chords
# ---------------------------------------------------------------------------
def participant(sn):
    p = pd.read_table(os.path.join(ROOT, 'participants.tsv'))
    row = p[p.sn == sn].iloc[0]
    trained = [int(c) for c in row.trained.split('.')]
    untrained = [int(c) for c in row.untrained.split('.')]
    return trained, untrained


def chord_role(sn, chord_ids):
    trained, untrained = participant(sn)
    return np.array(['trained' if c in trained else 'untrained' if c in untrained
                     else 'single_finger' for c in np.asarray(chord_ids, int)])


def n_active(chord):
    return sum(d != '9' for d in f'{int(chord):05d}')


# ---------------------------------------------------------------------------
# behaviour
# ---------------------------------------------------------------------------
def load_dat(sn, day):
    path = os.path.join(DATA, 'behavioural', f'day{day}', f'EFC_learningEMG_{sn}.dat')
    d = pd.read_table(path)
    d = d.loc[:, ~d.columns.astype(str).str.startswith('Unnamed')]
    d.columns = d.columns.str.strip()
    assert not d.duplicated(['BN', 'TN']).any(), f'{path}: repeated (BN, TN)'
    d['sn'] = sn
    d['day'] = day
    d['phase'] = PHASE[day]
    d['role'] = chord_role(sn, d['chordID'])
    d['correct'] = (d['trialPoint'] == 1).astype(int)
    return d


def in_zone(F, chord, tr):
    '''Per sample: are all five fingers strictly inside the zone the chord asks for?
    F is the gain-applied force the task tested (N), samples × 5.'''
    ok = np.ones(len(F), dtype=bool)
    for i, digit in enumerate(f'{int(chord):05d}'):
        f = F[:, i]
        if digit == '1':
            ok &= (f > tr.extBotThresh) & (f < tr.extTopThresh)
        elif digit == '2':
            ok &= (f > tr.flexTopThresh) & (f < tr.flexBotThresh)
        else:
            ok &= np.abs(f) < tr.baselineTopThresh
    return ok


def hold_window(t_exec_ms, F, tr):
    '''
        Hold window (ms from go cue) and its type.

        correct: the first stretch of WAIT_EXEC in which all fingers stay in
                 the chord's zones for at least success_holdTime — the hold that
                 made the trial a success — from its first to its last in-zone
                 sample. Found from the force itself because the task overwrites
                 ET at every re-acquisition, so RT + ET is the *last* entry into
                 the zones, which is after the successful hold when the subject
                 left and re-entered (~10 % of correct trials). If no stretch
                 is long enough (threshold ties in the 3-decimal .mov), falls
                 back to [RT + ET, end of WAIT_EXEC] ('hold_fallback').
        error:   the last ERROR_HOLD_MS of WAIT_EXEC (chord not reached).
    '''
    dt = 1000.0 / FS_FORCE
    exec_end = float(t_exec_ms[-1]) + dt
    if tr.correct != 1:
        return exec_end - ERROR_HOLD_MS, exec_end, 'last500'
    ok = in_zone(F, tr.chordID, tr).astype(int)
    edges = np.diff(np.r_[0, ok, 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]   # ends exclusive
    for s, e in zip(starts, ends):
        if (e - s) * dt >= tr.success_holdTime - 2 * dt:
            return float(t_exec_ms[s]), float(t_exec_ms[e - 1]) + dt, 'hold'
    return float(tr.RT + tr.ET), exec_end, 'hold_fallback'


def mean_deviation(t_exec_ms, F, tr):
    '''Mean distance of the 5-D force path from the straight line between its
    start (RT) and end (RT + ET) — same definition as EFC_compositional_musical.'''
    if tr.correct != 1:
        return np.nan
    sel = (t_exec_ms >= tr.RT) & (t_exec_ms <= tr.RT + tr.ET)
    P = F[sel]
    if len(P) < 3:
        return np.nan
    c = P[-1] - P[0]
    if c @ c == 0:
        return np.nan
    d = P - P[0]
    return np.linalg.norm(d - np.outer(d @ c / (c @ c), c), axis=1)[1:].mean()


def behaviour_day(sn, day, dat):
    '''Force traces of every trial of one day, and per-trial behavioural columns.'''
    day_dir = os.path.join(DATA, 'behavioural', f'day{day}')
    rows, extra = [], []
    for BN, blk in dat.groupby('BN'):
        path = os.path.join(day_dir, f'EFC_learningEMG_{sn}_{BN:02d}.mov')
        mov = behaviour_functions.movload(path)
        # s100 day3 BN10: the .mov stops after trial 35 of 40 (file cut off;
        # trials 1-35 match the .dat chords). Keep what is there.
        assert len(mov) <= len(blk), f'{path}: {len(mov)} trials, .dat has {len(blk)}'
        if len(mov) < len(blk):
            print(f'  WARNING {os.path.basename(path)}: .mov has {len(mov)} of {len(blk)} '
                  f'trials; trials {len(mov) + 1}-{len(blk)} get no force data')
        for tr in blk.sort_values('TN').itertuples():
            if tr.TN > len(mov):
                continue
            state, trial_time, forces = behaviour_functions.parse_mov_trial(mov[tr.TN - 1])
            plan = np.where(state == STATE_PLAN)[0]
            ex = np.where(state == STATE_EXEC)[0]
            t_plan0 = trial_time[plan[0]]
            t_exec_ms = (trial_time[ex] - trial_time[ex[0]]) * 1000.0
            F_exec = forces[ex]
            F_smooth = gaussian_filter1d(F_exec, sigma=1, axis=0)
            h0, h1, htype = hold_window(t_exec_ms, F_exec, tr)
            hold = (t_exec_ms >= h0) & (t_exec_ms < h1)
            extra.append(dict(
                BN=BN, TN=tr.TN,
                exec_onset_s=float(trial_time[ex[0]] - t_plan0),   # from WAIT_PLAN onset
                hold_start=h0, hold_end=h1, hold_type=htype,
                hold_in_zone=float(in_zone(F_exec[hold], tr.chordID, tr).mean()) if hold.any() else np.nan,
                MD=mean_deviation(t_exec_ms, F_smooth, tr),
                **{c: float(F_exec[hold, i].mean()) if hold.any() else np.nan
                   for i, c in enumerate(F_HOLD_COLS)},
            ))
            rows.append(dict(sn=sn, day=day, BN=BN, TN=tr.TN, chordID=tr.chordID,
                             trial_time=trial_time, trial_state=state,
                             forces=forces, channels=FORCE_CHANNELS))
    return pd.DataFrame(rows), pd.DataFrame(extra)


# ---------------------------------------------------------------------------
# EMG
# ---------------------------------------------------------------------------
def emg_day(sn, day, df, df_behav, trial_map):
    '''EMG trials of one day, cut by trigger and labelled through trial_map.'''
    emg_dir = os.path.join(DATA, 'emg', f'day{day}', f'subj{sn}')
    tm = trial_map[(trial_map.sn == sn) & (trial_map.day == day)]
    rows = []
    for fname, m in tm.groupby('emg_file'):
        trials = emg_functions.preprocess_emg_run(
            os.path.join(emg_dir, fname), CHANNELS, fs_emg=FS_EMG, fs_trigger=FS_TRIGGER)
        for a, b in CHANNEL_SWAPS.get((sn, day), []):
            ia, ib = CHANNELS.index(a), CHANNELS.index(b)
            for t in trials:
                t['emg'][:, [ia, ib]] = t['emg'][:, [ib, ia]]
        for r in m.itertuples():
            t = trials[int(r.trig_idx)]
            assert abs(t['t_start'] - r.t_rise) < 1e-6, f'{fname}: trigger {r.trig_idx} moved'
            b = df_behav[(df_behav.day == day) & (df_behav.BN == r.BN) & (df_behav.TN == r.TN)].iloc[0]
            t_emg = np.arange(t['emg'].shape[0]) / FS_EMG
            state = behaviour_functions.align_state_to_emg(b['trial_state'], b['trial_time'], t_emg)
            rows.append(dict(sn=sn, day=day, BN=int(r.BN), TN=int(r.TN), chordID=int(b['chordID']),
                             emg_file=fname, trig_idx=int(r.trig_idx),
                             trial_state=state, emg=t['emg'].astype(np.float32),
                             channels=list(CHANNELS)))
    return pd.DataFrame(rows)


def emg_summary(df, df_emg):
    '''Mean EMG in the baseline (WAIT_PLAN) and hold windows, per trial.'''
    out = []
    key = df.set_index(['day', 'BN', 'TN'])
    for r in df_emg.itertuples():
        tr = key.loc[(r.day, r.BN, r.TN)]
        emg = r.emg
        t = np.arange(emg.shape[0]) / FS_EMG
        base = r.trial_state == STATE_PLAN
        t_go = tr.exec_onset_s
        hold = (t >= t_go + tr.hold_start / 1000) & (t < t_go + tr.hold_end / 1000)
        row = dict(day=r.day, BN=r.BN, TN=r.TN, emg_file=r.emg_file, trig_idx=r.trig_idx,
                   n_hold_emg=int(hold.sum()))
        ub = emg[base].mean(axis=0) if base.sum() > 1 else np.full(len(CHANNELS), np.nan)
        uh = emg[hold].mean(axis=0) if hold.sum() > 1 else np.full(len(CHANNELS), np.nan)
        row.update(dict(zip(U_BASELINE_COLS, ub)))
        row.update(dict(zip(U_HOLD_COLS, uh)))
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# one subject
# ---------------------------------------------------------------------------
def preprocess_subject(sn, trial_map, emg=True, verbose=True):
    dats, behav, extra = [], [], []
    for day in DAYS_BEHAV:
        dat = load_dat(sn, day)
        b, e = behaviour_day(sn, day, dat)
        dats.append(dat); behav.append(b); extra.append(e.assign(day=day))
    df = pd.concat(dats, ignore_index=True)
    df = df.merge(pd.concat(extra, ignore_index=True), on=['day', 'BN', 'TN'], how='left')
    df_behav = pd.concat(behav, ignore_index=True)
    df_behav.to_pickle(os.path.join(ANALYSIS, f's{sn}_behav.pkl'))

    if emg:
        df_emg = pd.concat([emg_day(sn, day, df, df_behav, trial_map) for day in DAYS_EMG],
                           ignore_index=True)
        df_emg.to_pickle(os.path.join(ANALYSIS, f's{sn}_emg.pkl'))
    else:
        df_emg = pd.read_pickle(os.path.join(ANALYSIS, f's{sn}_emg.pkl'))
    summ = emg_summary(df, df_emg)
    df = df.merge(summ, on=['day', 'BN', 'TN'], how='left')

    front = ['sn', 'day', 'phase', 'BN', 'TN', 'chordID', 'role', 'correct', 'trialPoint',
             'planError', 'RT', 'ET', 'MD', 'hold_type', 'hold_start', 'hold_end', 'hold_in_zone']
    df = df[front + [c for c in df.columns if c not in front]]
    df.to_csv(os.path.join(ANALYSIS, f's{sn}.csv'), index=False)
    if verbose:
        e = df[df.day.isin(DAYS_EMG)]
        print(f's{sn}: {len(df)} trials (days {sorted(df.day.unique())}); EMG on '
              f'{int(e.u_hold_f1.notna().sum())}/{len(e)} test-day trials; '
              f'hold in zone {np.nanmean(df.loc[df.correct == 1, "hold_in_zone"]):.3f}')
    return df
