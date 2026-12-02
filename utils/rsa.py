'''
Cross-validated Mahalanobis (crossnobis) distances between chord EMG patterns,
one 8 × 8 RDM per subject and test day, as in Ejaz, Hamada & Diedrichsen
(2015, Nat Neurosci, Online Methods eq. 1):

    d_ij = (x_i − x_j)_A^T Σ^{-1} (x_i − x_j)_B / P

averaged over every ordered pair of different runs (A, B), P = channels.
Because A and B are independent, E[d_ij] = 0 when two chords have the same
pattern, so distances can be compared to zero and across conditions.

Σ is the channel noise covariance of one subject-day, from the residuals of
every trial around its chord's mean (pooled over runs, dof = N − n_chords),
shrunk toward its own diagonal. Estimating Σ per day matters: if electrodes
record a linear mixture of muscles, y = A x, the Mahalanobis distance does not
depend on A, so re-applying the electrodes between day 1 and day 5 changes the
patterns but not the day's RDM (paper's Online Methods, muscle model).

Activations (per trial, per channel):
  'hold'           mean EMG envelope in the hold window
  'hold-baseline'  hold − mean during WAIT_PLAN of the same trial
  'baseline'       mean during WAIT_PLAN — used to check that chords do not
                   differ before the go cue
  'force'          mean force of the 5 fingers in the hold window (same
                   trials) — a control: does the EMG change follow a force change?

Training effect (step 4): each RDM is divided by its mean off-diagonal
distance, so the overall growth of distances from day 1 to day 5 (less noise
after practice) cancels, and the change of each chord pair is
    Δ = d5 / mean(d5) − d1 / mean(d1).
Pairs are grouped as TT (both chords trained), UU (both untrained) and TU.
The key contrast is mean Δ_TT − mean Δ_UU. Because which chords are trained
differs between subjects but chord pairs differ in how much they can change,
the null distribution comes from relabelling: in each subject, a random 4 of
the 8 chords are called "trained" (70 possible splits), which keeps the real
RDMs and only breaks the link with training.
'''
import numpy as np
import pandas as pd

from utils.preprocess import F_HOLD_COLS, U_BASELINE_COLS, U_HOLD_COLS

CHORDS = [11911, 12129, 12291, 21291, 21911, 22911, 91211, 92122]


def trials(df, day, activation='hold', correct_only=True):
    '''Y (N × 10), chord (N,), run (N,) for the 8 four-finger chords of one day.'''
    d = df[(df.day == day) & df.chordID.isin(CHORDS)]
    if correct_only:
        d = d[d.correct == 1]
    # same trials for every activation (those with EMG), so EMG and force RDMs are comparable
    d = d.dropna(subset=U_HOLD_COLS + U_BASELINE_COLS + F_HOLD_COLS)
    if activation == 'force':
        Y = d[F_HOLD_COLS].to_numpy(float)
    else:
        H, B = d[U_HOLD_COLS].to_numpy(float), d[U_BASELINE_COLS].to_numpy(float)
        Y = {'hold': H, 'hold-baseline': H - B, 'baseline': B}[activation]
    return Y, d.chordID.to_numpy(int), d.BN.to_numpy(int)


def noise_cov(Y, chord, shrink=0.05):
    '''Residual covariance around chord means, shrunk toward its diagonal.'''
    chords = np.unique(chord)
    R = Y - np.vstack([Y[chord == c].mean(0) for c in chords])[np.searchsorted(chords, chord)]
    S = R.T @ R / (len(Y) - len(chords))
    return (1 - shrink) * S + shrink * np.diag(np.diag(S))


def whitener(S):
    w, V = np.linalg.eigh(S)
    return V @ np.diag(1 / np.sqrt(w)) @ V.T


def crossnobis(Y, chord, run, S, chords=CHORDS):
    '''
        Crossnobis RDM (len(chords) × len(chords)), averaged over all ordered
        pairs of different runs. A chord pair only uses run pairs in which both
        chords were measured in both runs (correct-only data can leave a chord
        out of a run). Also returns the number of run pairs behind each cell.
    '''
    Yw = Y @ whitener(S)
    P = Y.shape[1]
    runs = np.unique(run)
    K = len(chords)
    M = np.full((len(runs), K, P), np.nan)
    for a, r in enumerate(runs):
        for i, c in enumerate(chords):
            sel = (run == r) & (chord == c)
            if sel.any():
                M[a, i] = Yw[sel].mean(0)
    D = np.zeros((K, K)); N = np.zeros((K, K), int)
    for i in range(K):
        for j in range(i + 1, K):
            diff = M[:, i] - M[:, j]                        # runs × P
            ok = np.all(np.isfinite(diff), axis=1)
            dv = diff[ok]
            if len(dv) < 2:
                D[i, j] = D[j, i] = np.nan
                continue
            G = dv @ dv.T / P                                # run × run inner products
            n = len(dv)
            D[i, j] = D[j, i] = (G.sum() - np.trace(G)) / (n * (n - 1))
            N[i, j] = N[j, i] = n * (n - 1)
    return D, N


def choose_folds(chord, run, min_shared=3):
    '''
        Cross-validation folds for one subject-day. Blocks are the folds when
        every chord pair is measured together in at least `min_shared` blocks
        (all subjects but s106, whose test blocks mix the chords in unbalanced
        mini-blocks of 5). Otherwise the folds are the odd and even blocks.
        Blocks, not trials, are kept together so slow drifts within a block
        cannot leak between folds.
    '''
    present = {c: set(run[chord == c]) for c in CHORDS}
    shared = min(len(present[a] & present[b]) for i, a in enumerate(CHORDS) for b in CHORDS[i + 1:])
    if shared >= min_shared:
        return run, 'blocks'
    return run % 2, 'odd/even blocks'


def subject_rdms(df, sn, days=(1, 5), activation='hold', shrink=0.05, correct_only=True):
    out = {}
    for day in days:
        Y, chord, run = trials(df, day, activation, correct_only)
        if len(Y) == 0:
            continue
        S = noise_cov(Y, chord, shrink)
        folds, fold_type = choose_folds(chord, run)
        D, N = crossnobis(Y, chord, folds, S)
        out[day] = dict(D=D, N=N, n_trials=len(Y), S=S, folds=fold_type)
    return out


def pair_table(rdms, sn, trained):
    '''Long table of the 28 chord pairs per day, labelled TT / UU / TU.'''
    rows = []
    for day, r in rdms.items():
        for i in range(len(CHORDS)):
            for j in range(i + 1, len(CHORDS)):
                ti, tj = CHORDS[i] in trained, CHORDS[j] in trained
                rows.append(dict(sn=sn, day=day, chord_i=CHORDS[i], chord_j=CHORDS[j],
                                 pair_type='TT' if ti and tj else 'UU' if not (ti or tj) else 'TU',
                                 d=r['D'][i, j], n_runpairs=r['N'][i, j]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 4: change of the normalised RDM from day 1 to day 5
# ---------------------------------------------------------------------------
IU = np.triu_indices(len(CHORDS), 1)


def normalised_change(rdms):
    '''Δ for the 28 pairs (vector in IU order), or None without both days.'''
    if 1 not in rdms or 5 not in rdms:
        return None
    d1, d5 = rdms[1]['D'][IU], rdms[5]['D'][IU]
    return d5 / np.nanmean(d5) - d1 / np.nanmean(d1)


def pair_types(trained):
    t = np.array([c in trained for c in CHORDS])
    ti, tj = t[IU[0]], t[IU[1]]
    return np.where(ti & tj, 'TT', np.where(~ti & ~tj, 'UU', 'TU'))


def type_means(delta, trained):
    types = pair_types(trained)
    return {k: float(np.nanmean(delta[types == k])) for k in ('TT', 'UU', 'TU')}


def relabel_test(deltas, trained_sets, n_perm=20000, seed=0):
    '''
        deltas: {sn: Δ vector}; trained_sets: {sn: list of trained chords}.
        Statistic: mean over subjects of (Δ_TT − Δ_UU), also (Δ_TU − Δ_UU) and
        (Δ_TT − Δ_TU). Null: random trained sets per subject. Two-sided p.
    '''
    import itertools
    splits = [set(c) for c in itertools.combinations(CHORDS, 4)]
    subs = sorted(deltas)

    def contrasts(m):
        return [m['TT'] - m['UU'], m['TU'] - m['UU'], m['TT'] - m['TU']]
    # per subject, the contrasts for every possible split (70 × 3)
    table = {sn: np.array([contrasts(type_means(deltas[sn], s)) for s in splits]) for sn in subs}
    obs = np.mean([contrasts(type_means(deltas[sn], trained_sets[sn])) for sn in subs], axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(splits), size=(n_perm, len(subs)))
    null = np.mean([table[sn][idx[:, i]] for i, sn in enumerate(subs)], axis=0)   # n_perm × 3
    p = (1 + (np.abs(null) >= np.abs(obs)).sum(0)) / (n_perm + 1)
    names = ['TT − UU', 'TU − UU', 'TT − TU']
    return pd.DataFrame(dict(contrast=names, observed=obs, null_sd=null.std(0), p_relabel=p))


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------
ROLE_COLOR = {'trained': '#0173B2', 'untrained': '#CC3311'}   # as utils/performance.py
PAIR_COLOR = {'TT': '#0173B2', 'UU': '#CC3311', 'TU': '#7A5195'}


def plot_rdm(ax, D, trained, untrained, title=None, cmap='viridis', vmin=0, vmax=None, colorbar=True):
    '''
        RDM with trained chords first. Which cell is which:
          - a coloured strip along the top and left edges, and coloured tick
            labels: blue = trained chord, red = untrained chord
          - blue outline = trained × trained block (TT pairs),
            red outline = untrained × untrained block (UU pairs);
            the two off-diagonal blocks are trained × untrained (TU)
    '''
    from matplotlib.patches import Rectangle
    order = [CHORDS.index(c) for c in list(trained) + list(untrained)]
    M = D[np.ix_(order, order)]
    nt, n = len(trained), len(order)
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    labels = [str(c) for c in list(trained) + list(untrained)]
    cols = [ROLE_COLOR['trained']] * nt + [ROLE_COLOR['untrained']] * (n - nt)
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=7)
    for tl, c in zip(ax.get_xticklabels(), cols):
        tl.set_color(c); tl.set_fontweight('bold')
    for tl, c in zip(ax.get_yticklabels(), cols):
        tl.set_color(c); tl.set_fontweight('bold')
    # role strips just outside the matrix (top and left)
    w = .35
    for k, c in enumerate(cols):
        ax.add_patch(Rectangle((k - .5, -.5 - w - .08), 1, w, color=c, clip_on=False, lw=0))
        ax.add_patch(Rectangle((-.5 - w - .08, k - .5), w, 1, color=c, clip_on=False, lw=0))
    ax.text(nt / 2 - .5, -.5 - w - .25, 'trained', ha='center', va='bottom', fontsize=7.5,
            color=ROLE_COLOR['trained'], fontweight='bold')
    ax.text(nt + (n - nt) / 2 - .5, -.5 - w - .25, 'untrained', ha='center', va='bottom', fontsize=7.5,
            color=ROLE_COLOR['untrained'], fontweight='bold')
    # TT and UU blocks
    for (x0, size, role) in ((-.5, nt, 'trained'), (nt - .5, n - nt, 'untrained')):
        ax.add_patch(Rectangle((x0, x0), size, size, fill=False, lw=4.2, ec='white'))
        ax.add_patch(Rectangle((x0, x0), size, size, fill=False, lw=2.2, ec=ROLE_COLOR[role]))
    ax.tick_params(length=0)
    ax.tick_params(axis='y', pad=12)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, pad=30)
    if colorbar:
        ax.figure.colorbar(im, ax=ax, fraction=.046, pad=.04)
    return im


# ---------------------------------------------------------------------------
# Step 5: stability of each chord's own pattern (paper's Fig. 2 logic)
# ---------------------------------------------------------------------------
def half_patterns(df, day, activation='hold'):
    '''
        Chord patterns from the odd and the even blocks of one day:
        {half: n_chords × channels}, with chords in CHORDS order.

        Patterns are centred across the 8 chords within each half (removes the
        common activation and the baseline), and every channel is divided by
        the RMS of its centred chord means over the whole day, so channels
        weigh the same on both days even if electrode gains changed. Both
        steps are applied to all chords alike.
    '''
    Y, chord, run = trials(df, day, activation)
    halves = {}
    for h in (0, 1):
        sel = run % 2 == h
        M = np.vstack([Y[sel & (chord == c)].mean(0) if (sel & (chord == c)).any()
                       else np.full(Y.shape[1], np.nan) for c in CHORDS])
        halves[h] = M - np.nanmean(M, axis=0)
    full = np.vstack([Y[chord == c].mean(0) for c in CHORDS])
    scale = np.sqrt(((full - full.mean(0)) ** 2).mean(0))
    return {h: M / scale for h, M in halves.items()}


def _r(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 2 else np.nan


def chord_stability(df, activation='hold'):
    '''
        Per chord:
          r1, r5     split-half reliability on day 1 / day 5 (odd vs even blocks)
          r15        day-1 vs day-5 correlation, averaged over the four
                     half × half combinations, so it rests on the same amount of
                     data as r1 and r5
          ceiling    sqrt(r1 · r5): what r15 would be if the pattern had not
                     changed at all (geometric mean of the split-half reliabilities)
          stability  r15 / ceiling (1 = unchanged; lower = changed)
    '''
    P1, P5 = half_patterns(df, 1, activation), half_patterns(df, 5, activation)
    rows = []
    for i, c in enumerate(CHORDS):
        r1 = _r(P1[0][i], P1[1][i]); r5 = _r(P5[0][i], P5[1][i])
        r15 = np.nanmean([_r(P1[a][i], P5[b][i]) for a in (0, 1) for b in (0, 1)])
        ceil = np.sqrt(r1 * r5) if r1 > 0 and r5 > 0 else np.nan
        rows.append(dict(chordID=c, r1=r1, r5=r5, r15=r15, ceiling=ceil, stability=r15 / ceil))
    return pd.DataFrame(rows)


def chord_relabel_test(values, trained_sets, n_perm=20000, seed=0):
    '''
        values: {sn: array of a per-chord measure in CHORDS order; NaN = chord
        not measured}. Statistic: mean over subjects of (mean trained − mean
        untrained). Null: a random 4 of the 8 chords called trained in every
        subject. A subject whose measured chords all fall on one side of a
        random split is left out of that draw's mean.
    '''
    import itertools
    import warnings
    splits = [np.isin(CHORDS, s) for s in itertools.combinations(CHORDS, 4)]
    subs = sorted(values)

    def diff(v, m):
        a, b = v[m & np.isfinite(v)], v[~m & np.isfinite(v)]
        return a.mean() - b.mean() if len(a) and len(b) else np.nan
    table = {sn: np.array([diff(values[sn], m) for m in splits]) for sn in subs}
    obs = np.nanmean([diff(values[sn], np.isin(CHORDS, trained_sets[sn])) for sn in subs])
    idx = np.random.default_rng(seed).integers(0, len(splits), size=(n_perm, len(subs)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        null = np.nanmean([table[sn][idx[:, i]] for i, sn in enumerate(subs)], axis=0)
    p = (1 + (np.abs(null) >= abs(obs)).sum()) / (n_perm + 1)
    return dict(observed=obs, null_sd=np.nanstd(null), p_relabel=p)


def trained_effect(table, y, exclude=()):
    '''
        OLS of `y` on trained (0/1) with chord-ID and subject fixed effects
        (statsmodels):  y ~ trained + C(chordID) + C(sn)
        Every chord ID is trained in some subjects and untrained in others, so
        the trained coefficient compares the same chord trained vs untrained,
        after removing how much that chord (and that subject) changes overall.
    '''
    import statsmodels.formula.api as smf
    d = table[~table.sn.isin(exclude)].dropna(subset=[y])
    m = smf.ols(f'{y} ~ trained + C(chordID) + C(sn)', d).fit()
    return dict(coef=m.params['trained'], se=m.bse['trained'], t=m.tvalues['trained'],
                df=int(m.df_resid), p=m.pvalues['trained'], n=int(m.nobs))


def swap_scan(df):
    '''
        QC for electrodes placed on each other's site on day 5: for every pair
        of channels, swap them on day 5 and recompute the mean day-1 vs day-5
        chord-pattern correlation. A real swap shows as one pair that raises it
        far more than the rest (s105: 0.62 → 0.88 before the fix in
        preprocess.CHANNEL_SWAPS; other subjects gain ≤ 0.06).
    '''
    import itertools
    from utils.preprocess import CHANNELS
    base = chord_stability(df).r15.mean()
    out = []
    for a, b in itertools.combinations(range(len(U_HOLD_COLS)), 2):
        d = df.copy(); m = d.day == 5
        for cols in (U_HOLD_COLS, U_BASELINE_COLS):
            d.loc[m, [cols[a], cols[b]]] = d.loc[m, [cols[b], cols[a]]].to_numpy()
        out.append(dict(swap=f'{CHANNELS[a]}<->{CHANNELS[b]}', gain=chord_stability(d).r15.mean() - base))
    out = pd.DataFrame(out).sort_values('gain', ascending=False)
    return base, out


# ---------------------------------------------------------------------------
# Step 6: how well do single-finger patterns predict the chord patterns?
# ---------------------------------------------------------------------------
SINGLE_FINGER = [19999, 29999, 91999, 92999, 99199, 99299, 99919, 99929, 99991, 99992]


def components(chord):
    '''Single-finger movements a chord is made of: 12129 → [19999, 92999, 99199, 99929].'''
    s = f'{int(chord):05d}'
    return [int(''.join(d if j == i else '9' for j in range(5))) for i, d in enumerate(s) if d != '9']


def _instructed_in_zone(r):
    s = f'{int(r.chordID):05d}'
    i = next(k for k, d in enumerate(s) if d != '9')
    f = r[F_HOLD_COLS[i]]
    if s[i] == '1':
        return r.extBotThresh < f < r.extTopThresh
    return r.flexTopThresh < f < r.flexBotThresh


def activation(df, day):
    '''
        Hold EMG above rest for one day: u_hold − rest, rest = per-channel
        median of the WAIT_PLAN EMG over every trial of that day. A chord's
        EMG is then compared with the sum of its fingers' activations, so the
        resting level must not be counted once per finger.
    '''
    d = df[df.day == day].dropna(subset=U_HOLD_COLS + U_BASELINE_COLS)
    rest = d[U_BASELINE_COLS].median().to_numpy()
    return d, rest


def single_finger_patterns(df, day):
    '''
        Mean activation of each single-finger movement (block 1). Correct trials,
        plus error trials (no plan error) in which the instructed finger was in
        its zone in the last 500 ms — these fail because another finger drifted
        just past the 1.2 N relaxed threshold (median 1.23 N), which is part of
        what a single-finger movement does. Returns {chord: pattern}, {chord: n}.
    '''
    d, rest = activation(df, day)
    d = d[d.chordID.isin(SINGLE_FINGER)]
    use = (d.correct == 1) | ((d.planError == 0) & d.apply(_instructed_in_zone, axis=1))
    d = d[use]
    P = {int(c): (g[U_HOLD_COLS].to_numpy() - rest).mean(0) for c, g in d.groupby('chordID')}
    n = d.groupby('chordID').size().to_dict()
    return P, n


def _r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def composition_fit(df, day):
    '''
        Per chord, how well its muscle pattern (activation, correct trials) is
        predicted linearly from its single-finger components. Cross-validated:
        the chord pattern of the odd blocks is used to fit and the even blocks to
        test, and the other way round; R² is across the 10 channels.

          R2_additive  prediction = plain sum of the component patterns (no fit)
          R2_scaled    prediction = the sum times one gain fitted on the other half
                       (is the chord the *shape* of the sum, whatever its size?)
          R2_weighted  prediction = non-negative weighted sum, weights fitted on
                       the other half (one weight per component, ≤ 4)
          R2_ceiling   prediction = the chord's own pattern from the other half:
                       the best any prediction can do given the chord's noise
          weight_sum   sum of the fitted weights (1 per finger = additive)
    '''
    from scipy.optimize import nnls
    SF, n_sf = single_finger_patterns(df, day)
    d, rest = activation(df, day)
    d = d[(d.correct == 1) & d.chordID.isin(CHORDS)]
    rows = []
    for c in CHORDS:
        comp_ids = components(c)
        row = dict(chordID=c, n_single_min=min(n_sf.get(k, 0) for k in comp_ids))
        g = d[d.chordID == c]
        halves = [g[g.BN % 2 == h][U_HOLD_COLS].to_numpy() - rest for h in (0, 1)]
        if any(k not in SF for k in comp_ids) or any(len(h) == 0 for h in halves):
            rows.append(row)
            continue
        halves = [h.mean(0) for h in halves]
        X = np.column_stack([SF[k] for k in comp_ids])
        add = X.sum(1)
        m1, ms, m2, cl, ws, gs = [], [], [], [], [], []
        for h in (0, 1):
            train, test = halves[1 - h], halves[h]
            w, _ = nnls(X, train)
            gain = max(add @ train / (add @ add), 0.0)
            m1.append(_r2(test, add)); ms.append(_r2(test, gain * add)); m2.append(_r2(test, X @ w))
            cl.append(_r2(test, train)); ws.append(w.sum()); gs.append(gain)
        row.update(R2_additive=np.mean(m1), R2_scaled=np.mean(ms), R2_weighted=np.mean(m2),
                   R2_ceiling=np.mean(cl), gain=np.mean(gs), weight_sum=np.mean(ws) / len(comp_ids))
        rows.append(row)
    return pd.DataFrame(rows)


def composition_force(df, day):
    '''
        Force control for step 6, per chord (correct trials, hold window):
          chord_force   mean |force| of the chord's active fingers
          single_force  mean |force| of the same fingers in their single-finger trials
          force_ratio   chord_force / single_force
    '''
    d = df[(df.day == day) & (df.correct == 1)].dropna(subset=U_HOLD_COLS + F_HOLD_COLS)
    sf = {}
    for c, g in d[d.chordID.isin(SINGLE_FINGER)].groupby('chordID'):
        i = next(k for k, x in enumerate(f'{int(c):05d}') if x != '9')
        sf[int(c)] = g[F_HOLD_COLS[i]].abs().mean()
    rows = []
    for c, g in d[d.chordID.isin(CHORDS)].groupby('chordID'):
        active = [k for k, x in enumerate(f'{int(c):05d}') if x != '9']
        cf = np.mean([g[F_HOLD_COLS[k]].abs().mean() for k in active])
        s = np.mean([sf.get(x, np.nan) for x in components(c)])
        rows.append(dict(chordID=int(c), chord_force=cf, single_force=s, force_ratio=cf / s))
    return pd.DataFrame(rows)
