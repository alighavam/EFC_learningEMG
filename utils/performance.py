'''
Performance learning curves (success rate, RT, ET, MD), in the style of
EFC_compositional_musical/utils/performance.py, for this design:

    day 0   pre-training     BN 1-10   all 8 chords, no EMG
    day 1   pre-test (EMG)   BN 2-11   all 8 chords (BN 1 = single-finger block, not drawn)
    day 2-4 training         BN 1-10   the 4 trained chords
    day 5   post-test (EMG)  BN 2-11   all 8 chords

Every block runs left to right on one shared x-axis, one slot per block (or
per pooled chunk of blocks), with a gap at every day. The two EMG test days are
shaded. Group figures draw the two roles (trained / untrained); subject figures
draw the 8 chords, coloured by chord, trained filled and solid, untrained open
and dashed. A faint dashed line joins each line's last pre-test point to its
first post-test point.

    segs = layout(chunks)        # chunks: None (per block), CHUNKS or DAILY
    learning_curves(segs, value, lines, style, fig_dir, ...)
'''
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D

SEGMENTS = [
    dict(day=0, phase='pre-training', blocks=range(1, 11), kind='all'),
    dict(day=1, phase='pre-test', blocks=range(2, 12), kind='all'),
    dict(day=2, phase='training', blocks=range(1, 11), kind='trained'),
    dict(day=3, phase='training', blocks=range(1, 11), kind='trained'),
    dict(day=4, phase='training', blocks=range(1, 11), kind='trained'),
    dict(day=5, phase='post-test', blocks=range(2, 12), kind='all'),
]
CHUNKS = 2      # blocks per point of the pooled figures
DAILY = 99      # one point per day

MEASURES = [
    dict(col='success', fname='01_success_rate.png', ylabel='Success rate (%)',
         correct_only=False, scale=100),
    dict(col='RT', fname='02_reaction_time.png', ylabel='Reaction time (ms)',
         correct_only=True, scale=1),
    dict(col='ET', fname='03_execution_time.png', ylabel='Execution time (ms)',
         correct_only=True, scale=1),
    dict(col='MD', fname='04_mean_deviation.png', ylabel='Mean deviation (N)',
         correct_only=True, scale=1),
]

DAY_GAP = 1.4
POOLED_WIDTH = 2.0
SHADE = {'pre-test': '0.94', 'post-test': '0.94', 'pre-training': '#FCF4E6'}

ROLE_COLOR = {'trained': '#0173B2', 'untrained': '#CC3311'}
ROLE_MARKER = {'trained': 'o', 'untrained': 's'}
# 8 chords: Okabe-Ito-like, red-green safe enough when paired with marker shape
CHORD_COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7',
                '#56B4E9', '#D55E00', '#332288', '#949494']
CHORD_MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', 'h']
ALL_CHORDS = [11911, 12129, 12291, 21291, 21911, 22911, 91211, 92122]


def set_style():
    sns.set_theme(style='ticks', context='notebook',
                  rc={'axes.spines.top': False, 'axes.spines.right': False})


def line_style(color, marker, trained):
    if trained:
        return dict(color=color, marker=marker, ls='-', mfc=color, mec='white', mew=.7)
    return dict(color=color, marker=marker, ls=(0, (2.5, 1.5)), mfc='white', mec=color, mew=1.2)


def role_style(role):
    return line_style(ROLE_COLOR[role], ROLE_MARKER[role], role == 'trained')


def chord_style(chord, trained):
    i = ALL_CHORDS.index(int(chord))
    return line_style(CHORD_COLORS[i], CHORD_MARKERS[i], trained)


def layout(chunks=None):
    '''Copies of SEGMENTS placed along x, each with `slots` = [(x, [blocks])].'''
    segs, cursor = [], 0.0
    for i, s in enumerate(SEGMENTS):
        seg = dict(s)
        if i:
            cursor += DAY_GAP
        blocks = list(seg['blocks'])
        n = chunks
        groups = [blocks[k:k + n] for k in range(0, len(blocks), n)] if n else [[b] for b in blocks]
        width = POOLED_WIDTH + .6 if n else 1.0
        seg['pooled'] = bool(n)
        seg['width'] = width
        seg['slots'] = [(cursor + (k + .5) * width, g) for k, g in enumerate(groups)]
        seg['span'] = (cursor, cursor + len(groups) * width)
        cursor = seg['span'][1]
        segs.append(seg)
    return segs


def select(df, day, blocks, meas):
    d = df[(df.day == day) & df.BN.isin(blocks)]
    if meas['correct_only']:
        d = d[d.correct == 1]
    return d.dropna(subset=[meas['col']])


def median_ci(v, rng, n_boot=2000, level=.68):
    '''Median and a bootstrap CI as distances (below, above) — the median's ±1 SEM.'''
    v = np.asarray(v, float)
    m = np.median(v)
    if len(v) < 2:
        return m, (0.0, 0.0)
    boot = np.median(rng.choice(v, size=(n_boot, len(v))), axis=1)
    lo, hi = np.percentile(boot, [50 * (1 - level), 50 * (1 + level)])
    return m, (max(m - lo, 0.0), max(hi - m, 0.0))


def _draw_background(ax, segs):
    for seg in segs:
        if seg['phase'] in SHADE:
            ax.axvspan(*seg['span'], color=SHADE[seg['phase']], lw=0, zorder=0)


def _draw_day_axis(ax, segs, fontsize=9.5):
    ax.set_xticks([sum(s['span']) / 2 for s in segs])
    ax.set_xticklabels([f"d{s['day']}" for s in segs], fontsize=fontsize)
    for phase in dict.fromkeys(s['phase'] for s in segs):
        g = [s for s in segs if s['phase'] == phase]
        name = phase + (' (EMG)' if phase.endswith('test') else '')
        ax.annotate(name, xy=((g[0]['span'][0] + g[-1]['span'][1]) / 2, 0),
                    xycoords=('data', 'axes fraction'), xytext=(0, -(fontsize + 12)),
                    textcoords='offset points', ha='center', va='top', fontsize=fontsize)
    ax.set_xlim(segs[0]['span'][0] - .8, segs[-1]['span'][1] + .8)


def learning_curves(segs, value, lines, fig_dir, title=None, n_label=None, join_training=False,
                    jitter=0.0, legend_title='chords', show=True):
    '''
        One figure per measure, written into fig_dir.

        value(day, blocks, line, meas) -> (y, err) or None. err is a scalar or
            (below, above); NaN for no bar.
        lines : list of (key, label, style dict, kinds) — kinds: the segment kinds
            the line appears in ('all' and/or 'trained').
        n_label : optional seg -> text above the segment.
        join_training : join a line's points across the training days (daily figures).
    '''
    fig_dir.mkdir(parents=True, exist_ok=True)
    pooled = segs[0]['pooled']
    ms, lw, cap = (6.5, 1.5, 3) if pooled else (4.5, 1.3, 0)
    for meas in MEASURES:
        fig, ax = plt.subplots(figsize=(12, 4.2))
        _draw_background(ax, segs)
        ends, train_pts, tops = {}, {}, []
        for seg in segs:
            drawn = [l for l in lines if seg['kind'] in l[3]]
            for i, (key, _, st, _) in enumerate(drawn):
                dx = (i - (len(drawn) - 1) / 2) * jitter
                pts = [(x + dx, value(seg['day'], blocks, key, meas)) for x, blocks in seg['slots']]
                pts = [(x, v[0], v[1]) for x, v in pts if v is not None and np.isfinite(v[0])]
                if not pts:
                    continue
                xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
                es = np.array([np.broadcast_to(p[2], 2) if np.ndim(p[2]) else [p[2], p[2]] for p in pts],
                              float).T
                ax.errorbar(xs, ys, yerr=np.nan_to_num(es), fmt='none', ecolor=st['color'],
                            elinewidth=1.1 if pooled else .9, capsize=cap, zorder=3)
                ax.plot(xs, ys, color=st['color'], ls=st['ls'], lw=lw, zorder=4)
                ax.plot(xs, ys, ls='none', ms=ms, zorder=5,
                        **{k: st[k] for k in ('marker', 'mfc', 'mec', 'mew')})
                if seg['phase'] == 'pre-test':
                    ends[key, 'pre'] = (xs[-1], ys[-1])
                if seg['phase'] == 'post-test':
                    ends[key, 'post'] = (xs[0], ys[0])
                if seg['phase'] == 'training':
                    train_pts.setdefault(key, []).extend(zip(xs, ys))
                tops.append(np.nanmax(ys + np.nan_to_num(es[1])))
        for key, _, st, _ in lines:
            a, b = ends.get((key, 'pre')), ends.get((key, 'post'))
            if a and b:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=st['color'], lw=1, ls=(0, (4, 3)),
                        alpha=.45, zorder=1.5)
            if join_training and len(train_pts.get(key, [])) > 1:
                ax.plot(*zip(*sorted(train_pts[key])), color=st['color'], ls=st['ls'], lw=lw, zorder=4)

        if meas['col'] == 'success':
            ax.set_ylim(-4, 108)
            ax.axhline(100, color='0.8', lw=.8, ls=':', zorder=1)
        elif tops:
            ax.set_ylim(0, 1.06 * max(tops))
        if n_label:
            for seg in segs:
                ax.annotate(n_label(seg), (sum(seg['span']) / 2, 1), xycoords=('data', 'axes fraction'),
                            xytext=(0, 3), textcoords='offset points', ha='center', va='bottom',
                            fontsize=8, color='0.35')
        ax.set_ylabel(meas['ylabel'], fontsize=10.5)
        ax.tick_params(axis='y', labelsize=10)
        ax.grid(axis='y', color='0.91', lw=.8); ax.set_axisbelow(True)
        _draw_day_axis(ax, segs)
        handles = [Line2D([], [], ms=6, lw=1.4, label=lab, **st) for _, lab, st, _ in lines]
        leg = ax.legend(handles=handles, title=legend_title, loc='upper left', bbox_to_anchor=(1.0, 1.0),
                        frameon=False, fontsize=9, title_fontsize=9.5, labelspacing=.4, handlelength=2.6)
        leg._legend_box.align = 'left'; leg.get_title().set_fontweight('bold')
        if title:
            ax.set_title(title, fontsize=11, loc='left')
        sns.despine(ax=ax)
        fig.subplots_adjust(left=.07, right=.8, top=.92 if (n_label or title) else .97, bottom=.16)
        path = fig_dir / meas['fname']
        fig.savefig(path, dpi=200, facecolor='white')
        if show:
            plt.show()
        else:
            plt.close(fig)
