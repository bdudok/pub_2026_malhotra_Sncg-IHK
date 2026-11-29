from pathlib import Path

import numpy
import pandas
from matplotlib import pyplot as plt
from scipy import stats

from LFP.SzDet import InstRate
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult
from Proc2P.utils import read_excel

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

'''Publication version: opens sessions with res.session and the DataSet with res.dataset (see AnalysisResult).
Activity of CCK/CB1 BCs, PCs and PV INs in 1 s bins sorted by the spike rate of the LFP, excluding running
(2024-Sncg-IHK Fig 1G), from the NWB files, with the CCK cells of the cell screen (20261120_1h_Sncg2P_QCCells.py:
alt_tag 'QC', sessions Incl.QC).
Per session:
    traces: mean DF/F of the cells of each cell type, and the spike rate of the LFP (InstRate.SpikeTrace on the spike
        times) at each frame. The first and last 100 frames are not used.
    running: frames with movement (ImagingSession.get_mobility_periods) and the 10 s after are not used.
    each trace is normalized to 0..1 (1st to 99th percentile, clipped).
    the session is cut into 1 s windows; the windows are sorted by their mean spike rate and divided into 25 bins of
        equal count; the value of a bin is the mean over its windows of the window means of each trace.
Plot: mean and SEM over sessions per bin. Pearson R of the mean curve of each cell type vs the mean curve of the
spike rate (25 bins), descriptive only.
Stats: per session, Spearman r of each cell type's bins vs the spike rate bins; Fisher z averaged per mouse;
one-sample t-test of the mouse means vs 0 (n = mice).'''

project_path = Path(r'D:\Shares\Data\old_2P\Sncg-IHK\_EXP.SncgFig1_SeizureResponses')  # DataSet, Results
nwb_path = Path(r'D:\Shares\Data\Publication_DataSharing\2024-Sncg-IHK\Calcium imaging')  # <prefix>.nwb

lfp_ch = 1
fps = 15.6  # frame rate of all sessions
edge = 100  # frames at the start and end of the session that are not used
rate_framesize = int(1000 / fps)  # ms, resolution of the spike rate
window = int(fps * 1)  # frames per window
after_movement = int(fps * 10)  # frames after movement that are not used
n_bins = 25
# cell type in the DataSet: (label, color)
cell_types = {'Sncg': ('CCK/CB1 BC', '#4ab5c1'), 'Other': ('PC', '#e69f00'), 'PV': ('PV IN', '#ec008c')}
rate_key = 'SpikeRate'
alt_tag = 'QC'

stat_lines = []


def sprint(s):
    print(s)
    stat_lines.append(str(s))


def spike_rate(session):
    '''spike rate of the LFP channel at each frame'''
    spike_times = read_excel(session.get_file_with_suffix(f'_Ch{lfp_ch}_spiketimes.xlsx'))['SpikeTimes(s)'].values
    rate, _ = InstRate.SpikeTrace(spike_times, rate_framesize, ret_raw_rate=True)
    frame_samples = numpy.searchsorted(session.ephys.frames, numpy.arange(session.ca.frames), side='left')
    rate_index = (frame_samples / session.si['fs'] * 1000 / rate_framesize).astype('int64')
    return numpy.where(rate_index < len(rate), rate[numpy.minimum(rate_index, len(rate) - 1)], 0)


def running_mask(session):
    '''frames with movement in them or in the preceding 10 s'''
    moving = session.get_mobility_periods(True, expand=0, return_mask=True)[-1].astype(int)
    # frame i is excluded if any of frames i - after_movement ... i moved
    counts = numpy.cumsum(numpy.concatenate((numpy.zeros(after_movement + 1, dtype=int), moving)))
    return (counts[after_movement + 1:] - counts[:-(after_movement + 1)]) > 0


def norm(y):
    '''1st percentile to 0, 99th percentile to 1, clipped'''
    y = y - numpy.nanpercentile(y, 1)
    y = numpy.maximum(0, y)
    y /= numpy.nanpercentile(y, 99)
    return numpy.minimum(1, y)


def sorted_bins(traces, source):
    '''mean of each trace in 25 bins of 1 s windows sorted by the source trace: {key: bins}'''
    n_windows = len(traces[source]) // window
    means = {key: numpy.nanmean(y[:n_windows * window].reshape(n_windows, window), axis=1)
             for key, y in traces.items()}
    order = numpy.array([i for i in numpy.argsort(means[source]) if not numpy.isnan(means[source][i])])
    edges = (numpy.arange(n_bins + 1) * len(order) / n_bins).astype('int64')
    return {key: numpy.array([numpy.nanmean(m[order[edges[i]:edges[i + 1]]]) for i in range(n_bins)])
            for key, m in means.items()}


res = AnalysisResult(project_path, 'Sncg2P_SpikeRateSortedQC', nwb_path=nwb_path,
                     title='Activity by cell type in 1 s bins sorted by LFP spike rate, screened CCK cells (from NWB '
                           'files)',
                     description='Normalized DF/F of CCK/CB1 BCs, PCs and PV INs and the LFP spike rate in 25 bins of '
                                 '1 s windows sorted by spike rate, excluding running; CCK cells of the cell screen')
ds = res.dataset(project_path)


def compute_binned():
    '''sorted bins of each session, from the NWB files'''
    rows, sessions = [], []
    for _, item in ds.get_incl(f'Incl.{alt_tag}').iterrows():
        prefix = item['Prefix']
        traces, n_cells = {}, {}
        for cell_type, tag in (('Sncg', item['Sncg.Tag']), (item['Red.CellType'], item['Red.Tag'])):
            cells = ds.get_cells(prefix, tag, alt_tag=alt_tag)
            n_cells[cell_type] = len(cells)
            with res.session(None, prefix, tag=tag, lfp_ch=lfp_ch) as session:  # NWB files only (nwb_path)
                traces[cell_type] = numpy.nanmean(session.getparam('rel')[cells], axis=0)
                if rate_key not in traces:
                    traces[rate_key] = spike_rate(session)
                    has_treadmill = bool(numpy.count_nonzero(session.pos.smspd))
                    excluded = running_mask(session)
        excluded[:edge] = True
        excluded[-edge:] = True
        normed = {}
        for key, y in traces.items():
            y = numpy.array(y, dtype='float')
            y[excluded] = numpy.nan
            normed[key] = norm(y)
        for key, y in sorted_bins(normed, rate_key).items():
            rows.append(pandas.DataFrame({'Prefix': prefix, 'Cohort': item['Cohort'], 'Animal': item['Animal'],
                                          'Trace': key, 'Bin': numpy.arange(n_bins), 'Value': y}))
        sessions.append({'Prefix': prefix, 'Cohort': item['Cohort'], 'Animal': item['Animal'],
                         **{f'n_{key}': n for key, n in n_cells.items()}, 'HasTreadmill': has_treadmill,
                         'UsedFrames': int(numpy.count_nonzero(~excluded)), 'Frames': len(excluded)})
        print(prefix)
    return {'binned': pandas.concat(rows, ignore_index=True), 'sessions': pandas.DataFrame(sessions)}


data = res.cached_data('binned', compute_binned, descriptions={
    'binned': 'Value of each trace in each spike rate bin, per session (normalized 0..1)',
    'sessions': 'Sessions: cells per cell type, frames used (not running)'})
binned, sessions = data['binned'], data['sessions']
used = sessions['Prefix'].tolist()
for _, row in sessions.iterrows():
    sprint(f'{row["Prefix"]} ({row["Cohort"]}): '
           + ', '.join(f'{int(row[f"n_{key}"])} {key}' for key in cell_types if pandas.notna(row.get(f'n_{key}')))
           + f'; {row["UsedFrames"] / fps:.0f} s not running of {row["Frames"] / fps:.0f} s'
           + ('' if row['HasTreadmill'] else '; NO TREADMILL DATA, running not excluded'))

res.set_params(lfp_ch=lfp_ch, fps=fps, edge=edge, rate_framesize=rate_framesize, window=window,
               after_movement=after_movement, n_bins=n_bins, alt_tag=alt_tag)
res.set_sessions(used, dataset=ds, upload=False)  # NWB files shared separately
sprint(f'\n{len(used)} sessions, {sessions["Animal"].nunique()} mice')

# mean and SEM over sessions
summary = binned.groupby(['Trace', 'Bin'])['Value'].agg(
    Mean='mean', SEM=lambda x: x.std(ddof=1) / numpy.sqrt(x.count()), n='count').reset_index()
res.add_data('summary', summary, 'Mean and SEM over sessions per bin')
rate_mean = summary.loc[summary['Trace'].eq(rate_key)].set_index('Bin')['Mean']

# per session Spearman r of each cell type vs the spike rate (the bins are not independent; n = mice)
wide = binned.pivot_table(index=['Prefix', 'Animal', 'Bin'], columns='Trace', values='Value').reset_index()
session_r = []
for (prefix, animal), sub in wide.groupby(['Prefix', 'Animal']):
    for key in cell_types:
        if key in sub and sub[key].notna().any():
            session_r.append({'Prefix': prefix, 'Animal': animal, 'Trace': key,
                              'SpearmanR': stats.spearmanr(sub[rate_key], sub[key]).statistic})
session_r = pandas.DataFrame(session_r)
session_r['FisherZ'] = numpy.arctanh(session_r['SpearmanR'])
mouse_z = session_r.groupby(['Trace', 'Animal'])['FisherZ'].mean().reset_index()
mouse_z['SpearmanR'] = numpy.tanh(mouse_z['FisherZ'])
res.add_data('session_r', session_r, 'Spearman r of each cell type vs spike rate (25 bins), per session')
res.add_data('mouse_r', mouse_z, 'Fisher z of the Spearman r averaged per mouse, and the r it corresponds to')

for key, (label, _) in cell_types.items():
    sub = summary.loc[summary['Trace'].eq(key)].set_index('Bin')['Mean']
    if len(sub) == 0:
        continue
    r_mean_curve = stats.pearsonr(rate_mean.loc[sub.index], sub).statistic
    z = mouse_z.loc[mouse_z['Trace'].eq(key), 'FisherZ']
    t = stats.ttest_1samp(z, 0)
    n_sessions = session_r['Trace'].eq(key).sum()
    sprint(f'{label}: Pearson R of mean curves vs spike rate = {r_mean_curve:.2f} (descriptive); per-session Spearman r '
           f'= {session_r.loc[session_r["Trace"].eq(key), "SpearmanR"].mean():.2f} '
           f'± {session_r.loc[session_r["Trace"].eq(key), "SpearmanR"].sem():.2f} (mean ± SEM, {n_sessions} sessions); '
           f'one-sample t-test of mouse mean Fisher z vs 0: t({len(z) - 1}) = {t.statistic:.2f}, p = {t.pvalue:.2g}, '
           f'n = {len(z)} mice')

fig, ax = plt.subplots(figsize=(4, 4), layout='constrained')
styles = {rate_key: ('Spike rate', 'black'), **cell_types}
for key, (label, color) in styles.items():
    sub = summary.loc[summary['Trace'].eq(key)]
    if len(sub) == 0:
        continue
    ax.plot(sub['Bin'], sub['Mean'], color=color, label=label)
    ax.fill_between(sub['Bin'], sub['Mean'] - sub['SEM'], sub['Mean'] + sub['SEM'], color=color, alpha=0.3,
                    linewidth=0)
ax.set_xticks([0, n_bins - 1], ['min', 'max'])
ax.set_xlim(0, n_bins - 1)
ax.set_xlabel('Spike rate rank')
ax.set_ylabel('Normalized DF/F or spike rate')
ax.legend(frameon=False, loc='upper left')
ax.spines[['top', 'right']].set_visible(False)
res.add_figure('spike_rate_sorted', fig, 'Mean and SEM over sessions; 1 s windows sorted by LFP spike rate in 25 '
                                         'bins, running excluded')

res.add_stat('stats', '\n'.join(stat_lines))
res.save()
