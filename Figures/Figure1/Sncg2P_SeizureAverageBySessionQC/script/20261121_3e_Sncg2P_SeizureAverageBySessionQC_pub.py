import json
import warnings
from pathlib import Path

import numpy
import pandas

from LFP.SzDet import InstRate
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult
from Proc2P.utils import read_excel

'''Publication version: opens sessions with res.session and the DataSet with res.dataset (see AnalysisResult).
Average seizure response by cell type with time normalized to the seizure duration, and the instantaneous spike
rate of the LFP (2024-Sncg-IHK Fig 1E), from the NWB files, with the CCK cells of the cell screen
(20261120_1h_Sncg2P_QCCells.py: alt_tag 'QC', sessions Incl.QC).
The seizures (rows of the seizure table of the LFP channel) are those of the DataSet.
Per session and cell type, the mean DF/F of the cells is z scored over the session. Per seizure, 10 s before the
start, the seizure resampled to a fixed number of points, and 10 s after the stop are stored. These are averaged
over the seizures of each session first; the plot is the mean and SEM over sessions (n = sessions with a value at
the point). As 3b otherwise, which averages over all seizures. The spike rate (Hz) is the kernel density estimate of
the spike times (InstRate.SpikeTrace).
The figure is made by the plot script (run it alone to change the plot).'''

project_path = Path(r'D:\Shares\Data\old_2P\Sncg-IHK\_EXP.SncgFig1_SeizureResponses')  # DataSet, Results
nwb_path = Path(r'D:\Shares\Data\Publication_DataSharing\2024-Sncg-IHK\Calcium imaging')  # <prefix>.nwb

lfp_ch = 1
fps = 15.6  # frame rate of all sessions
window_w = int(10 * fps)  # frames before the start and after the stop
stretch_w = window_w  # points of the resampled seizure
edge = 100  # frames at the start and end of the session that are not used
rate_framesize = int(1000 / fps)  # ms, resolution of the spike rate
cell_types = ('Sncg', 'Other', 'PV')  # cell types in the DataSet
rate_key = 'SpikeRate'
alt_tag = 'QC'
plot_script = '20261121_3e_Sncg2P_SeizureAverageBySessionQC_plot.py'

stat_lines = []


def sprint(s):
    print(s)
    stat_lines.append(str(s))


def seizure_frames(session):
    '''Start and stop frame of each row of the seizure table. The times (s) are converted to LFP samples as the
    original analysis used them (the times of one cohort were stored in samples).'''
    sz = read_excel(session.get_file_with_suffix(f'_Ch{lfp_ch}_seizure_times.xlsx'))
    samples = numpy.floor(numpy.round(sz[['Sz.Start(s)', 'Sz.Stop(s)']].values * session.si['fs'], 3))
    return session.ephys.frames[samples.astype('int64')]


def spike_rate(session):
    '''spike rate of the LFP channel at each frame'''
    spike_times = read_excel(session.get_file_with_suffix(f'_Ch{lfp_ch}_spiketimes.xlsx'))['SpikeTimes(s)'].values
    rate, _ = InstRate.SpikeTrace(spike_times, rate_framesize, ret_raw_rate=True)
    frame_samples = numpy.searchsorted(session.ephys.frames, numpy.arange(session.ca.frames), side='left')
    rate_index = (frame_samples / session.si['fs'] * 1000 / rate_framesize).astype('int64')
    return numpy.where(rate_index < len(rate), rate[numpy.minimum(rate_index, len(rate) - 1)], 0)


def stretch(y, start, stop):
    '''Trace around a seizure (frames start to stop): window before, seizure resampled to stretch_w, window after.'''
    out = numpy.full(2 * window_w + stretch_w, numpy.nan)
    w0 = start - max(edge, start - window_w)
    w1 = min(len(y) - edge, stop + window_w) - stop
    out[window_w - w0:window_w] = y[start - w0:start]
    out[window_w:window_w + stretch_w] = y[numpy.linspace(start, stop, stretch_w).astype('int64')]
    out[window_w + stretch_w:window_w + stretch_w + w1] = y[stop:stop + w1]
    return out


res = AnalysisResult(project_path, 'Sncg2P_SeizureAverageBySessionQC', nwb_path=nwb_path, plot_script=plot_script,
                     title='Average seizure response by cell type, time normalized to the seizure duration, mean of '
                           'sessions, screened CCK cells (from NWB files)',
                     description='DF/F (z) of CCK/CB1 BCs, PCs and PV INs and the spike rate of the LFP around '
                                 'seizures, averaged within each session, then mean and SEM over sessions; seizures '
                                 'of the DataSet, CCK cells of the cell screen')
ds = res.dataset(project_path)
keys = (*cell_types, rate_key)


def compute_stretched():
    '''z scored mean trace of each cell type and the spike rate around each seizure, from the NWB files, with the
    session of each seizure'''
    stretched = {key: [] for key in keys}
    stretched_prefix = {key: [] for key in keys}  # session of each row of stretched
    seizures, session_cells = [], []
    for _, item in ds.get_incl(f'Incl.{alt_tag}').iterrows():
        prefix = item['Prefix']
        events = json.loads(item['Sz.Events'])
        traces, n_cells = {}, {}
        for cell_type, tag in (('Sncg', item['Sncg.Tag']), (item['Red.CellType'], item['Red.Tag'])):
            cells = ds.get_cells(prefix, tag, alt_tag=alt_tag)
            n_cells[cell_type] = len(cells)
            with res.session(None, prefix, tag=tag, lfp_ch=lfp_ch) as session:  # NWB files only (nwb_path)
                y = numpy.nanmean(session.getparam('rel')[cells], axis=0)
                traces[cell_type] = (y - numpy.nanmean(y)) / numpy.nanstd(y)
                if rate_key not in traces:
                    traces[rate_key] = spike_rate(session)
                    frames = seizure_frames(session)
        for event in events:
            start, stop = (int(f) for f in frames[event])
            seizures.append({'Cohort': item['Cohort'], 'Prefix': prefix, 'Event': event, 'StartFrame': start,
                             'StopFrame': stop, 'Duration(s)': (stop - start) / fps})
            for key, y in traces.items():
                stretched[key].append(stretch(y, start, stop))
                stretched_prefix[key].append(prefix)
        session_cells.append({'Prefix': prefix, 'Cohort': item['Cohort'], 'Seizures': len(events),
                              **{f'n_{key}': n for key, n in n_cells.items()}})
        print(prefix)
    out = {'seizures': pandas.DataFrame(seizures), 'session_cells': pandas.DataFrame(session_cells)}
    for key, y in stretched.items():
        if y:
            out[f'stretched_{key}'] = numpy.array(y)
            out[f'stretched_rows_{key}'] = pandas.DataFrame({'Prefix': stretched_prefix[key]})
    return out


data = res.cached_data('stretched', compute_stretched, descriptions={
    'seizures': 'Seizures used: start and stop frame', 'session_cells': 'Seizures and cells of each session',
    **{f'stretched_{key}': f'{key}: trace of each seizure (seizures x points), {window_w} frames before, {stretch_w} '
                           f'points of the seizure, {window_w} frames after' for key in keys},
    **{f'stretched_rows_{key}': f'{key}: session of each row of stretched_{key}' for key in keys}})
seizures = data['seizures']
used = seizures['Prefix'].unique()
for _, row in data['session_cells'].iterrows():
    sprint(f'{row["Prefix"]} ({row["Cohort"]}): {row["Seizures"]} seizures, cells: '
           + ', '.join(f'{int(row[f"n_{key}"])} {key}' for key in cell_types if pandas.notna(row.get(f'n_{key}'))))

res.set_params(lfp_ch=lfp_ch, fps=fps, window_w=window_w, stretch_w=stretch_w, edge=edge,
               rate_framesize=rate_framesize, alt_tag=alt_tag)
res.set_sessions(used, dataset=ds, upload=False)  # NWB files shared separately
sprint(f'\n{len(used)} sessions, {len(seizures)} seizures')

# average
rows = []
for key in keys:
    if f'stretched_{key}' not in data:  # no seizure of this cell type in the sessions
        continue
    y = data[f'stretched_{key}']
    prefixes = data[f'stretched_rows_{key}']['Prefix'].to_numpy(dtype=str)
    key_sessions = list(dict.fromkeys(prefixes))
    with warnings.catch_warnings():  # points where all seizures of a session are NaN (session start or end)
        warnings.simplefilter('ignore', RuntimeWarning)
        y = numpy.array([numpy.nanmean(y[prefixes == prefix], axis=0) for prefix in key_sessions])
    res.add_data(f'session_{key}', y, f'{key}: mean trace of the seizures of each session (sessions x points, rows '
                                      f'as in sessions_{key}), {window_w} frames before, {stretch_w} points of the '
                                      f'seizure, {window_w} frames after')
    res.add_data(f'sessions_{key}', pandas.DataFrame({'Prefix': key_sessions}), f'{key}: sessions of session_{key}')
    n = numpy.count_nonzero(~numpy.isnan(y), axis=0)
    rows.append(pandas.DataFrame({'Trace': key, 'Point': numpy.arange(y.shape[1]), 'Mean': numpy.nanmean(y, axis=0),
                                  'SEM': numpy.nanstd(y, axis=0, ddof=1) / numpy.sqrt(n), 'n': n}))
    sprint(f'{key}: {len(key_sessions)} sessions, {len(prefixes)} seizures')
average = pandas.concat(rows, ignore_index=True)
res.add_data('average', average, 'Mean and SEM over sessions at each point (n = sessions with a value); points: window '
                                 'before, seizure, window after')

res.add_stat('stats', '\n'.join(stat_lines))
res.save()
