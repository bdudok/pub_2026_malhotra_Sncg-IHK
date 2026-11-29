from pathlib import Path

import numpy
import pandas
from scipy.ndimage import gaussian_filter
from scipy.signal import decimate

from LFP.EphysFunctions import butter_bandpass_filter
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult

'''Publication version: opens sessions with res.session and the DataSet with res.dataset (see AnalysisResult).
AnalysisResult of a representative example: LFP with the mean eCB and GECO traces of one session around
seizures (as 20260930_7_ECB_IHK_PlotSz_figure.py). Saves the plotted traces of the time window; the figure is
made by the plot script, which runs when the result is saved.
One result per example: for another example, change the inputs and the identifier here and in the plot script.'''

project_path = Path(r'D:\Shares\Data\_Processed\2P\eCB-GRAB\_SZanalysis_final/')
identifier = 'ECB_IHK_example_BL6-47_171_550'
plot_script = '20261115_3_ECB_IHK_PlotSz_example_result_plot.py'

prefix = 'BL6-47_2026-01-26_placefield_171'
start_sec, stop_sec = 550, 1075
cells_tag = 'LargeROIsRe'
previous_flag = 'Procd.LargeROIsRe'
spiketag = 'AE_2'
lfp_band = (5.0, 500.0)  # Hz
lfp_decimate = 10
smooth_sec = 1  # sigma of the Gaussian smoothing of the imaging traces
trim_sec = 2  # left out at both ends of the session
min_sz_sec = 10  # shorter seizures are not marked

res = AnalysisResult(project_path, identifier, plot_script=plot_script,
                     processing_steps=['20261001_1_ECB_IHK_ConstructDataset.py',
                                       '20261001_1c_ECB_IHK_ConstructDataset-addSLROI.py',
                                       '20261002_2_ECB_IHK_PullProc.py', '20261008_1_ECB_IHK_ExcludeMice.py'],
                     title=f'Example: LFP, eCB and GECO around seizures ({prefix})',
                     description='Representative example of one session. LFP: band-pass filtered and decimated. '
                                 'eCB and GECO: mean of the ROIs (z-scored DF/F), Gaussian smoothed')
ds = res.dataset(project_path)
sessions = ds.get_incl(previous_flag)
if not sessions['Prefix'].eq(prefix).any():
    raise ValueError(f'{prefix} is not included in the DataSet with {previous_flag}')
processed_path = sessions.loc[sessions['Prefix'].eq(prefix)].iloc[0]['Path.Processed']

ecb = res.session(processed_path, prefix, tag=cells_tag, ch=0, spiketag=spiketag)
geco = res.session(processed_path, prefix, tag=cells_tag, ch=1, norip=True)
session = ecb
fps = session.fps

res.set_params(prefix=prefix, start_sec=start_sec, stop_sec=stop_sec, cells_tag=cells_tag, spiketag=spiketag,
               lfp_band=lfp_band, lfp_decimate=lfp_decimate, smooth_sec=smooth_sec, trim_sec=trim_sec,
               min_sz_sec=min_sz_sec, fps=fps)
res.set_sessions([prefix], dataset=ds)

# LFP with time in seconds
ephys_fs = session.si.info['fs']
filtrace = butter_bandpass_filter(session.ephys.trace, *lfp_band, ephys_fs, order=3)
LFPY = decimate(filtrace, lfp_decimate)
LFPX = numpy.linspace(0, len(LFPY) / ephys_fs * lfp_decimate, len(LFPY))
wh = (LFPX > start_sec) & (LFPX < stop_sec)
res.add_data('lfp', pandas.DataFrame({'Time': LFPX[wh], 'LFP': LFPY[wh]}),
             f'LFP in the time window: {lfp_band[0]}-{lfp_band[1]} Hz, {ephys_fs / lfp_decimate} Hz sampling. Time in s')

# seizures that overlap the time window
session.map_seizuretimes()
seizures = []
for sz_start, sz_stop in zip(*session.sztimes[0]):
    t0 = session.frametotime(sz_start)
    t1 = session.frametotime(sz_stop)
    if t1 - t0 > min_sz_sec and t1 > start_sec and t0 < stop_sec:
        seizures.append((t0, t1))
res.add_data('seizures', pandas.DataFrame(seizures, columns=['Start', 'Stop']),
             f'Seizures longer than {min_sz_sec} s that overlap the time window. Time in s')

# mean traces of the two channels
trim = int(trim_sec * fps)
ImgX = numpy.arange(trim, session.ca.frames - trim) / fps
wh = (ImgX > start_sec) & (ImgX < stop_sec)
traces = {'Time': ImgX[wh]}
sigma = int(smooth_sec * fps)
for signal, name in zip((ecb, geco), ('eCB', 'GECO')):
    ImgY = numpy.nanmean(signal.getparam('ntr'), axis=0)[trim:-trim]
    # NaN-aware smoothing: weighted average of the valid frames within the kernel, so NaNs don't leave gaps
    valid = numpy.isfinite(ImgY)
    smY = gaussian_filter(numpy.where(valid, ImgY, 0), sigma=sigma) / gaussian_filter(valid.astype(float),
                                                                                       sigma=sigma)
    traces[name] = smY[wh]
res.add_data('traces', pandas.DataFrame(traces),
             'Mean of the ROIs (z-scored DF/F) in the time window, smoothed. Time in s')

res.save()  # runs the plot script
