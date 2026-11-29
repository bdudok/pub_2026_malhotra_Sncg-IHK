from pathlib import Path

import numpy
from matplotlib import pyplot as plt

from PlotTools import strip_ax
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult

'''Figures of the ECB_IHK_GECO_eCB_xcorr AnalysisResult (made by 20261115_3b_ECB_IHK_xcorr_result.py):
heatmap of the mean z across sessions by sigma and lag, and z by lag at the best sigma of the result.
Reads only the saved result; run it alone to change a plot.'''

project_path = Path(r'D:\Shares\Data\_Processed\2P\eCB-GRAB\_SZanalysis_final/')
identifier = 'ECB_IHK_GECO_eCB_xcorr'

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

label = 'z (r vs shuffle)'
xlabel = 'Lag (s, eCB after GECO)'

res = AnalysisResult.load(project_path, identifier)
lag_plot_sigma = res.params['best_sigma']  # s, sigma shown in the plot of z by lag
df = res.get_data('xcorr')
n_sessions = df['Prefix'].nunique()
mean_z = df.groupby(['Sigma', 'Lag'])['z'].mean().unstack('Lag')
sem_z = df.groupby(['Sigma', 'Lag'])['z'].sem().unstack('Lag')
sigmas = mean_z.index.values
lags = mean_z.columns.values

# heatmap of the mean across sessions
fig, ca = plt.subplots(figsize=(5, 3.5))
im = ca.pcolormesh(lags, numpy.arange(len(sigmas)), mean_z.values, cmap='inferno', shading='nearest')
ca.set_yticks(numpy.arange(len(sigmas)))
ca.set_yticklabels(sigmas)
ca.axvline(0, color='white', linestyle=':')
ca.set_xlabel(xlabel)
ca.set_ylabel('GECO smoothing sigma (s)')
fig.colorbar(im, ax=ca, label=f'Mean {label}')
fig.tight_layout()
res.add_figure('heatmap', fig, f'Mean z across sessions (n={n_sessions})')

# z by lag at the best sigma
fig, ca = plt.subplots(figsize=(4, 3.5))
strip_ax(ca, full=False)
m, s = mean_z.loc[lag_plot_sigma].values, sem_z.loc[lag_plot_sigma].values
ca.plot(lags, m, color='black')
ca.fill_between(lags, m - s, m + s, color='black', alpha=0.2, linewidth=0)
ca.axhline(0, color='grey', linestyle='--')
ca.axvline(0, color='black', linestyle=':')
ca.set_xlabel(xlabel)
ca.set_ylabel(label)
fig.tight_layout()
res.add_figure(f'lag_sigma{lag_plot_sigma}', fig,
               f'z by lag at sigma = {lag_plot_sigma} s, mean ± SEM across sessions (n={n_sessions})')

res.save()
