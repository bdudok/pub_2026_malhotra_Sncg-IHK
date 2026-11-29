from pathlib import Path

import numpy
from matplotlib import pyplot as plt

from PlotTools import jitter
from PlotTools.MyColorLib import get_color
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult

'''Figures of the CRISPR_WIN_oeIPSP AnalysisResult (made by 20261115_7b_CRISPR_WIN_oeIPSP_result.py):
waveforms by CRISPR and drug, and the boxplot of the session responses. Reads only the saved result;
run it alone to change a plot.'''

project_path = Path(r'D:\Shares\Data\_Processed\2P\CRISPR-IPSP/_WIN_effect')

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

col_w = 0.8
colors = ('black', 'CMYKgreen',)
ylabel_wave = 'DFoF'
ylabel_box = 'Response (DF/F)'

res = AnalysisResult.load(project_path, 'CRISPR_WIN_oeIPSP')
stypes = res.params['stypes']
crisprs = res.params['crisprs']
feature = res.params['feature']
drug_label = res.params['drug_label']
drug_name = res.params['drug_name']
plot_range = res.params['plot_range']

# waveforms
waveforms = res.get_data('waveforms')
fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(8, 4), sharex=True, sharey=True)
for ca, crispr in zip(ax, crisprs):
    ca.spines['right'].set_visible(False)
    ca.spines['top'].set_visible(False)
    ca.axvline(0, color='black', alpha=0.8)
    ca.axhline(0, color='black', linestyle=':')
    ca.set_xlabel('Time (ms)')
    ca.set_title(crispr)
    for color, stype, label in zip(colors, stypes, ('Vehicle', drug_label)):
        sub = waveforms.loc[waveforms['CRISPR'].eq(crispr) & waveforms['Group'].eq(stype)]
        ca.plot(sub['Time'], sub['Mean'], label=label, color=get_color(color))
        ca.fill_between(sub['Time'], sub['Lower'], sub['Upper'], alpha=0.4, color=get_color(color))
ca.set_ylim(-0.2, 0.05)
ca.set_xticks(numpy.arange(plot_range[0], plot_range[1] + 0.01, 0.1) * 1000)
ax[0].set_ylabel(ylabel_wave)
ca.legend(loc='lower right')
fig.tight_layout()
res.add_figure('waveforms', fig, 'Mean of the cell averages +- SD')

# boxplot of the session responses
data = res.get_data('responses')
fig, ca = plt.subplots(ncols=1, nrows=1, figsize=(4, 3))
ca.axhline(0, color='black', linestyle=':')
xticks = []
xticklabels = []
for ci, crispr in enumerate(crisprs):
    csub = data.loc[data['CRISPR'].eq(crispr)]
    for si, stype in enumerate(stypes):
        xi = ci * (len(stypes) + 1) + si
        sub = csub.loc[csub['Group'].eq(stype)]
        Y = sub[feature].values
        animals = sub.groupby('Animal')[feature].mean().values
        xticks.append(xi)
        xticklabels.append(('Veh', drug_name)[si])
        ca.boxplot([Y], showfliers=False, whis=1, positions=[xi], notch=False, bootstrap=5000,
                   patch_artist=False, widths=col_w * 0.8, medianprops={'color': 'black'}, )
        ca.scatter(jitter(xi, Y, s=col_w * 0.5), Y, color='black', marker='o', zorder=1)
        ca.scatter(jitter(xi, animals, s=col_w * 0.25), animals, s=25, color='red', marker='x', zorder=2)
    ca.text(ci * (len(stypes) + 1) + 0.5, 1.0, crispr, transform=ca.get_xaxis_transform(), ha='center', va='bottom')
ca.set_ylabel(ylabel_box)
ca.set_xticks(xticks)
ca.set_xticklabels(xticklabels)
ca.spines['right'].set_visible(False)
ca.spines['top'].set_visible(False)
fig.tight_layout()
res.add_figure('boxplot', fig, 'Box: sessions; dots: sessions; red x: animal means')

res.save()
