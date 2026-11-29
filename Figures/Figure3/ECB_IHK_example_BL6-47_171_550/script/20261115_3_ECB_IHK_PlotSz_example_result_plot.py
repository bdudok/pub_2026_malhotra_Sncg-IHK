from pathlib import Path

import numpy
from matplotlib import pyplot as plt

from PlotTools import strip_ax
from PlotTools.MyColorLib import get_color
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult

'''Figure of the example AnalysisResult made by 20261115_3_ECB_IHK_PlotSz_example_result.py: LFP (top) and the
mean eCB and GECO traces (bottom), seizures shaded. Reads only the saved result; run it alone to change the plot.'''

project_path = Path(r'D:\Shares\Data\_Processed\2P\eCB-GRAB\_SZanalysis_final/')
identifier = 'ECB_IHK_example_BL6-47_171_550'

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

colors = {'eCB': 'CMYKgreen', 'GECO': 'CMYKred'}

res = AnalysisResult.load(project_path, identifier)
lfp = res.get_data('lfp')
traces = res.get_data('traces')
seizures = res.get_data('seizures')

fig, ax = plt.subplots(nrows=2, figsize=(8, 4), sharex=True)
for ca in ax:
    strip_ax(ca, False)
    for t0, t1 in zip(seizures['Start'], seizures['Stop']):
        ca.axvspan(t0, t1, color='blue', alpha=0.4)

# LFP
ca = ax[0]
ca.plot(lfp['Time'], lfp['LFP'], color='black', linewidth=0.5)
ca.set_ylabel('LFP (mV)')
ca.set_ylim(*numpy.nanpercentile(lfp['LFP'], [1, 99]) * 3)

# imaging traces
ca = ax[1]
for name, color in colors.items():
    ca.plot(traces['Time'], traces[name], color=get_color(color), linewidth=2, label=name)
ca.set_ylabel('DFoF (z)')
ca.set_xlabel('Time (s)')
# tight limits around the plotted traces, with a margin of 5% of the range
values = traces[list(colors)].values
margin = 0.05 * (numpy.nanmax(values) - numpy.nanmin(values))
ca.set_ylim(numpy.nanmin(values) - margin, numpy.nanmax(values) + margin)

fig.tight_layout()
res.add_figure('LFP_with_2P', fig, 'Top: LFP. Bottom: mean eCB (green) and GECO (red). Blue: seizures')
res.save()
