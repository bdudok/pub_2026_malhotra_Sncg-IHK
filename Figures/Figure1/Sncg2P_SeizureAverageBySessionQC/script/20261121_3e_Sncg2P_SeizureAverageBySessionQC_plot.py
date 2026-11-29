from pathlib import Path

import numpy
from matplotlib import pyplot as plt

from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

'''Figure of the Sncg2P_SeizureAverageBySessionQC AnalysisResult (made by
20261121_3e_Sncg2P_SeizureAverageBySessionQC.py): mean and SEM over sessions of the seizure average, time normalized
to the seizure duration, by cell type and for the spike rate (2024-Sncg-IHK Fig 1E).
Reads only the saved result; run it alone to change the plot.'''

project_path = Path(r'D:\Shares\Data\old_2P\Sncg-IHK\_EXP.SncgFig1_SeizureResponses')  # Results
identifier = 'Sncg2P_SeizureAverageBySessionQC'

# trace: (label, color); plotted in this order
styles = {'SpikeRate': ('Spike rate', 'black'), 'Sncg': ('CCK/CB1 BC', '#4ab5c1'), 'Other': ('PC', '#e69f00'),
          'PV': ('PV IN', '#ec008c')}

res = AnalysisResult.load(project_path, identifier)
average = res.get_data('average')
fps = res.params['fps']
window_w = res.params['window_w']
stretch_w = res.params['stretch_w']

fig, ax = plt.subplots(figsize=(8, 3.5), layout='constrained')
ax.axvspan(window_w, window_w + stretch_w, color='grey', alpha=0.2, linewidth=0)
ax.axhline(0, color='black', linestyle=':', linewidth=1)
for key, (label, color) in styles.items():
    sub = average.loc[average['Trace'].eq(key)]
    if len(sub) == 0:
        continue
    ax.plot(sub['Point'], sub['Mean'], color=color, label=label)
    ax.fill_between(sub['Point'], sub['Mean'] - sub['SEM'], sub['Mean'] + sub['SEM'], color=color, alpha=0.3,
                    linewidth=0)
ticks = numpy.arange(0, 101, 25)
ax.set_xticks(window_w + ticks / 100 * stretch_w, ticks)
ax.set_xlabel('% of seizure duration')
ax.set_ylabel('DF/F (z) or spike rate (Hz)')
bar_x = window_w + stretch_w + window_w - 2 * fps
bar_y = ax.get_ylim()[1] * 0.9
ax.plot((bar_x, bar_x + fps), (bar_y, bar_y), color='black')
ax.text(bar_x + fps / 2, bar_y, '1 s', ha='center', va='bottom')
ax.legend(frameon=False, loc='upper left')
ax.spines[['top', 'right']].set_visible(False)
res.add_figure('seizure_average', fig, 'Mean and SEM over sessions (each the mean of its seizures); shaded: seizure, '
                                       'time normalized to its duration; the scale bar applies before and after the '
                                       'seizure')
res.save()
