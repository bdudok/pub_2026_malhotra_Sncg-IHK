from pathlib import Path

import pandas
from matplotlib import pyplot as plt

from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

'''Figure of the Sncg2P_SeizureResponseQC AnalysisResult (made by 20261120_3_Sncg2P_SeizureResponseQC.py): seizure
response of the sessions by cell type (2024-Sncg-IHK Fig 1F), with the mean of each mouse joined between the cell
types imaged together, and the p values of the paired CCK/CB1 BC comparisons.
Reads only the saved result; run it alone to change the plot.'''

project_path = Path(r'D:\Shares\Data\old_2P\Sncg-IHK\_EXP.SncgFig1_SeizureResponses')  # Results
identifier = 'Sncg2P_SeizureResponseQC'

# cell type in the DataSet: (label, color), in plot order
cell_types = {'Other': ('PC', '#e69f00'), 'Sncg': ('CCK/CB1 BC', '#4ab5c1'), 'PV': ('PV IN', '#ec008c')}
reference = 'Sncg'  # cell type the others are compared with

res = AnalysisResult.load(project_path, identifier)
sessions = res.get_data('session_means')
mouse_means = res.get_data('mouse_means').set_index('Animal')
paired_tests = res.get_data('paired_tests').set_index('CellType')
positions = {key: i for i, key in enumerate(cell_types)}

fig, ax = plt.subplots(figsize=(3.5, 4), layout='constrained')
for key, (label, color) in cell_types.items():
    y = sessions.loc[sessions['CellType'].eq(key), 'szResp_percent'].values
    ax.boxplot([y], positions=[positions[key]], widths=0.6, showfliers=False, patch_artist=True,
               medianprops={'color': 'black'}, boxprops={'facecolor': color})
ax.axhline(0, color='black', linestyle=':', linewidth=1)
# mean of each mouse, a line from its CCK/CB1 BC mean to its PC or PV IN mean
for animal, row in mouse_means.iterrows():
    for key in paired_tests.index:
        if pandas.notna(row.get(key)):
            ax.plot([positions[reference], positions[key]], [row[reference], row[key]], color='grey', linewidth=0.8,
                    marker='o', markersize=3, zorder=3)
# brackets: reference vs each other cell type, above the boxes
top = ax.get_ylim()[1]
step = 0.08 * (top - ax.get_ylim()[0])
for key, test in paired_tests.iterrows():
    x0, x1 = positions[reference], positions[key]
    ax.plot([x0, x0, x1, x1], [top - step * 0.25, top, top, top - step * 0.25], color='black', linewidth=1)
    ax.text((x0 + x1) / 2, top, f'p = {test["p"]:.2g}', ha='center', va='bottom')
ax.set_ylim(top=top + step * 1.5)
ax.set_xticks(list(positions.values()), [label.replace(' BC', '\nBC') for label, _ in cell_types.values()])
ax.set_ylabel('Seizure response (DF/F %)')
ax.spines[['top', 'right']].set_visible(False)
res.add_figure('seizure_response', fig, 'Seizure response of the sessions by cell type: median, IQR, whiskers 1.5 '
                                        'IQR. Grey: mean of each mouse, lines join the cell types imaged together. '
                                        'Brackets: CCK/CB1 BC vs PC or PV IN, paired within the sessions where both '
                                        'were imaged (mixed model on the difference)')
res.save()
