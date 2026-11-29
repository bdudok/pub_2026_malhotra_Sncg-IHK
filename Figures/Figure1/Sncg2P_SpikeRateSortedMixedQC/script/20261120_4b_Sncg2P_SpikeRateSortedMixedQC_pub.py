from pathlib import Path

import numpy
import pandas
import statsmodels.formula.api as smf
from matplotlib import pyplot as plt

from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

'''Publication version: opens the DataSet with res.dataset (see AnalysisResult).
Statistics of the activity of CCK/CB1 BCs, PCs and PV INs vs the LFP spike rate in the 25 spike rate sorted bins
(2024-Sncg-IHK Fig 1G), with every session as a data point and the mouse as a random effect; CCK cells of the cell
screen.
Input: the per session bins of 3c (Sncg2P_SpikeRateSortedQC, data 'binned').
Per session and cell type: least squares slope of the cell type's bins vs the spike rate bins (both normalized 0..1).
A slope of +1 or -1 means the cell type's modulation is as large as the spike rate's (unity line).
The expected direction of each cell type is set in advance (CCK/CB1 BC inverse, PC and PV IN positive).
Tests, per cell type: linear mixed model with a random intercept per mouse (statsmodels MixedLM, REML), Wald z test of
the intercept:
    vs null: slope ~ 1, intercept vs 0.
    vs unity: (slope - expected) ~ 1, intercept vs 0, where expected is +1 or -1.'''

project_path = Path(r'D:\Shares\Data\old_2P\Sncg-IHK\_EXP.SncgFig1_SeizureResponses')  # DataSet, Results

source_result = 'Sncg2P_SpikeRateSortedQC'
rate_key = 'SpikeRate'
# cell type in the DataSet: (label, color, expected slope vs spike rate)
cell_types = {'Sncg': ('CCK/CB1 BC', '#4ab5c1', -1), 'Other': ('PC', '#e69f00', 1), 'PV': ('PV IN', '#ec008c', 1)}

stat_lines = []


def sprint(s):
    print(s)
    stat_lines.append(str(s))


def intercept_test(values, animals):
    '''mixed model values ~ 1 with a random intercept per mouse: estimate, SE, mouse variance, z, p'''
    df = pandas.DataFrame({'y': values, 'Animal': animals})
    fit = smf.mixedlm('y ~ 1', df, groups=df['Animal']).fit(reml=True)
    return (fit.params['Intercept'], fit.bse['Intercept'], fit.cov_re.iloc[0, 0], fit.tvalues['Intercept'],
            fit.pvalues['Intercept'])


res = AnalysisResult(project_path, 'Sncg2P_SpikeRateSortedMixedQC', steps=['20261120_3c_Sncg2P_SpikeRateSortedQC_pub.py'],
                     title='Activity by cell type vs LFP spike rate: per session slopes, mixed model, screened CCK '
                           'cells',
                     description='Slope of each cell type vs the LFP spike rate in the 25 spike rate sorted bins of 3c, '
                                 'per session; mixed model with mouse as random effect, tested vs 0 and vs the unity '
                                 'line in the expected direction; CCK cells of the cell screen')
ds = res.dataset(project_path)
binned = AnalysisResult.load(project_path, source_result).get_data('binned')

wide = binned.pivot_table(index=['Prefix', 'Cohort', 'Animal', 'Bin'], columns='Trace', values='Value').reset_index()
rows = []
for (prefix, cohort, animal), sub in wide.groupby(['Prefix', 'Cohort', 'Animal']):
    for key in cell_types:
        if key not in sub or sub[key].isna().all():
            continue
        rows.append({'Prefix': prefix, 'Cohort': cohort, 'Animal': animal, 'Trace': key,
                     'Slope': numpy.polyfit(sub[rate_key].values, sub[key].values, 1)[0]})
session_values = pandas.DataFrame(rows)

res.set_params(source_result=source_result, n_bins=int(binned['Bin'].nunique()),
               expected_slope={key: v[2] for key, v in cell_types.items()})
res.set_sessions(session_values['Prefix'].unique(), dataset=ds, upload=False)  # NWB files shared separately
res.add_data('session_values', session_values, 'Slope of each cell type vs spike rate, per session')

for key, (label, _, expected) in cell_types.items():
    sub = session_values.loc[session_values['Trace'].eq(key)]
    if len(sub) == 0:
        continue
    n_text = f'{len(sub)} sessions, {sub["Animal"].nunique()} mice'
    sprint(f'{label}: slope vs spike rate {sub["Slope"].mean():.3f} ± {sub["Slope"].sem():.3f} (mean ± SEM over '
           f'sessions), n = {n_text}')
    for comparison, reference in (('vs 0', 0), (f'vs unity ({expected:+d})', expected)):
        est, se, mouse_var, z, p = intercept_test(sub['Slope'].values - reference, sub['Animal'].values)
        sprint(f'    {comparison}: mixed model slope {est + reference:.3f} ± {se:.3f}, mouse variance {mouse_var:.2g}; '
               f'z = {z:.2f}, p = {p:.2g}')
        res.add_test(f'{label}, slope vs spike rate {comparison}',
                     'linear mixed model, random intercept per mouse, Wald test', 'z', z, None, n_text, p)

fig, ax = plt.subplots(figsize=(3, 4), layout='constrained')
animals = sorted(session_values['Animal'].unique())
markers = dict(zip(animals, 'osD^vP*Xh<>p'))
rng = numpy.random.default_rng(0)
keys = [key for key in cell_types if session_values['Trace'].eq(key).any()]
for i, key in enumerate(keys):
    sub = session_values.loc[session_values['Trace'].eq(key)]
    for animal, a_sub in sub.groupby('Animal'):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(a_sub)), a_sub['Slope'], color=cell_types[key][1],
                   marker=markers[animal], s=20, edgecolor='none')
    ax.plot([i - 0.25, i + 0.25], [sub['Slope'].mean()] * 2, color='black')
for y in (-1, 0, 1):
    ax.axhline(y, color='grey', linewidth=0.5, linestyle='-' if y == 0 else ':')
ax.set_xticks(range(len(keys)), [cell_types[key][0] for key in keys], rotation=30, ha='right')
ax.set_ylabel('Slope vs spike rate')
ax.spines[['top', 'right']].set_visible(False)
res.add_figure('session_slopes', fig, 'Per session slope vs spike rate; marker = mouse, line = mean over sessions, '
                                      'dotted = unity (±1)')

res.add_stat('stats', '\n'.join(stat_lines))
res.save()
