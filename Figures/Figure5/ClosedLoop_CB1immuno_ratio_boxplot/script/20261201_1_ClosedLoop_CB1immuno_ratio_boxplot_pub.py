from pathlib import Path

import numpy
import statsmodels.formula.api as smf
from matplotlib import pyplot as plt
from scipy.stats import chi2

from PlotTools import jitter
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult
from Proc2P.utils import p_lookup

'''Publication version: reads its tables with res.input_table (see AnalysisResult).
Boxplot and stats of the CB1 immunostaining intensity in the closed-loop CRISPR cohorts (Figure 5 panel C).
Input: cb1ko_ihc_analysis.xlsx, 4 rows per section (pyramidal layer band and 3 background areas).
Ratio = band / mean of the 3 backgrounds, plotted on a linear and on a log axis.
Same measure and model as EXP.CRISPR_IPSP/20261115_1b, with two knockdown groups compared to the control'''

project_path = Path(r'D:\Shares\Data\_Processed\2P\eCB-GRAB\_SzAnalysis_final\EEG closed loop analysis')
input_fn = project_path / 'cb1ko_ihc_analysis.xlsx'

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

col_w = 0.8
feature = 'Ratio'
ylabel = 'CB1 intensity\n(SP / background)'
control = 'Flp-Rosa26'
# The spreadsheet has no group column. This is the only 3/4/3 split of the mice that reproduces the bars and
# error bars of the published panel (band - background, mean and SEM of sections).
groups = {control: ('SM238', 'SM239', 'SM240'),
          'Flp-Cnr1': ('SM212', 'SM213', 'SM214', 'SM227'),
          'Cre-Cnr1': ('SM220', 'SM221', 'SM222')}
knockdowns = [group for group in groups if group != control]
backgrounds = ['background1', 'background2', 'background3']
lmm_test = 'LMM (animal as random intercept), likelihood ratio test'
log_ticks = (1, 1.25, 1.5, 1.75, 2)

res = AnalysisResult(project_path, 'ClosedLoop_CB1immuno_ratio_boxplot',
                     title='CB1 immunostaining in the closed-loop CRISPR cohorts (ratio)',
                     description='Pyramidal layer intensity divided by the mean of 3 background areas, per section')
raw = res.input_table('measurements', input_fn, 'CB1 quantification, 4 measured areas per section')
raw[['Mouse', 'Section/Image']] = raw[['Mouse', 'Section/Image']].ffill()  # only filled in the band rows
data = raw.pivot(index=['Mouse', 'Section/Image'], columns='Area measured', values='Mean').reset_index()
data.columns.name = None
data = data.rename(columns={'Mouse': 'Animal', 'Section/Image': 'Section', 'band': 'SP'})
data['Section'] = data['Section'].astype(int)
data['SectionID'] = data['Animal'] + '_' + data['Section'].astype(str)
data['Group'] = data['Animal'].map({animal: group for group, animals in groups.items() for animal in animals})
data['Baseline'] = data[backgrounds].mean(axis=1)
data[feature] = data['SP'] / data['Baseline']
data['LogRatio'] = numpy.log(data[feature])
res.set_params(feature=feature, input=input_fn.name, groups=groups)
res.set_sessions(data['SectionID'], upload=False)  # histology sections, not imaging sessions
stat_lines = []


def sprint(s):
    print(s)
    stat_lines.append(str(s))


def lmm_lrt(df, model_feature):
    '''Likelihood ratio test of the effect of group (two groups in df): (likelihood ratio, p)'''
    md1 = smf.mixedlm(f'{model_feature} ~ Group', df, groups=df['Animal']).fit(reml=False)
    null_md = smf.mixedlm(f'{model_feature} ~ 1', df, groups=df['Animal']).fit(reml=False)
    likelihood_ratio = numpy.abs(null_md.llf - md1.llf) * 2
    return likelihood_ratio, chi2.sf(likelihood_ratio, 1)


sprint(input_fn.name)
fig, axes = plt.subplots(ncols=2, nrows=1, figsize=(6, 4))
for ca in axes:
    ca.axhline(1, color='black', linestyle=':')
for xi, group in enumerate(groups):
    sub = data.loc[data['Group'].eq(group)]
    Y = sub[feature].values
    animals = sub.groupby('Animal')[feature].mean()
    sprint(f'{group}: n={len(sub)} sections, {len(animals)} animals: {list(animals.index)}')
    sprint(f'Median {feature} = {numpy.median(Y)}')
    sprint(f'Mean +- SD {feature} = {numpy.mean(Y)} +- {numpy.std(Y)}')
    sprint(f'Animal means: {animals.round(3).to_dict()}')

    # the same jitter in both panels
    x_sections = jitter(xi, Y, s=col_w * 0.5)
    x_animals = jitter(xi, animals.values, s=col_w * 0.25)
    for ca in axes:
        ca.boxplot([Y], showfliers=False, whis=1, positions=[xi], notch=False, bootstrap=5000,
                   patch_artist=False, widths=col_w * 0.8, medianprops={'color': 'black'}, )
        ca.scatter(x_sections, Y, color='black', marker='o', zorder=1)
        ca.scatter(x_animals, animals.values, s=25, color='red', marker='x', zorder=2)

# Group effect: LMM on sections with animal as random effect, likelihood ratio test against the null model.
# Each knockdown against the control, Sidak-adjusted for the number of knockdown groups.
# On the ratio (linear panel) and on the log of the ratio (log panel)
for model_feature in (feature, 'LogRatio'):
    for group in knockdowns:
        sub = data.loc[data['Group'].isin((control, group))]
        lr, p = lmm_lrt(sub, model_feature)
        p_adj = 1 - (1 - p) ** len(knockdowns)
        sprint(f' {model_feature}: {group} vs {control} (LMM) {p_lookup(p_adj)}; adjusted p={p_adj:.6f}, '
               f'unadjusted p={p:.6f}, likelihood ratio: {lr}')
        res.add_test(f'{group} vs {control}, {model_feature}',
                     f'{lmm_test}, p Sidak-adjusted for {len(knockdowns)} comparisons', 'chi2', lr, df=1,
                     n=f'{len(sub)} sections, {sub["Animal"].nunique()} animals', p=p_adj)

axes[1].set_yscale('log')
axes[1].set_yticks(log_ticks)
axes[1].set_yticklabels([str(t) for t in log_ticks])
axes[1].minorticks_off()
for ca, scale in zip(axes, ('linear', 'log')):
    ca.set_ylabel(ylabel)
    ca.set_title(scale, fontsize=12)
    ca.set_xticks(range(len(groups)))
    ca.set_xticklabels(groups, rotation=45, ha='right')
    ca.spines['right'].set_visible(False)
    ca.spines['top'].set_visible(False)
plt.tight_layout()

res.add_data('sections', data, 'Intensity per section')
res.add_stat('boxplot_stats', '\n'.join(stat_lines))
res.add_figure('boxplot', fig, 'Left: linear axis; right: log axis. Box: sections; dots: sections; '
                               'red x: animal means')
res.save()
