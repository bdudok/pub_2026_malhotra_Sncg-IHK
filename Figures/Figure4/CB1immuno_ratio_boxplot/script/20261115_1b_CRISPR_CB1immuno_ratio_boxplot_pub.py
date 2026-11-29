from pathlib import Path

import numpy
import statsmodels.formula.api as smf
from matplotlib import pyplot as plt
from scipy.stats import chi2

from PlotTools import jitter
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult
from Proc2P.utils import p_lookup

'''Publication version: reads its tables with res.input_table (see AnalysisResult).
Boxplot and stats of the CB1 immunostaining intensity in confocal stacks of Rosa26 and Cnr1 CRISPR mice,
as the ratio of stratum pyramidale to the other layers. Variant of 20261115_1 (which uses the difference).
Input: CB1_quantification_long.feather, one row per stack (converted from 'CB1 quantification.xlsx').
Ratio = SP / mean(SO, SR1, SR2), plotted on a linear and on a log axis'''

project_path = Path(r'D:\Shares\Data\_Processed\Confocal\CRISPR-IPSP\For CB1 quantification')
input_fn = project_path / 'CB1_quantification_long.feather'

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

col_w = 0.8
feature = 'Ratio'
ylabel = 'CB1 intensity (SP / SO, SR)'
crisprs = ('Rosa26', 'Cnr1')
lmm_test = 'LMM (animal as random intercept), likelihood ratio test'
log_ticks = (1, 1.5, 2, 2.5)

res = AnalysisResult(project_path, 'CB1immuno_ratio_boxplot',
                     title='CB1 immunostaining in Rosa26 and Cnr1 CRISPR mice (ratio)',
                     description='Stratum pyramidale intensity divided by the mean of SO, SR1 and SR2, '
                                 'per confocal stack')
data = res.input_table('stacks', input_fn, 'CB1 quantification, one row per confocal stack')
data[feature] = data['SP'] / data['Baseline']
data['LogRatio'] = numpy.log(data[feature])
res.set_params(feature=feature, input=input_fn.name)
res.set_sessions(data['StackID'], upload=False)  # confocal stacks, not imaging sessions
stat_lines = []


def sprint(s):
    print(s)
    stat_lines.append(str(s))


sprint(input_fn.name)
# the width keeps the size of a box the same as in the 4-box IPSP plot (20261013_7, figsize 4 x 3)
fig, axes = plt.subplots(ncols=2, nrows=1, figsize=(4.5, 3))
for ca in axes:
    ca.axhline(1, color='black', linestyle=':')
for xi, crispr in enumerate(crisprs):
    sub = data.loc[data['CRISPR'].eq(crispr)]
    Y = sub[feature].values
    animals = sub.groupby('Animal')[feature].mean()
    sprint(f'{crispr}: n={len(sub)} stacks, {len(animals)} animals: {list(animals.index)}')
    sprint(f'Median {feature} = {numpy.median(Y)}')
    sprint(f'Mean +- SD {feature} = {numpy.mean(Y)} +- {numpy.std(Y)}')
    sprint(f'Animal means: {animals.round(3).to_dict()}')

    # the same jitter in both panels
    x_stacks = jitter(xi, Y, s=col_w * 0.5)
    x_animals = jitter(xi, animals.values, s=col_w * 0.25)
    for ca in axes:
        ca.boxplot([Y], showfliers=False, whis=1, positions=[xi], notch=False, bootstrap=5000,
                   patch_artist=False, widths=col_w * 0.8, medianprops={'color': 'black'}, )
        ca.scatter(x_stacks, Y, color='black', marker='o', zorder=1)
        ca.scatter(x_animals, animals.values, s=25, color='red', marker='x', zorder=2)

# CRISPR effect: LMM on stacks with animal as random effect, likelihood ratio test against the null model.
# On the ratio (linear panel) and on the log of the ratio (log panel)
for model_feature in (feature, 'LogRatio'):
    md1 = smf.mixedlm(f'{model_feature} ~ CRISPR', data, groups=data['Animal']).fit(reml=False)
    null_md = smf.mixedlm(f'{model_feature} ~ 1', data, groups=data['Animal']).fit(reml=False)
    likelihood_ratio = numpy.abs(null_md.llf - md1.llf) * 2
    p = chi2.sf(likelihood_ratio, 1)
    sprint(f' {model_feature}: CRISPR effect (LMM) {p_lookup(p)}; p={p:.4f}, likelihood ratio: {likelihood_ratio}')
    res.add_test(f'{crisprs[1]} vs {crisprs[0]}, {model_feature}', lmm_test, 'chi2', likelihood_ratio, df=1,
                 n=f'{len(data)} stacks, {data["Animal"].nunique()} animals', p=p)

axes[1].set_yscale('log')
axes[1].set_yticks(log_ticks)
axes[1].set_yticklabels([str(t) for t in log_ticks])
axes[1].minorticks_off()
for ca, scale in zip(axes, ('linear', 'log')):
    ca.set_ylabel(ylabel)
    ca.set_title(scale, fontsize=12)
    ca.set_xticks(range(len(crisprs)))
    ca.set_xticklabels(crisprs)
    ca.spines['right'].set_visible(False)
    ca.spines['top'].set_visible(False)
plt.tight_layout()

res.add_data('stacks', data, 'Intensity per confocal stack')
res.add_stat('boxplot_stats', '\n'.join(stat_lines))
res.add_figure('boxplot', fig, 'Left: linear axis; right: log axis. Box: stacks; dots: stacks; red x: animal means')
res.save()
