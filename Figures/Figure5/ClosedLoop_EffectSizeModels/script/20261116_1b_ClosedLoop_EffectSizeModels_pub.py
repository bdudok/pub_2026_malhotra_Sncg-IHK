from pathlib import Path

import numpy
import pandas
import statsmodels.formula.api as smf
from matplotlib import pyplot as plt
from scipy import stats

from PlotTools import jitter
from PlotTools.MyColorLib import get_color
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

'''Publication version: reads its tables with res.input_table (see AnalysisResult).
Closed-loop opto stimulation: effect of the light on seizure duration in each cohort, and the effect of the CB1
CRISPR deletion on it (Fig 3M). Follows
2p_code/Analysis/Sncg-IHK/EffectSizeModels/20260604_Sncg-IHK_NormDurations-Crispr.py.

Input: the trigger tables of the cohorts, triggers on seizures with Motion.Baseline < 2 and a duration after the
trigger below 60 s (the published panel was made with this limit; it is commented out in the old script).
Y is the seizure duration after the trigger, divided by the median duration of the Light OFF seizures of the same mouse.
Model 1, cohorts without Cnr1 deletion (CCK, Dlx with Rosa CRISPR): Y ~ Stim * Opsin, random intercept per mouse.
    Gives the light effect of CCK and Dlx-Rosa.
Model 2, all cohorts: Y ~ Stim * Cnr1 * Opsin, random intercept per mouse.
    Gives the light effect of CCK-Cnr1 and Dlx-Cnr1, and the effect of the Cnr1 deletion on the light effect.
The effects are linear contrasts of the model coefficients, tested with Wald z tests.
Figure: boxplot of the normalized durations (median, IQR, notch: 95% CI of the median) with the medians of the mice.'''

project_path = Path(r'D:\Shares\Data\_Processed\2P\eCB-GRAB\_SzAnalysis_final\EEG closed loop analysis')  # tables and Results

virus_key = 'Virus(CHR/Control)'
dur_key = 'Sz.Dur(s)'
motion_baseline_max = 2
dur_max = 60  # s, longer seizures are not used
# cohort: (trigger table, value of the virus column or None for all, excluded animals, opsin, Cnr1 deletion,
#          label of the CRISPR)
# In the Dlx table, 'Control' in the virus column is the FLEX-Cas9-Rosa group and 'CHR' is FLEX-Cas9-Cnr1.
# SM227 is not in the published Sncg CRISPR panels (Fig 3D-E).
cohorts = {
    'CCK': ('TriggerTable_movement_2024-04-17-0952.xlsx', None, (), 'CCK', False, 'None'),
    'CCK-Cnr1': ('TriggerTable_movement_2025-09-29-1035_sncg_crispr.xlsx', None, ('SM227',), 'CCK', True, 'Cnr1'),
    'Dlx-Rosa': ('TriggerTable_movement_2025-09-29-1003_dlx_crispr_rosa.xlsx', 'Control', (), 'Dlx', False, 'Rosa'),
    'Dlx-Cnr1': ('TriggerTable_movement_2025-09-29-1003_dlx_crispr_rosa.xlsx', 'CHR', (), 'Dlx', True, 'Cnr1')}
opsin_labels = {'CCK': 'CCK/CB1', 'Dlx': 'Dlx'}
wald_test = "Wald z test of a linear contrast, mixed model"
trigger_table_steps = [f'ClosedLoop/ClosedLoop_Measure-Export/Process_DLX_20241128_current/{step}' for step in
                       ('Step01_PreProcKDE.py', 'Step02_TriggerPSTH_v2m.py', 'Step03_TriggerTable_ClosedLoop.py')]

stat_lines = []


def sprint(s):
    print(s)
    stat_lines.append(str(s))


def contrast(fit, terms):
    '''Sum of the named coefficients: estimate, 95% CI, z and p (Wald).'''
    names = fit.params.index.tolist()
    weights = numpy.zeros(len(names))
    for term in terms:
        weights[names.index(term)] = 1
    est = float(weights @ fit.params.values)
    se = float(numpy.sqrt(weights @ fit.cov_params().values @ weights))
    z = est / se
    return {'est': est, 'CI_low': est - 1.96 * se, 'CI_high': est + 1.96 * se, 'z': z, 'p': 2 * stats.norm.sf(abs(z))}


def stars(p):
    return 'n.s.' if p >= 0.05 else '*' * (1 + int(p < 0.01) + int(p < 0.001))


res = AnalysisResult(project_path, 'ClosedLoop_EffectSizeModels', processing_steps=trigger_table_steps,
                     title='Closed-loop opto stimulation: light effect on normalized seizure duration by cohort, '
                           'and the effect of CB1 deletion',
                     description='Mixed models of seizure duration after the trigger, normalized to the median Light '
                                 'OFF duration of each mouse; light effect of each cohort and CRISPR effect as linear '
                                 'contrasts')
# load the cohorts
tables = {}
all_data = []
for cohort, (fn, virus, excluded, opsin, cnr1, _) in cohorts.items():
    if fn not in tables:
        tables[fn] = res.input_table(Path(fn).stem, project_path / fn, 'Trigger table')
    df = tables[fn]
    if virus is not None:
        df = df.loc[df[virus_key].eq(virus)]
    df = df.loc[df['Trig.IsSeizure'].eq(True) & df['Motion.Baseline'].lt(motion_baseline_max) & df[dur_key].lt(dur_max)
                & ~df['Animal'].isin(excluded)]
    df = pandas.DataFrame({'Cohort': cohort, 'Animal': df['Animal'].values, 'Prefix': df['Prefix'].values,
                           'Opsin': opsin, 'Cnr1': int(cnr1), 'Stim': df['Trig.ON'].values.astype(int),
                           'Dur': df[dur_key].values})
    # normalize to the median duration of the Light OFF seizures of the mouse
    df['Y'] = df['Dur'] / df['Animal'].map(df.loc[df['Stim'].eq(0)].groupby('Animal')['Dur'].median())
    all_data.append(df)
all_data = pandas.concat(all_data, ignore_index=True)

res.set_params(motion_baseline_max=motion_baseline_max, dur_max=dur_max,
               cohorts={k: v[:3] for k, v in cohorts.items()})
res.set_sessions(all_data['Prefix'], upload=False)  # recording days, not in Baserow
res.add_data('seizures', all_data, 'Triggers on seizures of all cohorts; Dur: seizure duration after the trigger (s), '
                                   'Y: Dur / median Dur of the Light OFF seizures of the mouse')

for cohort, sub in all_data.groupby('Cohort', sort=False):
    sprint(f'{cohort}: {len(sub)} seizures, {sub["Animal"].nunique()} mice ({", ".join(sorted(set(sub["Animal"])))})')

# model 1: light effect by opsin, cohorts without Cnr1 deletion
data1 = all_data.loc[all_data['Cnr1'].eq(0)]
formula1 = "Y ~ Stim * C(Opsin, Treatment('CCK'))"
fit1 = smf.mixedlm(formula1, data1, groups=data1['Animal']).fit()
sprint(f'\nModel 1 (cohorts without Cnr1 deletion), random intercept per mouse: {formula1}')
sprint(fit1.summary())

# model 2: light effect by CRISPR and opsin, all cohorts
formula2 = "Y ~ Stim * Cnr1 * C(Opsin, Treatment('CCK'))"
fit2 = smf.mixedlm(formula2, all_data, groups=all_data['Animal']).fit()
sprint(f'\nModel 2 (all cohorts), random intercept per mouse: {formula2}')
sprint(fit2.summary())

dlx = "C(Opsin, Treatment('CCK'))[T.Dlx]"
# cohort: (model, terms of the light effect, terms of the CRISPR effect on the light effect)
contrasts = {
    'CCK': (fit1, ['Stim'], None),
    'CCK-Cnr1': (fit2, ['Stim', 'Stim:Cnr1'], ['Stim:Cnr1']),
    'Dlx-Rosa': (fit1, ['Stim', f'Stim:{dlx}'], None),
    'Dlx-Cnr1': (fit2, ['Stim', f'Stim:{dlx}', 'Stim:Cnr1', f'Stim:Cnr1:{dlx}'], ['Stim:Cnr1', f'Stim:Cnr1:{dlx}'])}

rows = []
sprint('\nLight effect on normalized seizure duration, and effect of Cnr1 deletion on the light effect')
for cohort, (fit, stim_terms, crispr_terms) in contrasts.items():
    sub = all_data.loc[all_data['Cohort'].eq(cohort)]
    n_text = f'{len(sub)} seizures, {sub["Animal"].nunique()} mice'
    row = {'Cohort': cohort, 'Model': 1 if fit is fit1 else 2, 'n_seizures': len(sub),
           'n_mice': sub['Animal'].nunique(), 'median_norm_dur_on': sub.loc[sub['Stim'].eq(1), 'Y'].median()}
    stim = contrast(fit, stim_terms)
    row.update({f'Stim_{k}': v for k, v in stim.items()})
    sprint(f'{cohort}: light effect {stim["est"]:.3f} (95% CI {stim["CI_low"]:.3f} to {stim["CI_high"]:.3f}), '
           f'z = {stim["z"]:.2f}, p = {stim["p"]:.4g}; n = {n_text}')
    res.add_test(f'{cohort}: Light ON vs OFF, normalized seizure duration', wald_test, 'z', stim['z'], df=None,
                 n=n_text, p=stim['p'])
    if crispr_terms is not None:
        crispr = contrast(fit, crispr_terms)
        row.update({f'Crispr_{k}': v for k, v in crispr.items()})
        opsin = cohorts[cohort][3]
        osub = all_data.loc[all_data['Opsin'].eq(opsin)]
        n_text = f'{len(osub)} seizures, {osub["Animal"].nunique()} mice'
        sprint(f'  Cnr1 deletion effect on the light effect: {crispr["est"]:.3f} (95% CI {crispr["CI_low"]:.3f} to '
               f'{crispr["CI_high"]:.3f}), z = {crispr["z"]:.2f}, p = {crispr["p"]:.4g}; n = {n_text}')
        res.add_test(f'{opsin}: Cnr1 deletion vs control, light effect on normalized seizure duration', wald_test,
                     'z', crispr['z'], df=None, n=n_text, p=crispr['p'])
    rows.append(row)
effects = pandas.DataFrame(rows)
res.add_data('effects', effects, 'Per cohort: light effect (Stim) and CRISPR effect on it (Crispr) on the normalized '
                                 'duration, with 95% CI, z and p')
mouse_medians = all_data.groupby(['Cohort', 'Animal', 'Stim'], sort=False)['Y'].median().reset_index()
res.add_data('mouse_medians', mouse_medians, 'Median normalized duration of each mouse by light')

# figure: boxplots of the normalized duration with the medians of the mice
numpy.random.seed(0)  # for the bootstrap of the notches and the jitter
fig, ax = plt.subplots(figsize=(5.5, 4.5), layout='constrained')
box_w = 0.3
x_pos = dict(zip(cohorts, (0, 0.8, 2, 2.8)))
tops = {}
for _, row in effects.iterrows():
    cohort = row['Cohort']
    sub = all_data.loc[all_data['Cohort'].eq(cohort)]
    for stim, color in enumerate((get_color('grey'), get_color('470nm'))):
        x = x_pos[cohort] - box_w / 2 + stim * box_w
        ax.boxplot([sub.loc[sub['Stim'].eq(stim), 'Y']], positions=[x], widths=box_w, showfliers=False, whis=0,
                   showcaps=False, notch=True, bootstrap=5000, patch_artist=True,
                   medianprops={'color': 'black'}, boxprops={'facecolor': color})
        mice = mouse_medians.loc[mouse_medians['Cohort'].eq(cohort) & mouse_medians['Stim'].eq(stim), 'Y'].values
        ax.scatter(jitter(x, mice, s=box_w / 2), mice, s=25, color='white', edgecolor='black', zorder=3)
    tops[cohort] = max(sub.loc[sub['Stim'].eq(stim), 'Y'].quantile(0.75) for stim in (0, 1))
    ax.text(x_pos[cohort], tops[cohort] + 0.03, stars(row['Stim_p']), ha='center', va='bottom')
for opsin, pair in (('CCK', ('CCK', 'CCK-Cnr1')), ('Dlx', ('Dlx-Rosa', 'Dlx-Cnr1'))):
    y = max(tops[c] for c in pair) + 0.25
    p = effects.loc[effects['Cohort'].eq(pair[1]), 'Crispr_p'].values[0]
    ax.plot([x_pos[c] for c in pair], (y, y), color='black')
    ax.text(numpy.mean([x_pos[c] for c in pair]), y + 0.03, f'CRISPR: {stars(p)}', ha='center', va='bottom')
ax.axhline(1, color='grey', linestyle='--', linewidth=1, zorder=0)
ax.set_ylim(0, None)
ax.set_xticks(list(x_pos.values()), [f'{opsin_labels[cohorts[c][3]]}\n{cohorts[c][5]}' for c in x_pos])
ax.set_xlabel('Targeted IN / CRISPR')
ax.set_ylabel('Normalized duration')
ax.spines[['top', 'right']].set_visible(False)
res.add_figure('normalized_duration', fig,
               'Seizure duration after the trigger with Light OFF (grey) and ON (blue), normalized to the median '
               'Light OFF duration of the mouse: median, IQR, notch 95% CI of the median. Circles: medians of the '
               'mice. Symbols: Wald z tests of the light effect and of the CRISPR effect.')

res.add_stat('stats', '\n'.join(stat_lines))
res.save()
