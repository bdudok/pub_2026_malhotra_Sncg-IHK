from pathlib import Path

import numpy
import pandas
import statsmodels.formula.api as smf
from matplotlib import pyplot as plt
from scipy import stats

from PlotTools.MyColorLib import get_color
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult

plt.rcParams['font.size'] = 12
plt.rcParams['font.sans-serif'] = 'Arial'

'''Publication version: reads its tables with res.input_table (see AnalysisResult).
Effect of closed-loop opto stimulation on seizure duration (Fig 2E, Fig 3E, H, K).
The mice are not in Baserow; the inputs are the Excel tables exported by the ClosedLoop scripts.
The trigger tables were built with the scripts in
https://github.com/bdudok/ClosedLoop/tree/ClosedLoop/ClosedLoop_Measure-Export/Process_DLX_20241128_current

All triggers on seizures (TriggerTable): duration after the trigger, Light ON vs OFF. One AnalysisResult per figure
panel (experiment group): cumulative distribution with histogram inset, and a mixed model on log duration.
Follows ClosedLoop/ClosedLoop_Measure-Export/Process_DLX_20241128_current/Step04d_EstherPlot.py.
In the Dlx table, 'Control' in the virus column is the FLEX-Cas9-Rosa group and 'CHR' is FLEX-Cas9-Cnr1.'''

project_path = Path(r'D:\Shares\Data\_Processed\2P\eCB-GRAB\_SzAnalysis_final\EEG closed loop analysis')  # tables and Results
dlx_trigger_fn = project_path / 'TriggerTable_movement_2025-09-29-1003_dlx_crispr_rosa.xlsx'
sncg_trigger_fn = project_path / 'TriggerTable_movement_2025-09-29-1035_sncg_crispr.xlsx'
sncg_nocrispr_trigger_fn = project_path / 'TriggerTable_movement_2024-04-17-0952.xlsx'

virus_key = 'Virus(CHR/Control)'
site_key = 'Site(bilat/left/right/control)'
dur_key = 'Sz.Dur(s)'
motion_baseline_max = 2  # triggers with more movement in the second before are excluded
hist_bin = 5  # s
hist_max = 60  # s, also the x limit of the cumulative plots
lights = ('Off', 'On')
light_colors = {'Off': get_color('grey'), 'On': get_color('470nm')}
mixed_model_test = 'mixed model on log duration, Light fixed, mouse random'
# result identifier: (trigger table, value of the virus column, excluded animals, description of the group)
# SM227 is not in the published Sncg panels (3 mice in the legend)
duration_panels = {
    'ClosedLoop_SzDuration_Sncg': (sncg_nocrispr_trigger_fn, 'CHR', (),
                                   'CCK/CB1 BC stimulation (Sncg-FlpO, fDIO-ChR)'),
    'ClosedLoop_SzDuration_Sncg_Cnr1': (sncg_trigger_fn, 'CHR', ('SM227',),
                                        'CCK/CB1 BC stimulation, CCK/CB1 BC CB1R KO (Sncg-FlpO, '
                                        'fDIO-ChR, fDIO-Cas9-Cnr1)'),
    'ClosedLoop_SzDuration_Dlx_Rosa': (dlx_trigger_fn, 'Control', (), 'Pan-IN stimulation, control '
                                                                  '(Dlx-Cre, FLEX-ChR, FLEX-Cas9-Rosa)'),
    'ClosedLoop_SzDuration_Dlx_Cnr1': (dlx_trigger_fn, 'CHR', (), 'Pan-IN stimulation, pan-IN CB1R KO '
                                                              '(Dlx-Cre, FLEX-ChR, FLEX-Cas9-Cnr1)')}
# scripts that built the trigger tables (repo bdudok/ClosedLoop, branch ClosedLoop)
trigger_table_steps = [f'ClosedLoop/ClosedLoop_Measure-Export/Process_DLX_20241128_current/{step}' for step in
                       ('Step01_PreProcKDE.py', 'Step02_TriggerPSTH_v2m.py', 'Step03_TriggerTable_ClosedLoop.py')]

stat_lines = []


def sprint(s):
    print(s)
    stat_lines.append(str(s))


def mixed_model(df, label):
    '''
    log(duration) ~ Light, random intercept per mouse, and random Light slope if there are at least 4 mice.
    df: columns Dur, Light ('Off', 'On'), Animal. Returns F (t squared), residual df, p, and the change in percent.
    '''
    df = df.loc[df['Dur'] > 0].copy()
    df['log_dur'] = numpy.log(df['Dur'])
    df['Light'] = pandas.Categorical(df['Light'], categories=lights)
    n_mice = df['Animal'].nunique()
    re_formula = '~Light' if n_mice >= 4 else None
    fit = smf.mixedlm('log_dur ~ Light', df, groups=df['Animal'], re_formula=re_formula).fit(reml=True, use_t=True)
    term = 'Light[T.On]'
    f_value = fit.tvalues[term] ** 2
    df_resid = int(fit.df_resid)
    p = stats.f.sf(f_value, 1, df_resid)
    change = (numpy.exp(fit.params[term]) - 1) * 100
    counts = df['Light'].value_counts()
    n_text = f'{counts["Off"]} OFF, {counts["On"]} ON seizures, {n_mice} mice'
    sprint(f'{label}: {change:+.1f}% duration with Light ON, F(1, {df_resid}) = {f_value:.2f}, p = {p:.4g}; '
           f'n = {n_text}; random slope: {re_formula is not None}; converged: {fit.converged}')
    for light in lights:
        y = df.loc[df['Light'].eq(light), 'Dur']
        sprint(f'  Light {light.upper()}: median {y.median():.1f} s, mean {y.mean():.1f} s')
    res.add_test(f'Light ON vs OFF, {label}', mixed_model_test, 'F', f_value, df=f'1, {df_resid}', n=n_text, p=p)


def plot_duration(df, inset_xlabel):
    '''Cumulative distribution of duration by light, with the histogram (% of seizures per bin) as inset.'''
    fig, ax = plt.subplots(figsize=(5, 3.5), layout='constrained')
    inset = ax.inset_axes([0.6, 0.34, 0.38, 0.4])
    bins = numpy.arange(0, hist_max + hist_bin, hist_bin)
    bar_w = hist_bin * 0.45
    for i, light in enumerate(lights[::-1]):  # ON first, as in the published panel
        y = numpy.sort(df.loc[df['Light'].eq(light), 'Dur'].values)
        ax.step(y, numpy.arange(1, len(y) + 1) / len(y), where='post', color=light_colors[light],
                label=f'Light {light.upper()}')
        pct = numpy.histogram(y, bins=bins)[0] / len(y) * 100
        inset.bar(bins[:-1] + i * bar_w, pct, width=bar_w, align='edge', color=light_colors[light])
    ax.set_xlim(0, hist_max)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Seizure duration (s)')
    ax.set_ylabel('Cumulative distribution\nof seizures')
    ax.legend(frameon=False, loc='upper left')
    inset.set_xlim(0, hist_max)
    inset.set_xticks(numpy.arange(0, hist_max + 1, 20))
    inset.set_xlabel(inset_xlabel)
    inset.set_ylabel('Seizures (%)')
    for a in (ax, inset):
        a.spines[['top', 'right']].set_visible(False)
    return fig


for identifier, (trigger_fn, virus, excluded, group) in duration_panels.items():
    res = AnalysisResult(project_path, identifier, processing_steps=trigger_table_steps,
                         title=f'Closed-loop opto stimulation, seizure duration: {group}',
                         description='Duration of seizures after the trigger with Light ON vs OFF, all triggers on '
                                     'seizures')
    trig = res.input_table('trigger_table', trigger_fn, 'Trigger table of the cohort')
    sz = trig.loc[trig[virus_key].eq(virus) & ~trig['Animal'].isin(excluded) & trig['Trig.IsSeizure']
                  & trig[dur_key].notna() & trig[site_key].eq('bilat')
                  & (trig['Motion.Baseline'] < motion_baseline_max)].copy()
    sz['Light'] = numpy.where(sz['Trig.ON'], 'On', 'Off')
    sz['Dur'] = sz[dur_key]
    n_mice = sz['Animal'].nunique()
    res.set_params(trigger_table=trigger_fn.name, virus=virus, excluded_animals=excluded,
                   motion_baseline_max=motion_baseline_max, hist_bin=hist_bin, hist_max=hist_max)
    res.set_sessions(sz['Prefix'], upload=False)  # recording days, not in Baserow
    stat_lines.clear()
    sprint(f'{group}\n{trigger_fn.name}, {virus_key} = {virus}, excluded animals: {", ".join(excluded) or "none"}')
    mixed_model(sz, 'duration after trigger')
    res.add_data('triggered_seizures', sz[['Animal', 'Sex(m/f)', 'Session', 'Channel', 'Trig.Time', 'Light', 'Dur']],
                 'Triggers on seizures after the filters; Dur: seizure duration after the trigger (s)')
    res.add_figure('triggered_duration', plot_duration(sz, 'Seizure duration\nafter trigger (s)'),
                   f'Duration of seizures after the trigger, {n_mice} mice')
    res.add_stat('stats', '\n'.join(stat_lines))
    res.save()
