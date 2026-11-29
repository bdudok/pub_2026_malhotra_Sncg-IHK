from pathlib import Path

import numpy
import pandas
import statsmodels.formula.api as smf
from scipy import stats
from scipy.stats import chi2

from Proc2P.Analysis.AnalysisClasses import PSTH, EventMasks
from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult
from Proc2P.utils import p_lookup, touch_path

'''Publication version: opens sessions with res.session and the DataSet with res.dataset (see AnalysisResult).
AnalysisResult of the WIN effect on the optogenetically evoked IPSP in Rosa26 and Cnr1 CRISPR mice:
mean waveforms by CRISPR and drug, per-session responses, and the stats.
Needs the processed sessions and the DataSet (included sessions and cells): the PSTH is built here from the cells
included by brightness (labelDS2), as in 20261011_6. The waveforms and responses are computed as in 20261011_6,
the stats as in 20261013_7. The figures are made by the plot script from the saved result.'''

project_path = Path(r'D:\Shares\Data\_Processed\2P\CRISPR-IPSP/_WIN_effect')
plot_script = '20261115_7b_CRISPR_WIN_oeIPSP_result_plot.py'

complete_flag = 'Proc.CellScreen'
cells_tag = 'CellsGReg'
opsin = 'Sncg'
tab_name = None  # TabName of the drug experiment in the DataSet; has to be set if there are several
ch = 0
stypes = ('veh', 'drug')
crisprs = ('Rosa26', 'Cnr1')
feature = 'Response'
fps = 288.8
plot_range = (-0.25, 0.5)
window_w = int(fps)
baseline = (-1, -0.1)
resp = (0.025, 0.075)
pull_tag = 'OptoPulse'
param_key = 'rel'
nan_end = int(window_w + 0.025 * fps) + 1
plot_slice = slice(*[int(window_w + x * fps) for x in plot_range])
bl_slice = slice(*[int(window_w + x * fps) for x in baseline])
resp_slice = slice(*[int(window_w + x * fps) for x in resp])
lmm_test = 'LMM (animal as random intercept), likelihood ratio test'

res = AnalysisResult(project_path, 'CRISPR_WIN_oeIPSP', plot_script=plot_script,
                     processing_steps=['20261001_1_CRISPR_WIN_ConstructDataset.py',
                                       '20261001_2a_CRISPR_WIN_GeviReg.py', '20261010_2_CRISPR_WIN_DilPullProc2.py',
                                       '20261010_3_CRISPR_WIN_pull-Vm2.py', '20261013_4_CRISPR_WIN_cellScreen2-IPSP.py',
                                       '20261013_5_CRISPR_WIN-cellScreen-labelDS2.py'],
                     description='Optogenetically evoked IPSP in vehicle and drug sessions. Response: mean DF/F '
                                 '25-75 ms after the pulse minus the baseline, per session (mean of the cell averages)')
savepath = touch_path(res.project_folder, '_plots')  # PSTH of this run
ds = res.dataset(project_path)
# included sessions of the opsin that have included cells, and a vehicle and a drug session in the pair
all_sessions = ds.get_incl(complete_flag)
has_cells_mask = [ds.get_cells(prefix, cells_tag) is not None for prefix in all_sessions['Prefix'].values]
opsin_sessions = all_sessions[has_cells_mask]
opsin_sessions = opsin_sessions.loc[opsin_sessions['Opsin'].eq(opsin)]
veh_sess = opsin_sessions.loc[opsin_sessions['SessionType'].eq(stypes[0])]
drug_sess = opsin_sessions.loc[opsin_sessions['SessionType'].eq(stypes[1])]
matched = set(veh_sess['PairPrefix'].values) & set(drug_sess['PairPrefix'].values)
incl_sessions = opsin_sessions.loc[opsin_sessions['PairPrefix'].isin(matched)]
tabs = sorted(set(incl_sessions['TabName'].values))
if tab_name is None:
    if len(tabs) != 1:
        raise ValueError(f'The DataSet has several drug experiments, set tab_name to one of: {tabs}')
    tab_name = tabs[0]
tab_sub = incl_sessions.loc[incl_sessions['TabName'].eq(tab_name)]
drug_name = tab_sub['DrugName'].iloc[0]
drug_label = f'{opsin}-{drug_name}-{round(tab_sub["DrugDose"].iloc[0])}'
res.title = f'{drug_name} effect on the evoked IPSP in Rosa26 and Cnr1 CRISPR mice'

psth_name = f'IPSP-CRISPR-{drug_label}-pub'
e = PSTH.PSTH(savepath, psth_name)
grp_names = ('Prefix', 'UniqueCellID', 'Expid', 'Animal', 'Sex', 'SessionType', 'PairID', 'CRISPR')
if not e.locked:
    for _, item in tab_sub.iterrows():
        prefix = item['Prefix']
        for c in ds.get_cells(prefix, cells_tag):
            cid = f'{drug_label}-{prefix}-c{c}'
            grouping = (prefix, cid, tab_name, item['Animal'], item['Sex'], item['SessionType'], item['PairPrefix'],
                        item['CRISPR'])
            e.add_items(prefix, cells_tag, c, grouping=grouping, group_names=grp_names, ch=ch,
                        path=item['Path.Processed'])
    e.save_items()
e.set_session_kwargs(session_class=res.session)
e.set_pull_params(param_key=param_key, window_w=window_w, uses_ripples=False, )
e.set_triggers(EventMasks.PhotoStimPulse, pull_tag, mask_stim='auto')
e.pull_traces()

res.set_params(psth=psth_name, tab_name=tab_name, cells_tag=cells_tag, opsin=opsin, drug_label=drug_label,
               drug_name=drug_name, feature=feature, param_key=param_key, pull_tag=pull_tag, fps=fps, window_w=window_w, baseline=baseline, resp=resp, plot_range=plot_range,
               stypes=stypes, crisprs=crisprs)
res.set_sessions(e.group_df['Prefix'], dataset=ds)
stat_lines = []


def sprint(s):
    print(s)
    stat_lines.append(str(s))


def n_text(df, unit='sessions'):
    return f'{len(df)} {unit}, {df["Animal"].nunique()} animals'


def lmm_lrt(df, y, term, null_terms, comparison, label, unit='sessions'):
    '''LMM with animal as random effect, likelihood ratio test of the term against the model without it'''
    md1 = smf.mixedlm(f'{y} ~ {term}', df, groups=df['Animal']).fit(reml=False)
    null_md = smf.mixedlm(f'{y} ~ {null_terms}', df, groups=df['Animal']).fit(reml=False)
    likelihood_ratio = numpy.abs(null_md.llf - md1.llf) * 2
    p = chi2.sf(likelihood_ratio, 1)
    sprint(f' {label} p={p:.4f}, likelihood ratio: {likelihood_ratio}')
    res.add_test(comparison, lmm_test, 'chi2', likelihood_ratio, df=1, n=n_text(df, unit), p=p)


# mean waveform of the cell averages +- SD, by CRISPR and session type
waveforms = []
time_ms = (numpy.arange(plot_slice.start, plot_slice.stop) - window_w) / fps * 1000
for crispr in crisprs:
    for stype in stypes:
        group_criteria = (('SessionType', stype), ('CRISPR', crispr))
        mid, lower, upper = e.return_mean(group_criteria=group_criteria, baseline=bl_slice, mask_outliers=False,
                                          mid_mode='mean', spread_mode='SD', )
        # nan out artefact in downstroke of mid:
        for y in (mid, lower, upper):
            y[window_w:nan_end] = numpy.nan
        waveforms.append(pandas.DataFrame({'CRISPR': crispr, 'Group': stype, 'Time': time_ms,
                                           'Mean': mid[plot_slice], 'Lower': lower[plot_slice],
                                           'Upper': upper[plot_slice]}))
res.add_data('waveforms', pandas.concat(waveforms), 'Mean of the cell averages +- SD (DF/F), time in ms from the pulse')

# response magnitude of each session
sessions = e.group_df.drop_duplicates('Prefix')
n_cells = e.group_df.groupby('Prefix').size()
rows = []
for _, item in sessions.iterrows():
    prefix = item['Prefix']
    cell_avgs = e.get_data(group_criteria=(('Prefix', prefix),), avg_cells=True, )
    mid = numpy.nanmean(cell_avgs, axis=0)  # session mean of the cell averages
    before = numpy.nanmean(mid[bl_slice])
    after = numpy.nanmean(mid[resp_slice])
    rows.append({'Prefix': prefix, 'Animal': item['Animal'], 'Sex': item['Sex'], 'CRISPR': item['CRISPR'],
                 'Group': item['SessionType'], 'PairID': item['PairID'], 'NCells': n_cells[prefix],
                 'Before': before, 'After': after, feature: after - before})
data = pandas.DataFrame(rows)
data = data.loc[data[feature].notna()].copy()
res.add_data('responses', data, 'Response of each session (DF/F)')

sprint(psth_name)
reductions = []
for crispr in crisprs:
    csub = data.loc[data['CRISPR'].eq(crispr)]
    for stype in stypes:
        sub = csub.loc[csub['Group'].eq(stype)]
        sprint(f'{crispr} {stype}: n={sub["NCells"].sum()} cells, {len(sub)} sessions, '
               f'{len(sub["Animal"].unique())} animals')
        for sex in ('M', 'F'):
            smice = sub.loc[sub["Sex"].eq(sex), "Animal"].unique()
            sprint(f'{len(smice)}{sex} : {list(smice)}')
        Y = sub[feature].values
        sprint(f'Median {feature} = {numpy.median(Y)}')
        sprint(f'Mean +- SD {feature} = {numpy.mean(Y)} +- {numpy.std(Y)}')

    # drug effect within CRISPR group: paired t-test on session pairs, and LMM with animal as random effect
    pairs = csub.pivot_table(index=['PairID', 'Animal'], columns='Group', values=feature).dropna()
    s = stats.ttest_rel(pairs['drug'], pairs['veh'])
    sprint(f' {crispr} drug vs veh, paired by session {p_lookup(s[1])}; t = {s[0]}; p = {s[1]}, '
           f'df={len(pairs) - 1}')
    pairs = pairs.reset_index()
    res.add_test(f'{crispr}: {drug_name} vs vehicle, {feature}', 'paired t-test, two-sided', 't', s[0],
                 df=len(pairs) - 1, n=n_text(pairs, 'session pairs'), p=s[1])
    lmm_lrt(csub, feature, 'Group', '1', f'{crispr}: {drug_name} vs vehicle, {feature}', f'{crispr} drug effect (LMM)')

    # % reduction of the response by the drug in each session pair
    pairs['Reduction'] = (1 - pairs['drug'] / pairs['veh']) * 100
    pairs['CRISPR'] = crispr
    reductions.append(pairs)
    animal_red = pairs.groupby('Animal')['Reduction'].mean()
    sprint(f' {crispr} % reduction by pair: mean +- SD = {pairs["Reduction"].mean():.1f} +- '
           f'{pairs["Reduction"].std(ddof=0):.1f}, median = {pairs["Reduction"].median():.1f}, n={len(pairs)} pairs')
    sprint(f' {crispr} % reduction by animal: {animal_red.round(1).to_dict()}')

# does the % reduction differ between CRISPR groups: LMM on pairs with animal as random effect
reductions = pandas.concat(reductions)
res.add_data('reductions', reductions, '% reduction of the response by the drug in each session pair')
lmm_lrt(reductions, 'Reduction', 'CRISPR', '1', f'{crisprs[1]} vs {crisprs[0]}, % reduction by {drug_name}',
        '% reduction CRISPR effect', unit='session pairs')

# does the drug effect differ between CRISPR groups: Group x CRISPR interaction
lmm_lrt(data, feature, 'Group * CRISPR', 'Group + CRISPR', f'{drug_name} x CRISPR interaction, {feature}',
        'Drug x CRISPR interaction')

# response in the vehicle and in the drug sessions only, compared between CRISPR groups
for stype in stypes:
    dsub = data.loc[data['Group'].eq(stype)]
    lmm_lrt(dsub, feature, 'CRISPR', '1', f'{crisprs[1]} vs {crisprs[0]}, {stype} sessions, {feature}',
            f'{stype} sessions only, CRISPR effect')

res.add_stat('stats', '\n'.join(stat_lines))
res.save()  # runs the plot script
