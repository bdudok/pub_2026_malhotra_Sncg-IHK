import json
from pathlib import Path

import numpy
import pandas
import statsmodels.formula.api as smf

from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult
from Proc2P.utils import read_excel

'''Publication version: opens sessions with res.session and the DataSet with res.dataset (see AnalysisResult).
Seizure response of CCK/CB1 BCs, PCs and PV INs in two-photon imaging (2024-Sncg-IHK Fig 1F), from the NWB files,
with the CCK cells of the cell screen (20261120_1h_Sncg2P_QCCells.py: alt_tag 'QC', sessions Incl.QC).
The seizures (rows of the seizure table of the LFP channel) are those of the DataSet.
szResp of a cell in a seizure is the mean DF/F in the last 25% of the seizure minus the mean DF/F in the 45 frames
before the seizure start.
Statistics: the response of a session is the mean of all its cells and seizures. Per cell type, linear mixed model
session response ~ 1 with a random intercept per mouse (statsmodels MixedLM, REML); Wald z test of the intercept vs 0.
CCK/CB1 BC vs PC and vs PV IN: paired within session (the two cell types were imaged together); the same mixed model
on the per session difference (PC or PV IN minus CCK/CB1 BC). The p values are shown on the box plot.
The figure is made by the plot script (run it alone to change the plot).'''

project_path = Path(r'D:\Shares\Data\old_2P\Sncg-IHK\_EXP.SncgFig1_SeizureResponses')  # DataSet, Results
nwb_path = Path(r'D:\Shares\Data\Publication_DataSharing\2024-Sncg-IHK\Calcium imaging')  # <prefix>.nwb

lfp_ch = 1
pre_frames = 45
alt_tag = 'QC'
cell_types = {'Sncg': 'CCK/CB1 BC', 'Other': 'PC', 'PV': 'PV IN'}  # cell type in the DataSet: label
plot_script = '20261120_3_Sncg2P_SeizureResponseQC_plot.py'
test_name = 'linear mixed model, random intercept per mouse, Wald test vs 0'

stat_lines = []


def sprint(s):
    print(s)
    stat_lines.append(str(s))


def seizure_frames(session):
    '''Start and stop frame of each row of the seizure table. The times (s) are converted to LFP samples as the
    original analysis used them (the times of one cohort were stored in samples).'''
    sz = read_excel(session.get_file_with_suffix(f'_Ch{lfp_ch}_seizure_times.xlsx'))
    samples = numpy.floor(numpy.round(sz[['Sz.Start(s)', 'Sz.Stop(s)']].values * session.si['fs'], 3))
    return session.ephys.frames[samples.astype('int64')]


res = AnalysisResult(project_path, 'Sncg2P_SeizureResponseQC', nwb_path=nwb_path, plot_script=plot_script,
                     title='Seizure response of CCK/CB1 BCs, PCs and PV INs, screened CCK cells (two-photon imaging, '
                           'from NWB files)',
                     description='Change of DF/F from before the seizure to the last quarter of the seizure, mean of '
                                 'each session; CCK cells of the cell screen; mixed model with mouse as random effect')
ds = res.dataset(project_path)


def compute_responses():
    '''szResp of each cell and seizure, from the NWB files'''
    rows = []
    for _, item in ds.get_incl(f'Incl.{alt_tag}').iterrows():
        prefix = item['Prefix']
        events = json.loads(item['Sz.Events'])
        for cell_type, tag in (('Sncg', item['Sncg.Tag']), (item['Red.CellType'], item['Red.Tag'])):
            cells = numpy.array(ds.get_cells(prefix, tag, alt_tag=alt_tag))
            with res.session(None, prefix, tag=tag, lfp_ch=lfp_ch) as session:  # NWB files only (nwb_path)
                rel = session.getparam('rel')[cells]
                frames = seizure_frames(session)
            for event in events:
                start, stop = frames[event]
                post_slice = slice(stop - int((stop - start) * 0.25), stop)
                pre_slice = slice(start - pre_frames, start)
                resp = numpy.nanmean(rel[:, post_slice], axis=1) - numpy.nanmean(rel[:, pre_slice], axis=1)
                rows.append(pandas.DataFrame({'Dataset': item['Cohort'], 'Animal': item['Animal'], 'Prefix': prefix,
                                              'Event': event, 'CellType': cell_type, 'Cell': cells, 'szResp': resp}))
        print(f'{prefix}: {len(events)} seizures')
    return pandas.concat(rows, ignore_index=True)


responses = res.cached_data('responses', compute_responses, 'szResp (DF/F) of each cell and seizure')
sessions = responses.groupby(['CellType', 'Dataset', 'Animal', 'Prefix']).agg(
    szResp_percent=('szResp', 'mean'), n_seizures=('Event', 'nunique'), n_cells=('Cell', 'nunique')).reset_index()
sessions['szResp_percent'] *= 100

res.set_params(lfp_ch=lfp_ch, pre_frames=pre_frames, alt_tag=alt_tag)
res.set_sessions(responses['Prefix'].unique(), dataset=ds, upload=False)  # NWB files shared separately
res.add_data('session_means', sessions, 'Mean seizure response of each session by cell type (DF/F %), with the '
                                        'number of seizures and cells')

mouse_means = sessions.groupby(['Animal', 'CellType'])['szResp_percent'].mean().unstack('CellType')
res.add_data('mouse_means', mouse_means.reset_index(), 'Mean seizure response of each mouse by cell type (DF/F %)')

for key, label in cell_types.items():
    sub = sessions.loc[sessions['CellType'].eq(key)]
    y = sub['szResp_percent'].values
    fit = smf.mixedlm('szResp_percent ~ 1', sub, groups=sub['Animal']).fit(reml=True)
    z, p = fit.tvalues['Intercept'], fit.pvalues['Intercept']
    n_text = f'{len(y)} sessions, {sub["Animal"].nunique()} mice'
    sprint(f'{label}: mean {y.mean():+.2f}% (median {numpy.median(y):+.2f}%); mixed model estimate '
           f'{fit.params["Intercept"]:+.2f} ± {fit.bse["Intercept"]:.2f}%, mouse variance {fit.cov_re.iloc[0, 0]:.2g}; '
           f'z = {z:.2f}, p = {p:.4g}; n = {n_text}, {sub["n_cells"].sum()} cells')
    res.add_test(f'{label}: seizure response vs 0', test_name, 'z', z, df=None, n=n_text, p=p)

# CCK/CB1 BC vs the red cell type of the same sessions: per session difference
wide = sessions.pivot_table(index=['Animal', 'Prefix'], columns='CellType', values='szResp_percent').reset_index()
paired_tests = []
for key in ('Other', 'PV'):
    sub = wide.dropna(subset=['Sncg', key])
    diff = sub[key] - sub['Sncg']
    fit = smf.mixedlm('d ~ 1', pandas.DataFrame({'d': diff.values}), groups=sub['Animal'].values).fit(reml=True)
    z, p = fit.tvalues['Intercept'], fit.pvalues['Intercept']
    paired_tests.append({'CellType': key, 'Reference': 'Sncg', 'z': z, 'p': p})
    label = cell_types[key]
    n_text = f'{len(sub)} sessions, {sub["Animal"].nunique()} mice'
    sprint(f'{label} minus CCK/CB1 BC (same sessions): mean {diff.mean():+.2f}%; mixed model estimate '
           f'{fit.params["Intercept"]:+.2f} ± {fit.bse["Intercept"]:.2f}%, mouse variance {fit.cov_re.iloc[0, 0]:.2g}; '
           f'z = {z:.2f}, p = {p:.4g}; n = {n_text}')
    res.add_test(f'{label} vs CCK/CB1 BC: seizure response (paired by session)',
                 'linear mixed model on the per session difference, random intercept per mouse, Wald test vs 0', 'z',
                 z, df=None, n=n_text, p=p)
res.add_data('paired_tests', pandas.DataFrame(paired_tests), 'CCK/CB1 BC vs PC and vs PV IN, paired by session: z and p '
                                                             'of the mixed model on the difference')

res.add_stat('stats', '\n'.join(stat_lines))
res.save()
