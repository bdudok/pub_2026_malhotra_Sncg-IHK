from pathlib import Path

import numpy
import pandas
import statsmodels.formula.api as smf
from scipy import stats
from scipy.ndimage import gaussian_filter1d

from Proc2P.Analysis.AnalysisClasses.AnalysisResult import AnalysisResult
from Proc2P.utils import norm

'''Publication version: opens sessions with res.session and the DataSet with res.dataset (see AnalysisResult).
AnalysisResult of the cross-correlation of GECO and eCB (mean of the ROIs) within immobility periods
(as 20261002_5b_ECB_IHK_xcorr_immobility-final.py, only the normalized correlation z).
The GECO trace is smoothed with a Gaussian kernel (sigma in s), then correlated with eCB at time offsets.
Smoothing is NaN-aware (weighted average of the valid frames within the kernel), so NaN frames don't spread;
frames stay NaN only in gaps longer than the kernel. NaNs are kept in both traces (not set to 0), and correlations use
the frame pairs where both are valid.
Positive lag: eCB follows GECO.
Shuffle control: eCB is circularly shifted by a random offset within each period, then correlated the same way.
This keeps the autocorrelation of eCB, so the null is valid for slow signals (permuting frames is not).
Normalized correlation: z = (r - mean of shuffle r) / SD of shuffle r, at each sigma and lag. Chance correlations get
larger with smoothing (fewer independent samples), so z is comparable across sigmas and r is not.
One sigma and one lag are used for all sessions: where the mean z across sessions (the heatmap) is the highest.
The sigmas start at 2 s: z is higher with less smoothing, which is an artifact.
Statistics: the z of each session at that sigma and lag. z is 0 by chance.
Mixed model, one row per session: z ~ 1 + (1 | Animal), REML. The intercept tests if z differs from 0.
statsmodels gives a Wald z without df, so the statistic is reported as t with df = number of animals - 1.
Per session: pShuffle = (1 + number of shuffles with z >= z of the session) / (1 + number of shuffles)
The figures are made by the plot script, which runs when the result is saved.
'''

project_path = Path(r'D:\Shares\Data\_Processed\2P\eCB-GRAB\_SZanalysis_final/')
identifier = 'ECB_IHK_GECO_eCB_xcorr'
plot_script = '20261115_3b_ECB_IHK_xcorr_result_plot.py'

cells_tag = 'LargeROIsRe'
previous_flag = 'Procd.LargeROIsRe'

min_dur = 10  # s, shortest immobility period included
max_lag = 5  # s
lag_step = 0.1  # s
n_lags = int(round(max_lag / lag_step))
lags = numpy.round(numpy.arange(-n_lags, n_lags + 1) * lag_step, 2)
sigmas = numpy.arange(2, 11)  # s
n_shuffle = 100
rng = numpy.random.default_rng(0)
alpha = 0.05


def get_runs(mask, min_len):
    '''start, stop (exclusive) of the runs of True in mask that are at least min_len samples'''
    edges = numpy.diff(numpy.asarray(mask, dtype=int), prepend=0, append=0)
    starts = numpy.where(edges == 1)[0]
    stops = numpy.where(edges == -1)[0]
    keep = (stops - starts) >= min_len
    return list(zip(starts[keep], stops[keep]))


def smooth(trace, sigma):
    '''NaN-aware Gaussian smoothing (sigma in samples): weighted average of the valid samples within the kernel'''
    valid = numpy.isfinite(trace)
    num = gaussian_filter1d(numpy.where(valid, trace, 0), sigma)
    den = gaussian_filter1d(valid.astype(float), sigma)
    out = numpy.full(len(trace), numpy.nan)
    wh = den > 1e-6  # no valid samples within the kernel
    out[wh] = num[wh] / den[wh]
    return out


def lagged_corr(x, y, shift):
    '''Pearson r of x[t] and each row of y at [t + shift], using the overlapping samples where both are valid.
    Returns r and n (per row)'''
    if shift >= 0:
        a, b = x[:len(x) - shift], y[:, shift:]
    else:
        a, b = x[-shift:], y[:, :y.shape[1] + shift]
    if numpy.isfinite(a).all() and numpy.isfinite(b).all():
        a = a - a.mean()
        b = b - b.mean(axis=1, keepdims=True)
        r = (b @ a) / (numpy.sqrt((a ** 2).sum()) * numpy.sqrt((b ** 2).sum(axis=1)))
        return r, numpy.full(len(b), len(a))
    ok = numpy.isfinite(a) & numpy.isfinite(b)
    a = numpy.where(ok, a, numpy.nan)
    b = numpy.where(ok, b, numpy.nan)
    a = a - numpy.nanmean(a, axis=1, keepdims=True)
    b = b - numpy.nanmean(b, axis=1, keepdims=True)
    r = numpy.nansum(a * b, axis=1) / numpy.sqrt(numpy.nansum(a ** 2, axis=1) * numpy.nansum(b ** 2, axis=1))
    return r, ok.sum(axis=1)


res = AnalysisResult(project_path, identifier, plot_script=plot_script,
                     processing_steps=['20261001_1_ECB_IHK_ConstructDataset.py',
                                       '20261001_1c_ECB_IHK_ConstructDataset-addSLROI.py',
                                       '20261002_2_ECB_IHK_PullProc.py', '20261008_1_ECB_IHK_ExcludeMice.py'],
                     title='Cross-correlation of GECO and eCB within immobility',
                     description='GECO (mean of the ROIs, Gaussian smoothed) correlated with eCB (mean of the ROIs) '
                                 'at time lags within immobility periods, in each session. z: r normalized with '
                                 'the r of circularly shifted eCB. Positive lag: eCB follows GECO')
ds = res.dataset(project_path)
ds.report()
sessions = ds.get_incl(previous_flag)
results = []
null_z = {}  # per session: z of each shuffle at each sigma and lag
for _, procitem in sessions.iterrows():
    prefix = procitem['Prefix']
    processed_path = procitem['Path.Processed']
    ecb = res.session(processed_path, prefix, tag=cells_tag, ch=0)
    geco = res.session(processed_path, prefix, tag=cells_tag, ch=1, norip=True)
    fps = ecb.fps

    # NaNs are kept (norm ignores them) and handled by the smoothing
    geco_trace = norm(numpy.nanmean(geco.ca.rel, axis=0))
    ecb_trace = norm(numpy.nanmean(ecb.ca.rel, axis=0))

    immobile = ecb.get_mobility_periods(False, return_mask=True)[2]
    periods = get_runs(immobile, min_dur * fps)
    if not len(periods):
        print(prefix, f'skipped: no immobility periods longer than {min_dur} s')
        continue
    immobile_dur = sum(t1 - t0 for t0, t1 in periods) / fps
    print(prefix, f'{len(periods)} periods, {immobile_dur:.0f} s')

    # row 0: eCB, rows 1-: eCB circularly shifted within the period
    ecb_segments = []
    for t0, t1 in periods:
        y = ecb_trace[t0:t1]
        ecb_segments.append(numpy.vstack([y] + [numpy.roll(y, rng.integers(0, len(y))) for _ in range(n_shuffle)]))

    shifts = numpy.round(lags * fps).astype(int)
    shuffle_r = numpy.empty((len(sigmas), len(lags), n_shuffle))
    for si, sigma in enumerate(sigmas):
        # smooth the full session trace so that period edges are not affected by padding
        g = smooth(geco_trace, sigma * fps)
        for li, (lag, shift) in enumerate(zip(lags, shifts)):
            rs, ns = [], []
            for (t0, t1), y in zip(periods, ecb_segments):
                r, n = lagged_corr(g[t0:t1], y, shift)
                rs.append(r)
                ns.append(n)
            # periods weighted by the number of overlapping samples
            r = numpy.average(numpy.array(rs), axis=0, weights=numpy.array(ns))
            shuffle_r[si, li] = r[1:]
            null_mean, null_sd = r[1:].mean(), r[1:].std(ddof=1)
            results.append({'Prefix': prefix, 'Animal': procitem['Animal'], 'Sigma': sigma, 'Lag': lag, 'r': r[0],
                            'z': (r[0] - null_mean) / null_sd, 'rShuffleMean': null_mean, 'rShuffleSD': null_sd,
                            'nPeriods': len(periods), 'ImmobileDur': immobile_dur})
    # z of each shuffle, normalized with the same shuffle distribution
    shuffle_z = (shuffle_r - shuffle_r.mean(axis=2, keepdims=True)) / shuffle_r.std(axis=2, ddof=1, keepdims=True)
    null_z[prefix] = shuffle_z
df = pandas.DataFrame(results)

# one sigma and lag for all sessions: the maximum of the mean z across sessions
mean_z = df.groupby(['Sigma', 'Lag'])['z'].mean().unstack('Lag').loc[sigmas, lags]
si, li = numpy.unravel_index(mean_z.values.argmax(), mean_z.shape)
best_sigma, best_lag = sigmas[si], lags[li]

# the correlation of each session at that sigma and lag
best = df.loc[(df['Sigma'] == best_sigma) & (df['Lag'] == best_lag), ['Prefix', 'Animal', 'r', 'z']]
best = best.reset_index(drop=True)
best['pShuffle'] = [(1 + (null_z[p][si, li] >= v).sum()) / (1 + n_shuffle) for p, v in zip(best['Prefix'], best['z'])]

n_sessions = len(best)
n_animals = best['Animal'].nunique()
n_text = f'{n_sessions} sessions, {n_animals} animals'
model = smf.mixedlm('z ~ 1', best, groups='Animal').fit(reml=True)
estimate = model.fe_params['Intercept']
se = model.bse_fe['Intercept']
statistic = estimate / se
dof = n_animals - 1
p_t = 2 * stats.t.sf(abs(statistic), dof)

stat_lines = []


def sprint(s):
    print(s)
    stat_lines.append(str(s))


def describe(col, unit):
    return (f'mean +- SD = {best[col].mean():.4g} +- {best[col].std():.4g}{unit} (sample SD), '
            f'median {best[col].median():.4g}{unit}')


sprint(f'n = {n_text}')
sprint(f'Maximum of the mean z across sessions: sigma = {best_sigma} s, lag = {best_lag:.4g} s')
sprint('\nCorrelation of the sessions at this sigma and lag')
sprint(f'r: {describe("r", "")}')
sprint(f'z: {describe("z", "")}')
sprint(f'Sessions with pShuffle < {alpha}: {(best["pShuffle"] < alpha).sum()} of {n_sessions} '
       f'(lowest possible pShuffle: {1 / (1 + n_shuffle):.4g})')
sprint('\nLinear mixed model (statsmodels MixedLM, REML): z ~ 1 + (1 | Animal); H0: intercept = 0')
sprint(f'Converged: {model.converged}')
sprint(f'Intercept: {estimate:.4g} +- {se:.4g} (SE)')
sprint(f't({dof}) = {statistic:.4g}, p = {p_t:.4g} (two-sided, df = animals - 1), n = {n_text}')
sprint('\nPer session')
sprint(best.to_string(index=False))

res.set_params(cells_tag=cells_tag, min_dur=min_dur, max_lag=max_lag, lag_step=lag_step, sigmas=sigmas.tolist(),
               n_shuffle=n_shuffle, alpha=alpha, best_sigma=int(best_sigma),
               best_lag=float(best_lag))
res.set_sessions(df['Prefix'].unique(), dataset=ds)
res.add_data('xcorr', df, 'r and z of each session at each sigma (s) and lag (s). rShuffleMean, rShuffleSD: of the '
                          'shuffles; nPeriods, ImmobileDur (s): immobility periods used')
res.add_data('best', best, 'r and z of each session at the sigma and lag where the mean z across sessions is the '
                         'highest (best_sigma and best_lag in the params). pShuffle: z vs the z of the shuffles')
res.add_stat('stats', '\n'.join(stat_lines))
res.add_test(f'z at sigma = {best_sigma} s, lag = {best_lag:.4g} s vs chance (0)',
             'LMM (animal as random intercept, REML), intercept, df = animals - 1', 't', statistic, df=dof, n=n_text,
             p=p_t)
res.save()  # runs the plot script
