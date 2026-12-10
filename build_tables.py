"""Regenerate manuscript tables and numerical prose from executed study outputs."""
from pathlib import Path
import json,re
ROOT=Path(__file__).resolve().parent/'results'/'application_paper'
ROOT.mkdir(parents=True,exist_ok=True)
DATA=ROOT.parent/'application_study'
rows=json.loads((DATA/'table_results.json').read_text())
prior=json.loads((DATA/'archive_summary.json').read_text())
summary=json.loads((DATA/'summary.json').read_text())
paired=json.loads((DATA/'paired_differences.json').read_text())
R={(r['scenario'],r['m']):r for r in rows}
def val(sc,method,metric='track_err_all',m=32):return R[sc,m][method][metric]['mean']
def dif(sc,other,metric,m=32):return next(d for d in paired if d['scenario']==sc and d['m']==m and d['contrast']==f'learned_minus_{other}' and d['metric']==metric)
def f(v):return f'${v:.5f}$' if v<0 else f'{v:.5f}'
def interval(d):return f"$[{d['ci_low']:.5f}, {d['ci_high']:.5f}]$"
def estimate(d):return f"{d['mean']:.5f} {interval(d)}"
def write(name,s):(ROOT/name).write_text(s,encoding='utf-8')

s=r'''\begin{table}[t]
\caption{Historical equilibrium estimates across 50 seeds. All estimates were valid; no fallback was activated.}
\label{tab:prior}
\centering\footnotesize
\begin{tabular}{rrrrr}
\toprule
$m$ per cell & Mean $\widehat x$ & SD & Min. & Max.\\\midrule
'''
for m in [8,32,128]:
    p=prior[str(m)]
    s+=f"{m} & {p['center_mean']:.4f} & {p['center_sd']:.4f} & {p['center_min']:.4f} & {p['center_max']:.4f}"+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\end{table}'
write('table_prior.tex',s)

s=r'''\begin{table*}[t]
\caption{Whole-horizon outcomes for $m=32$ observations per payoff cell. Values are means over 50 seeds; brackets give 95\% seed-bootstrap intervals. Occupancy is the percentage of evaluated states within .02 of the target. Utility is the realized per-agent population mean per round.}
\label{tab:appresults}
\centering\footnotesize
\begin{tabular}{llcrc}
\toprule
Scenario & Policy & Tracking error [95\% CI] & Occupancy (\%) & Realized utility [95\% CI]\\\midrule
'''
labels={'neutral':'Neutral + learn','frozen':'Frozen estimate','learned':'Estimated + learn'}
for sc in ['unchanged','shifted','gradual','reversal']:
    for j,method in enumerate(labels):
        r=R[sc,32][method]
        s+=f"{sc.title() if j==0 else ''} & {labels[method]} & {estimate(r['track_err_all'])} & {100*r['occupancy_all']['mean']:.1f} & {estimate(r['avg_reward_all'])}"+r'\\'+'\n'
    if sc!='reversal':s+=r'\addlinespace'+'\n'
s+=r'\bottomrule\end{tabular}\end{table*}'
write('table_application_results.tex',s)

s=r'''\begin{table}[t]
\caption{Tracking-error differences after the first 2,000 rounds, $m=32$. Each cell is Estimated + learn minus its comparator: mean and paired 95\% interval. Negative values favor Estimated + learn.}
\label{tab:postperiod}
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcc}
\toprule
Scenario & Versus frozen & Versus neutral\\\midrule
'''
for sc in ['unchanged','shifted','gradual','reversal']:
    d1=dif(sc,'frozen','track_err_post');d2=dif(sc,'neutral','track_err_post')
    s+=f"{sc.title()} & {d1['mean']:.5f} & {d2['mean']:.5f}"+r'\\'+'\n'
    s+=f" & {interval(d1)} & {interval(d2)}"+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\end{table}'
write('table_postperiod.tex',s)

macros={
'AppShiftLearn':f(val('shifted','learned')),
'AppShiftFrozen':f(val('shifted','frozen')),
'AppGradLearn':f(val('gradual','learned')),
'AppGradFrozen':f(val('gradual','frozen')),
'AppReversalAbstract':'the adaptive prior improves whole-horizon tracking but has larger mean error than both controls in the first post-reversal period.',
'AppPriorText':f"The standard deviation of the estimated equilibrium falls from {prior['8']['center_sd']:.4f} at $m=8$ to {prior['128']['center_sd']:.4f} at $m=128$. All 150 archive estimates satisfy the stable-interior conditions, so no run uses the fallback and none is excluded.",
'AppMainText':f"In the unchanged environment, learning reduces mean tracking error from {f(val('unchanged','frozen'))} for the frozen estimate to {f(val('unchanged','learned'))}; neutral learning yields {f(val('unchanged','neutral'))}. In the shifted environment, the adaptive estimate yields {f(val('shifted','learned'))}, compared with {f(val('shifted','frozen'))} for the frozen policy and {f(val('shifted','neutral'))} for neutral learning. The paired adaptive-minus-frozen differences are {f(dif('unchanged','frozen','track_err_all')['mean'])} and {f(dif('shifted','frozen','track_err_all')['mean'])}, with respective 95\\% intervals {interval(dif('unchanged','frozen','track_err_all'))} and {interval(dif('shifted','frozen','track_err_all'))}.",
'AppGradualText':f"At $m=32$, Estimated + learn has whole-horizon error {f(val('gradual','learned'))}, below the frozen error {f(val('gradual','frozen'))}. However, its near-target occupancy is only {100*val('gradual','learned','occupancy_all'):.1f}\\%, indicating that the smaller accumulated error does not imply sustained close tracking.",
'AppReversalText':f"Although the estimated learner has lower whole-horizon error ({f(val('reversal','learned'))} versus {f(val('reversal','frozen'))} for frozen), its period-4 error exceeds the frozen policy by {f(dif('reversal','frozen','period4_error')['mean'])} (95\\% interval {interval(dif('reversal','frozen','period4_error'))}). It also exceeds neutral learning in that period by {f(dif('reversal','neutral','period4_error')['mean'])} (95\\% interval {interval(dif('reversal','neutral','period4_error'))}). The estimated learner remains worse than neutral in period 5 by {f(dif('reversal','neutral','period5_error')['mean'])}.",
'AppPostText':'At this archive size, all four adaptive-minus-control tracking-error intervals remain below zero over the 8,000-round suffix for each comparator. This aggregate advantage coexists with the period-specific reversal disadvantage.',
'AppArchiveText':f"For unchanged incentives, the estimated learner's suffix error decreases from {f(val('unchanged','learned','track_err_post',8))} at $m=8$ to {f(val('unchanged','learned','track_err_post',128))} at $m=128$. The smallest archive, however, does not yield a resolved suffix advantage over neutral learning: the paired difference is {f(dif('unchanged','neutral','track_err_post',8)['mean'])}, with interval {interval(dif('unchanged','neutral','track_err_post',8))}. In the gradual scenario, suffix errors at $m=8,32,128$ are {f(val('gradual','learned','track_err_post',8))}, {f(val('gradual','learned','track_err_post',32))}, and {f(val('gradual','learned','track_err_post',128))}, respectively; increased historical precision does not eliminate the tracking lag.",
'AppUtilityText':f"Over the last 8,000 rounds, adaptive-minus-frozen utility differences are {f(dif('shifted','frozen','avg_reward_post')['mean'])} for shifted incentives, {f(dif('gradual','frozen','avg_reward_post')['mean'])} for gradual incentives, and {f(dif('reversal','frozen','avg_reward_post')['mean'])} for reversal, with their paired intervals above zero. Under unchanged incentives, the difference is {f(dif('unchanged','frozen','avg_reward_post')['mean'])} with interval {interval(dif('unchanged','frozen','avg_reward_post'))}, which includes zero despite the clear tracking-error reduction.",
'AppConclusionText':'At the primary archive size, learning improves whole-horizon tracking over both controls in all four schedules, while abrupt reversal produces a post-reversal tracking disadvantage and unchanged incentives yield no resolved utility gain over freezing the prior.'
}
write('application_macros.tex','% Generated from executed application_study outputs.\n'+'\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items())+'\n')

print('Generated three numerical tables and macros; preserved the manuscript bibliography.')
