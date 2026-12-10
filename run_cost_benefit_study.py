"""Predeclared cost/benefit transfer checks using the original sampled learner.

Future payoff inputs vary cost and benefit separately. The history, random
streams, controls, update order, and independent seed unit match the main study.
"""
from pathlib import Path
import csv
import hashlib
import json
import platform
import time
import numpy as np

OUT = Path(__file__).resolve().parent/'results'/'cost_benefit_study'
N, TMAX, NSEEDS, M, PERIOD = 200, 10000, 50, 32, 2000
ETA, BETA, SPREAD, OBS_SD = .01, .05, .10, .12
HIST = np.array([.68, .8472, .5128, .24])
SCENARIOS = {
    'higher_cost': dict(g=.6072, c=.42),
    'lower_benefit': dict(g=.48, c=.3344),
    'higher_benefit': dict(g=.72, c=.3344),
}
V = .24
METHODS = ['neutral', 'frozen', 'learned']
BOOT, BOOT_SEED = 10000, 163091
CONFIGS = [dict(name=f'{s}_{m}', scenario=s, method=m)
           for s in SCENARIOS for m in METHODS]


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def payoff(g, c):
    return np.array([V + g - c/2, V + g, V + g - c, V])


def equilibrium(a):
    d = a[..., 0] - a[..., 2] - a[..., 1] + a[..., 3]
    x = np.divide(a[..., 3] - a[..., 2], d,
                  out=np.full_like(d, np.nan), where=np.abs(d) > 1e-12)
    valid = (d < 0) & (x > 0) & (x < 1) & np.isfinite(x)
    return np.where(valid, x, .5), valid


def transition(theta, baseline, p, z, partners, a, learning):
    other = np.take_along_axis(z, partners, axis=2)
    R, T, S, P = (a[:, k, None, None] for k in range(4))
    reward = np.where(z, np.where(other, R, S), np.where(other, T, P))
    rm = reward.mean(axis=2)
    coverage = np.logical_or(z, other).mean(axis=2)
    new_theta = theta + learning * ETA * (reward - baseline) * (z - p)
    new_baseline = (1-BETA) * baseline + BETA * rm[:, :, None]
    return new_theta, new_baseline, sigmoid(new_theta), rm, coverage


def sanity_tests():
    # Enumerate both members' decisions. A covered pair has identical total
    # utility regardless of which member pays the cooperation cost.
    exact_identity_error = 0.
    for g, c in [(.6072, .3344)] + [(s['g'], s['c']) for s in SCENARIOS.values()]:
        a = payoff(g, c)
        lookup = {(1, 1): a[0], (0, 1): a[1], (1, 0): a[2], (0, 0): a[3]}
        for i in (0, 1):
            for j in (0, 1):
                observed = (lookup[i,j] + lookup[j,i])/2
                expected = V + (g-c/2) * int(bool(i or j))
                exact_identity_error = max(exact_identity_error, abs(observed-expected))
    assert exact_identity_error < 1e-15
    assert np.max(np.abs(payoff(.6072, .3344)-HIST)) < 1e-15
    assert abs(float(equilibrium(HIST)[0])-.62) < 1e-15

    # Independent scalar reference, with nonzero baselines, heterogeneous
    # logits, both learning/frozen methods, both actions, and all four outcomes.
    theta = np.array([[[-1., .4, .7, -.2], [.1, -.4, 1.1, -.8]],
                      [[.6, -.3, .2, -.9], [-.6, .8, -.1, .5]]])
    p = sigmoid(theta)
    b = np.array([[[.2],[.3]],[[.4],[.1]]])
    z = np.array([[[1,1,1,0],[0,0,0,1]], [[1,0,0,0],[0,1,1,1]]], dtype=bool)
    partners = np.broadcast_to(np.array([1,0,3,2]), theta.shape)
    a = np.stack([payoff(.6072,.42),payoff(.72,.3344)])
    learning = np.array([True,False])[:,None,None]
    got = transition(theta,b,p,z,partners,a,learning)
    rt, rb, rp = theta.copy(), b.copy(), p.copy()
    rr, rc = np.zeros((2,2)), np.zeros((2,2))
    for method in range(2):
        for seed in range(2):
            rewards, covered = [], []
            for agent in range(4):
                action = int(z[method,seed,agent])
                opponent = int(z[method,seed,int(partners[method,seed,agent])])
                index = {(1,1):0,(0,1):1,(1,0):2,(0,0):3}[(action,opponent)]
                reward = float(a[method,index]); rewards.append(reward)
                covered.append(int(bool(action or opponent)))
                if method == 0:
                    rt[method,seed,agent] = theta[method,seed,agent] + ETA * (reward-b[method,seed,0]) * (action-p[method,seed,agent])
                rp[method,seed,agent] = 1/(1+np.exp(-rt[method,seed,agent]))
            rr[method,seed] = sum(rewards)/4
            rc[method,seed] = sum(covered)/4
            rb[method,seed,0] = (1-BETA)*b[method,seed,0]+BETA*sum(rewards)/4
    err = max(float(np.max(np.abs(x-y))) for x,y in zip(got,(rt,rb,rp,rr,rc)))
    assert err < 1e-14
    return dict(scalar_one_step_max_error=err,
                exact_pair_utility_coverage_identity_max_error=exact_identity_error,
                historical_payoff_reconstructed=True, historical_equilibrium_reconstructed=True)


def boot(x, indices):
    x = np.asarray(x)
    bs = x[indices].mean(axis=1)
    return dict(mean=float(x.mean()), ci_low=float(np.quantile(bs,.025)), ci_high=float(np.quantile(bs,.975)))


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    design = dict(study='Independent cost and benefit transfer in a two-firm shared task game',
        n_agents=N,n_updates=TMAX,n_seeds=NSEEDS,seeds=list(range(NSEEDS)),
        m_observations_per_historical_cell=M,historical_payoff=HIST.tolist(),
        archive_observation_noise_sd=OBS_SD,eta=ETA,beta=BETA,initial_logit_sd=SPREAD,initial_baseline=0,
        outside_option=V,historical_parameters=dict(g=.6072,c=.3344),future_scenarios=SCENARIOS,
        future_change_time='First online interaction; one static game throughout each scenario',
        payoff_definition='R=v+g-c/2,T=v+g,S=v+g-c,P=v. Both firms gain g if either contributes; contributors share total cost c equally; v is always available.',
        interpretation='A stylized pairwise shared task. C means contribute to the shared task, D means do not contribute. D may receive a shared benefit when its partner contributes. No empirical enterprise utilities or private-activity returns are inferred.',
        target_definition='Stable interior replicator equilibrium x=(g-c)/(g-c/2); targets are analysis-only simulator quantities.',
        history_and_streams='Exactly main-study SeedSequence(seed).spawn(4): history generates all128 observations per cell before taking first32; initialization uses200 standard normals; remaining streams generate common action uniforms and common random pairing permutations in blocks of100.',
        methods={'neutral':'center0.5 + sd.1 logit offsets, online REINFORCE',
                 'frozen':'estimated historical equilibrium + identical sd.1 offsets, no policy updates',
                 'learned':'identical initial probabilities to frozen, online REINFORCE'},
        fallback='Use0.5 if historical estimate has no stable interior equilibrium; retain all seeds.',
        update='theta+=eta*(r-baseline)*(z-p); then baseline=(1-beta)*baseline+beta*mean(r); policy sigmoid(theta). No future payoffs/targets passed to agent updates other than sampled rewards.',
        metrics={'track_err':'mean absolute post-update cooperation probability distance from true future equilibrium',
                 'avg_utility':'realized per-agent mean utility averaged over rounds',
                 'coverage':'fraction of paired tasks with at least one contributing firm; mean(any C) over agents equals mean over pairs',
                 'windows':'all=rounds1..10000;post=rounds2001..10000; final=rounds9501..10000'},
        contrasts=['learned_minus_frozen','learned_minus_neutral'],
        inference='10000 paired seed bootstrap resamples, percentile95% intervals. All3scenarios and both controls reported. No outcome-based selection or multiple-testing significance claim.',
        bootstrap_seed=BOOT_SEED,declared_before_simulation=True)
    dump(OUT/'protocol.json',design);dump(OUT/'configs.json',CONFIGS)
    check=sanity_tests();dump(OUT/'preflight_verification.json',check)
    start=time.perf_counter(); C=len(CONFIGS)
    samples=np.empty((NSEEDS,4,128)); offsets=np.empty((NSEEDS,N))
    action_rng=[];pair_rng=[]
    for seed in range(NSEEDS):
        streams=np.random.SeedSequence(seed).spawn(4)
        samples[seed]=np.random.default_rng(streams[0]).normal(HIST[:,None],OBS_SD,(4,128))
        offsets[seed]=np.random.default_rng(streams[1]).standard_normal(N)
        action_rng.append(np.random.default_rng(streams[2]));pair_rng.append(np.random.default_rng(streams[3]))
    ahat=samples[:,:,:M].mean(axis=2)
    center,valid=equilibrium(ahat)
    reference=OUT.parent/'application_study'/'historical_archives.npz'
    if reference.exists():
        with np.load(reference) as ref:
            check['archive_samples_identical_to_main_study']=bool(np.array_equal(samples,ref['samples']))
            check['initial_offsets_identical_to_main_study']=bool(np.array_equal(offsets,ref['normal_offsets']))
        assert check['archive_samples_identical_to_main_study'] and check['initial_offsets_identical_to_main_study']
    theta=np.empty((C,NSEEDS,N));a=np.empty((C,4));targets=np.empty(C)
    for j,config in enumerate(CONFIGS):
        p0=np.full(NSEEDS,.5) if config['method']=='neutral' else center
        theta[j]=np.log(p0/(1-p0))[:,None]+SPREAD*offsets
        pars=SCENARIOS[config['scenario']];a[j]=payoff(**pars)
        targets[j]=equilibrium(a[j])[0]
    p=sigmoid(theta);initial_theta=theta.copy();initial_p=p.copy()
    phist=np.empty((C,NSEEDS,TMAX+1));rhist=np.empty((C,NSEEDS,TMAX));chist=np.empty_like(rhist)
    phist[:,:,0]=p.mean(axis=2);baseline=np.zeros((C,NSEEDS,1))
    learning=np.array([c['method']!='frozen' for c in CONFIGS])[:,None,None]
    names=[c['name'] for c in CONFIGS]
    for scenario in SCENARIOS:
        assert np.array_equal(initial_p[names.index(scenario+'_frozen')],initial_p[names.index(scenario+'_learned')])
    check['identical_frozen_learned_initialization']=True
    check['fallback_count']=int((~valid).sum())
    check['realized_utility_coverage_identity_max_error']=0.
    check['no_self_pairing']=True;check['symmetric_pairing']=True
    surplus=a[:,0]-V
    print(f'Starting{C} configurations x{NSEEDS} seeds x{TMAX} updates',flush=True)
    for block0 in range(0,TMAX,100):
        B=min(100,TMAX-block0)
        u=np.stack([rng.random((B,N)) for rng in action_rng],axis=1)
        partners=np.empty((B,NSEEDS,N),dtype=np.int64)
        for seed,rng in enumerate(pair_rng):
            order=rng.permuted(np.broadcast_to(np.arange(N),(B,N)),axis=1)
            np.put_along_axis(partners[:,seed],order,order[:,np.arange(N)^1],axis=1)
        assert np.all(partners != np.arange(N))
        assert np.all(np.take_along_axis(partners,partners,axis=2)==np.arange(N))
        for bt in range(B):
            t=block0+bt;z=u[bt][None,:,:]<p
            theta,baseline,p,rm,coverage=transition(theta,baseline,p,z,partners[bt][None,:,:],a,learning)
            rhist[:,:,t]=rm;chist[:,:,t]=coverage;phist[:,:,t+1]=p.mean(axis=2)
            err=float(np.max(np.abs(rm-(V+surplus[:,None]*coverage))))
            check['realized_utility_coverage_identity_max_error']=max(check['realized_utility_coverage_identity_max_error'],err)
        if (block0+B)%1000==0:
            print(f'round={block0+B} elapsed={time.perf_counter()-start:.1f}s',flush=True)
    assert check['realized_utility_coverage_identity_max_error']<1e-14
    frozen=[j for j,c in enumerate(CONFIGS) if c['method']=='frozen']
    check['frozen_theta_max_change']=float(np.max(np.abs(theta[frozen]-initial_theta[frozen])))
    assert check['frozen_theta_max_change']==0.
    np.savez_compressed(OUT/'trajectories.npz',names=np.array(names),seeds=np.arange(NSEEDS),
        p_mean=phist,reward_mean=rhist,task_coverage=chist,target=targets,initial_p=initial_p,
        future_payoffs=a,historical_samples=samples,historical_payoff_hat=ahat,initial_center=center)
    rows=[];by_name={}
    for j,config in enumerate(CONFIGS):
        these=[]
        for seed in range(NSEEDS):
            e=np.abs(phist[j,seed,1:]-targets[j])
            row=dict(config=config['name'],scenario=config['scenario'],method=config['method'],seed=seed,
                     g=SCENARIOS[config['scenario']]['g'],c=SCENARIOS[config['scenario']]['c'],
                     target=float(targets[j]),initial_mean_p=float(phist[j,seed,0]),fallback=bool(not valid[seed]))
            for label,cut in [('all',0),('post',PERIOD),('final',TMAX-500)]:
                row['track_err_'+label]=float(e[cut:].mean())
                row['avg_utility_'+label]=float(rhist[j,seed,cut:].mean())
                row['coverage_'+label]=float(chist[j,seed,cut:].mean())
            rows.append(row);these.append(row)
        by_name[config['name']]=these
    write_csv(OUT/'metrics.csv',rows)
    indices=np.random.default_rng(BOOT_SEED).integers(0,NSEEDS,size=(BOOT,NSEEDS))
    keys=[f'{metric}_{window}' for metric in ['track_err','avg_utility','coverage'] for window in ['all','post','final']]
    summary={};flat=[]
    for config in CONFIGS:
        name=config['name'];ss={};row=dict(config=config['name'],scenario=config['scenario'],method=config['method'])
        for key in keys:
            ss[key]=boot([r[key] for r in by_name[name]],indices)
            for stat,value in ss[key].items():row[key+'_'+stat]=value
        summary[name]=ss;flat.append(row)
    dump(OUT/'summary.json',summary);write_csv(OUT/'summary.csv',flat)
    paired=[]
    for scenario in SCENARIOS:
        for other in ['frozen','neutral']:
            for key in keys:
                vals=[l[key]-r[key] for l,r in zip(by_name[scenario+'_learned'],by_name[scenario+'_'+other])]
                paired.append(dict(scenario=scenario,contrast='learned_minus_'+other,metric=key,n=NSEEDS,**boot(vals,indices)))
    dump(OUT/'paired_differences.json',paired);write_csv(OUT/'paired_differences.csv',paired)
    compact=[]
    latex=[r'\begin{tabular}{lrrrrrr}',r'\toprule',r'Change & $g$ & $c$ & $x^*$ & $\mathrm{TE}_N$ & $\mathrm{TE}_F$ & $\mathrm{TE}_L$ \\',r'\midrule']
    for scenario,pars in SCENARIOS.items():
        r=dict(scenario=scenario,**pars,target=float(equilibrium(payoff(**pars))[0]))
        for method in METHODS:r[method]=summary[scenario+'_'+method]
        r['paired']=[x for x in paired if x['scenario']==scenario]
        compact.append(r)
        label=scenario.replace('_',' ').capitalize()
        latex.append(f"{label} & {pars['g']:.4f} & {pars['c']:.4f} & {r['target']:.4f} & "+' & '.join(f"{summary[scenario+'_'+method]['track_err_post']['mean']:.4f}" for method in METHODS)+r' \\')
    latex.extend([r'\bottomrule',r'\end{tabular}', '% TE is absolute tracking error over rounds2001--10000. N=neutral, F=frozen, L=learned; all50seeds retained.'])
    (OUT/'table_cost_benefit.tex').write_text('\n'.join(latex)+'\n',encoding='utf-8')
    dump(OUT/'table_results.json',compact)
    # The original fixed-surplus family has an exact task-coverage map.
    primary=OUT.parent/'application_study'/'paired_differences.json'
    if primary.exists():
        rr=json.loads(primary.read_text(encoding='utf-8'))
        converted=[dict(**{k:v for k,v in x.items() if k not in ['mean','ci_low','ci_high','metric']},
                        metric='coverage_post',**{k:x[k]/.44 for k in ['mean','ci_low','ci_high']})
                   for x in rr if x['m']==32 and x['metric']=='avg_reward_post']
        dump(OUT/'primary_study_paired_coverage_post.json',converted)
    check.update(simulation_and_analysis_seconds=time.perf_counter()-start,python_version=platform.python_version(),numpy_version=np.__version__,
                 runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),all_scenarios_reported=True)
    dump(OUT/'verification.json',check)
    for item in compact:
        print(item['scenario'], 'target=',item['target'],
              'post_TE_NFL=',[item[m]['track_err_post']['mean'] for m in METHODS],
              'post_utility_NFL=',[item[m]['avg_utility_post']['mean'] for m in METHODS],flush=True)
    print('Complete',flush=True)


if __name__=='__main__':
    run()
