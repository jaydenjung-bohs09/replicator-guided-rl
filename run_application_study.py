"""Historical payoff estimation followed by future online interaction.

All scenarios and analysis conventions are specified before simulation. Historical observations are synthetic maintenance utilities; no company records are used.
Run: python run_application_study.py (NumPy only).
"""
from pathlib import Path
import csv
import hashlib
import json
import platform
import time
import numpy as np

OUT=Path(__file__).resolve().parent/'results'/'application_study'
N,TMAX,NSEEDS,PERIOD=200,10000,50,2000
ETA,BETA,SPREAD,OBS_SD=.01,.05,.10,.12
MS=[8,32,128]
HIST=np.array([.68,.8472,.5128,.24],dtype=float) # R,T,S,P
SCHEDULES={'unchanged':[.62]*5,'shifted':[.70]*5,
           'gradual':[.64,.68,.72,.76,.80],
           'reversal':[.62,.78,.78,.42,.42]}
METHODS=['neutral','frozen','learned']
BOOT,BOOT_SEED=10000,163091
CONFIGS=[dict(name=f'{scenario}_m{m}_{method}',scenario=scenario,m=m,method=method)
         for scenario in SCHEDULES for m in MS for method in METHODS]

def payoff_family(x):
    x=np.asarray(x)
    return np.stack([np.full_like(x,.68),.68+.44*(1-x),.24+.44*x,np.full_like(x,.24)],axis=-1)

def estimate_center(a):
    """No clipping of estimated utilities or valid equilibrium; invalid -> neutral."""
    a=np.asarray(a)
    d=a[...,0]-a[...,2]-a[...,1]+a[...,3]
    safe=np.abs(d)>1e-12
    x=np.divide(a[...,3]-a[...,2],d,out=np.full_like(d,np.nan),where=safe)
    valid=safe & (d<0) & (x>0) & (x<1) & np.isfinite(x)
    return np.where(valid,x,.5),valid,x,d

def sigmoid(x): return 1/(1+np.exp(-x))

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def bootstrap(x,indices):
    x=np.asarray(x)
    b=x[indices].mean(axis=1)
    return {'mean':float(x.mean()),'ci_low':float(np.quantile(b,.025)),
            'ci_high':float(np.quantile(b,.975))}

def protocol():
    return dict(study='Synthetic historical estimation and future transfer',
        n_agents=N,n_updates=TMAX,n_seeds=NSEEDS,seeds=list(range(NSEEDS)),
        eta=ETA,beta=BETA,initial_logit_sd=SPREAD,initial_baseline=0.,
        cell_order=['R','T','S','P'],historical_payoff=HIST.tolist(),historical_equilibrium=.62,
        archive_sizes_per_cell=MS,archive_observation_noise_sd=OBS_SD,
        archive_model='Independent Gaussian utility observations per historical payoff cell; sample means estimate four cells. Observations are not truncated. Archives for m=8,32,128 use nested prefixes of the same128 observations per cell and seed.',
        estimate_rule='If abs(d)>1e-12, d<0 and0<xhat<1, use xhat. Otherwise use0.5 and count fallback; do not drop runs or select estimates by future outcomes.',
        future_equilibrium_schedules=SCHEDULES,period_length=PERIOD,
        future_payoff_family='R=.68,P=.24,S=.24+.44*x,T=.68+.44*(1-x); each has d=-.44 and target x.',
        methods={'neutral':'logit center0 with sd.1; online learner',
                 'frozen':'estimated-equilibrium logit center with sd.1; probabilities held fixed',
                 'learned':'identical initial agent probabilities to frozen; online learner'},
        information='All methods have access to the same historical archive; neutral deliberately discards its estimate. No future target or payoff is used to initialize or update policies. Future payoff matrices are only simulator environment inputs; agents observe realized action rewards.',
        update_order='theta(t+1)=theta(t)+eta*(r(t)-b(t))*(z(t)-p(t)); b(t+1)=(1-beta)*b(t)+beta*mean(r(t)). Frozen does not update theta.',
        randomness='SeedSequence(seed).spawn(4) -> history, initialization, action uniforms, pairing permutations. All configurations in a seed share initial standard-normal offsets and per-round uniforms/permutations. Historical cell observations are generated before future simulation from independent history stream.',
        state_convention='p_mean[...,0] is initial state. p_mean[...,t+1] is post-update state for update t. target[...,t+1] is the equilibrium of the game used for update t; target[...,0] is first game target. Thus states1..2000 use first target,2001..4000 second, etc.',
        metric_windows={'all':'post-update states1..10000; rewards updates0..9999',
                        'post':'states2001..10000; rewards updates2000..9999 (8000 observations each)',
                        'final':'states9501..10000'},
        reward_definition='Per-agent mean utility per round; cumulative reward sums those population means, not total utility over200 agents.',
        occupancy_tolerance=.02,bootstrap_resamples=BOOT,bootstrap_seed=BOOT_SEED,
        bootstrap_method='Percentile95% intervals over independent seed units. Paired differences learned-minus-frozen and learned-minus-neutral resample within-seed differences. All contrasts reported; no selection and no multiple-testing significance claims.',
        synthetic_scope='A simulation-based data-maintenance study. Historical utilities and future changes are controlled synthetic data, not empirical company observations.',
        declared_before_simulation=True)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    # Save the complete design before sampling archives or running future agents.
    dump(OUT/'protocol.json',protocol());dump(OUT/'configs.json',CONFIGS)
    start=time.perf_counter();C=len(CONFIGS)
    names=[c['name'] for c in CONFIGS]
    samples=np.empty((NSEEDS,4,max(MS)))
    normal_offsets=np.empty((NSEEDS,N))
    action_rng=[];pair_rng=[]
    for seed in range(NSEEDS):
        streams=np.random.SeedSequence(seed).spawn(4)
        samples[seed]=np.random.default_rng(streams[0]).normal(HIST[:,None],OBS_SD,(4,max(MS)))
        normal_offsets[seed]=np.random.default_rng(streams[1]).standard_normal(N)
        action_rng.append(np.random.default_rng(streams[2]))
        pair_rng.append(np.random.default_rng(streams[3]))
    ahat=np.stack([samples[:,:,:m].mean(axis=2) for m in MS])
    center,valid,raw_x,d=estimate_center(ahat)
    archive_rows=[]
    for im,m in enumerate(MS):
        for s in range(NSEEDS):
            archive_rows.append(dict(m=m,seed=s,R_hat=float(ahat[im,s,0]),T_hat=float(ahat[im,s,1]),
                S_hat=float(ahat[im,s,2]),P_hat=float(ahat[im,s,3]),d_hat=float(d[im,s]),
                x_hat_raw=float(raw_x[im,s]) if np.isfinite(raw_x[im,s]) else None,
                x_initial_center=float(center[im,s]),fallback=bool(not valid[im,s])))
    write_csv(OUT/'estimates.csv',archive_rows)
    np.savez_compressed(OUT/'historical_archives.npz',samples=samples,m_values=np.array(MS),
                        payoff_hat=ahat,initial_center=center,valid=valid,seeds=np.arange(NSEEDS),
                        normal_offsets=normal_offsets)
    dump(OUT/'archive_summary.json',{str(m):dict(n=NSEEDS,fallback_count=int((~valid[i]).sum()),
        center_mean=float(center[i].mean()),center_sd=float(center[i].std(ddof=1)),
        center_min=float(center[i].min()),center_max=float(center[i].max())) for i,m in enumerate(MS)})
    theta=np.empty((C,NSEEDS,N));targets=np.empty((C,TMAX+1))
    future_payoffs=np.empty((C,5,4))
    for j,c in enumerate(CONFIGS):
        p0=np.full(NSEEDS,.5) if c['method']=='neutral' else center[MS.index(c['m'])]
        theta[j]=np.log(p0/(1-p0))[:,None]+SPREAD*normal_offsets
        state_targets=np.repeat(SCHEDULES[c['scenario']],PERIOD)
        targets[j]=np.r_[state_targets[0],state_targets]
        future_payoffs[j]=payoff_family(SCHEDULES[c['scenario']])
    p=sigmoid(theta);initial_theta=theta.copy();initial_p=p.copy()
    phist=np.empty((C,NSEEDS,TMAX+1));rhist=np.empty((C,NSEEDS,TMAX))
    phist[:,:,0]=p.mean(axis=2)
    baseline=np.zeros((C,NSEEDS,1))
    learning=np.array([c['method']!='frozen' for c in CONFIGS])[:,None,None]
    for scenario in SCHEDULES:
        for m in MS:
            assert np.array_equal(initial_p[names.index(f'{scenario}_m{m}_frozen')],
                                  initial_p[names.index(f'{scenario}_m{m}_learned')])
    validation={'identical_frozen_and_learned_initialization':True,'reward_bound_max_excess':0.}
    print(f'Starting{C} configurations x{NSEEDS} seeds x{TMAX} updates',flush=True)
    for block0 in range(0,TMAX,100):
        B=min(100,TMAX-block0)
        u=np.stack([rng.random((B,N)) for rng in action_rng],axis=1)
        partners=np.empty((B,NSEEDS,N),dtype=np.int64)
        for s,rng in enumerate(pair_rng):
            order=rng.permuted(np.broadcast_to(np.arange(N),(B,N)),axis=1)
            np.put_along_axis(partners[:,s],order,order[:,np.arange(N)^1],axis=1)
        for bt in range(B):
            t=block0+bt
            if t%PERIOD==0:
                a=future_payoffs[:,t//PERIOD]
                R,T,S,P=(a[:,k,None,None] for k in range(4))
            z=u[bt][None,:,:]<p
            other=np.take_along_axis(z,partners[bt][None,:,:],axis=2)
            rewards=np.where(z,np.where(other,R,S),np.where(other,T,P))
            rmean=rewards.mean(axis=2);rhist[:,:,t]=rmean
            theta+=learning*ETA*(rewards-baseline)*(z-p)
            baseline=(1-BETA)*baseline+BETA*rmean[:,:,None]
            p=sigmoid(theta);phist[:,:,t+1]=p.mean(axis=2)
            validation['reward_bound_max_excess']=max(validation['reward_bound_max_excess'],float(np.max(rmean)-.68))
        if (block0+B)%1000==0:
            elapsed=time.perf_counter()-start
            print(f'round={block0+B} elapsed={elapsed:.1f}s projected={elapsed*TMAX/(block0+B):.1f}s',flush=True)
    validation['simulation_seconds']=time.perf_counter()-start
    frozen_indices=[j for j,c in enumerate(CONFIGS) if c['method']=='frozen']
    validation['frozen_theta_max_change']=float(np.max(np.abs(theta[frozen_indices]-initial_theta[frozen_indices])))
    assert validation['frozen_theta_max_change']==0.
    assert validation['reward_bound_max_excess']<1e-12
    # Archive budget cannot affect a neutral learner that discards the archive.
    neutral_diff=0.
    for scenario in SCHEDULES:
        ref=phist[names.index(f'{scenario}_m8_neutral')]
        for m in [32,128]:
            neutral_diff=max(neutral_diff,float(np.max(np.abs(ref-phist[names.index(f'{scenario}_m{m}_neutral')]))))
    validation['neutral_path_max_difference_between_archive_budgets']=neutral_diff
    assert neutral_diff==0.
    print('Saving raw trajectories',flush=True)
    np.savez_compressed(OUT/'trajectories.npz',names=np.array(names),seeds=np.arange(NSEEDS),
        p_mean=phist,reward_mean=rhist,target=targets,initial_p=initial_p,
        future_payoffs=future_payoffs)
    rows=[];by_name={}
    for j,c in enumerate(CONFIGS):
        these=[]
        for seed in range(NSEEDS):
            e=np.abs(phist[j,seed,1:]-targets[j,1:])
            reward=rhist[j,seed]
            row=dict(config=c['name'],scenario=c['scenario'],m=c['m'],method=c['method'],seed=seed,
                     initial_mean_p=float(phist[j,seed,0]),fallback=bool(not valid[MS.index(c['m']),seed]))
            for label,cut in [('all',0),('post',PERIOD)]:
                row[f'track_err_{label}']=float(e[cut:].mean())
                row[f'occupancy_{label}']=float(np.mean(e[cut:]<=.02))
                row[f'avg_reward_{label}']=float(reward[cut:].mean())
                row[f'cum_reward_{label}']=float(reward[cut:].sum())
            row['final_error']=float(e[-500:].mean())
            row['final_mean_p']=float(phist[j,seed,-500:].mean())
            for period in range(5):
                row[f'period{period+1}_error']=float(e[period*PERIOD:(period+1)*PERIOD].mean())
            rows.append(row);these.append(row)
        by_name[c['name']]=these
    write_csv(OUT/'metrics.csv',rows)
    indices=np.random.default_rng(BOOT_SEED).integers(0,NSEEDS,size=(BOOT,NSEEDS))
    metric_keys=[k for k in rows[0] if k not in ['config','scenario','m','method','seed','fallback']]
    summary={};flat=[]
    for c in CONFIGS:
        name=c['name'];r=by_name[name]
        s={'scenario':c['scenario'],'m':c['m'],'method':c['method'],'n':NSEEDS,
           'fallback_count':sum(row['fallback'] for row in r)}
        f={'config':name,'scenario':c['scenario'],'m':c['m'],'method':c['method'],'n':NSEEDS}
        for k in metric_keys:
            s[k]=bootstrap([row[k] for row in r],indices)
            for sub,v in s[k].items(): f[f'{k}_{sub}']=v
        summary[name]=s;flat.append(f)
    dump(OUT/'summary.json',summary);write_csv(OUT/'summary.csv',flat)
    paired=[]
    for scenario in SCHEDULES:
        for m in MS:
            learned=by_name[f'{scenario}_m{m}_learned']
            for other in ['frozen','neutral']:
                control=by_name[f'{scenario}_m{m}_{other}']
                for key in metric_keys:
                    vals=np.array([a[key]-b[key] for a,b in zip(learned,control)])
                    paired.append(dict(scenario=scenario,m=m,contrast=f'learned_minus_{other}',
                                       metric=key,n=NSEEDS,**bootstrap(vals,indices)))
    dump(OUT/'paired_differences.json',paired);write_csv(OUT/'paired_differences.csv',paired)
    table=[]
    for scenario in SCHEDULES:
        for m in MS:
            item=dict(scenario=scenario,m=m,fallback_count=int((~valid[MS.index(m)]).sum()))
            for method in METHODS:
                ss=summary[f'{scenario}_m{m}_{method}']
                item[method]={k:ss[k] for k in ['track_err_all','track_err_post','avg_reward_all','avg_reward_post','occupancy_all','occupancy_post']}
            item['paired']=[r for r in paired if r['scenario']==scenario and r['m']==m and r['metric'] in ['track_err_all','track_err_post','avg_reward_all','avg_reward_post']]
            table.append(item)
    dump(OUT/'table_results.json',table)
    validation.update(python_version=platform.python_version(),numpy_version=np.__version__,
                      runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(OUT/'verification.json',validation)
    for item in table:
        print(item['scenario'],f"m={item['m']}",
              'all_errors=',[round(item[x]['track_err_all']['mean'],5) for x in METHODS],
              'post_errors=',[round(item[x]['track_err_post']['mean'],5) for x in METHODS],flush=True)
    print('Complete',flush=True)

if __name__=='__main__':run()
