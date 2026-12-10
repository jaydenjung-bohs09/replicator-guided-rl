"""Plot the completed synthetic-history application study.

Experiment input names/keys follow the inspected run_application_study.py.
Main trajectories: archive m=32, all states0..10000, seed means with pointwise
95% percentile-bootstrap confidence bands (2000 seed resamples).
Scalar/paired outcomes: CSV metrics, post-first-period8000 observations;
95% percentile bootstrap with the exact runner seed/index convention.
"""
from figure_style import *
from matplotlib.ticker import NullLocator, MaxNLocator
import csv
import hashlib
import json

SOURCE = OUT.parent / "application_study"
protocol = json.loads((SOURCE / "protocol.json").read_text(encoding="utf-8"))
configs = json.loads((SOURCE / "configs.json").read_text(encoding="utf-8"))
summary_source = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
paired_source = json.loads((SOURCE / "paired_differences.json").read_text(encoding="utf-8"))
archive = np.load(SOURCE / "trajectories.npz", allow_pickle=False)
names = archive["names"].astype(str).tolist()
seeds = archive["seeds"]
probability = archive["p_mean"]
targets = archive["target"]
assert names == [c["name"] for c in configs]
assert probability.shape == (36,50,10001)
assert targets.shape == (36,10001)
assert np.array_equal(seeds, np.arange(protocol["n_seeds"]))
assert np.isfinite(probability).all() and np.isfinite(targets).all()

with (SOURCE / "metrics.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
metric_rows = {}
for row in rows:
    metric_rows.setdefault(row["config"], []).append(row)
for name in names:
    metric_rows[name].sort(key=lambda r: int(r["seed"]))
    assert [int(r["seed"]) for r in metric_rows[name]] == seeds.tolist()

SCENARIOS = list(protocol["future_equilibrium_schedules"])
METHODS = list(protocol["methods"])
MS = protocol["archive_sizes_per_cell"]
LABELS = {"unchanged": "Unchanged", "shifted": "Shifted", "gradual": "Gradual change", "reversal": "Reversal"}
LOOKUP = {name:i for i,name in enumerate(names)}
SCALAR_INDICES = np.random.default_rng(protocol["bootstrap_seed"]).integers(
    0,len(seeds),size=(protocol["bootstrap_resamples"],len(seeds)))
CURVE_BOOT_SEED = 163092
CURVE_BOOT_COUNT = 2000
CURVE_WEIGHTS = np.random.default_rng(CURVE_BOOT_SEED).multinomial(
    len(seeds),np.full(len(seeds),1/len(seeds)),size=CURVE_BOOT_COUNT)/len(seeds)
DISPLAY = np.arange(0,probability.shape[2],20)
T = np.arange(probability.shape[2])
manifest = {
    "source_directory": "../application_study", "seed_count": len(seeds),
    "protocol_sha256": hashlib.sha256((SOURCE/"protocol.json").read_bytes()).hexdigest(),
    "trajectory_statistic": "seed mean; pointwise percentile-bootstrap95% CI; whole-seed resampling",
    "trajectory_bootstrap_count": CURVE_BOOT_COUNT,
    "trajectory_bootstrap_seed": CURVE_BOOT_SEED,
    "trajectory_display_stride": 20,
    "metric_window": protocol["metric_windows"]["post"],
    "scalar_bootstrap_count": protocol["bootstrap_resamples"],
    "scalar_bootstrap_seed": protocol["bootstrap_seed"],
    "scalar_statistic": "seed mean or within-seed learned-minus-frozen difference; percentile95% CI",
    "curves": {}, "tracking_error": [], "paired_outcomes": [],
}
metric_differences=[]
paired_differences=[]

def config_name(scenario,m,method):
    name=f"{scenario}_m{m}_{method}"
    assert name in LOOKUP
    return name

def values(name,key):
    result=np.array([float(r[key]) for r in metric_rows[name]])
    assert np.isfinite(result).all()
    return result

def summarize(vals):
    boot=vals[SCALAR_INDICES].mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    return {"mean":float(vals.mean()),"ci_low":float(lo),"ci_high":float(hi)}

def metric_summary(name,key):
    calculated=summarize(values(name,key))
    expected=summary_source[name][key]
    deltas=[abs(calculated[k]-expected[k]) for k in calculated]
    metric_differences.extend(deltas)
    assert max(deltas) < 1e-14
    return calculated

def curve_summary(name):
    mat=probability[LOOKUP[name]][:,DISPLAY]
    mean=mat.mean(axis=0)
    lo,hi=np.quantile(CURVE_WEIGHTS@mat,[.025,.975],axis=0)
    manifest["curves"][name]={"round":T[DISPLAY].tolist(),"mean":mean.tolist(),
       "ci_low":lo.tolist(),"ci_high":hi.tolist(),"target":targets[LOOKUP[name],DISPLAY].tolist()}
    return mean,lo,hi


# FIGURE1: all four preregistered scenario schedules; full probability scale.
fig,axs=plt.subplots(2,2,figsize=(7.16,4.25),sharex=True,sharey=True)
fig.subplots_adjust(left=.085,right=.985,bottom=.12,top=.85,wspace=.20,hspace=.38)
for k,(ax,scenario) in enumerate(zip(axs.ravel(),SCENARIOS)):
    if scenario=="reversal":
        ax.axvspan(6,8,color=ORANGE,alpha=.065,linewidth=0,zorder=-.5)
    for method in METHODS:
        name=config_name(scenario,32,method)
        style=STYLES[method]
        mean,lo,hi=curve_summary(name)
        ax.fill_between(T[DISPLAY]/1000,lo,hi,color=style["color"],alpha=.16,linewidth=0)
        ax.plot(T[DISPLAY]/1000,mean,color=style["color"],linestyle=style["linestyle"],label=style["label"])
    target=targets[LOOKUP[config_name(scenario,32,"learned")]]
    ax.step(T/1000,target,where="post",color="#202020",linestyle=(0,(2.5,1.7)),linewidth=1.1,label="Future equilibrium")
    for boundary in range(protocol["period_length"],protocol["n_updates"],protocol["period_length"]):
        ax.axvline(boundary/1000,color="#E6E9ED",linewidth=.5,zorder=0)
    ax.set_xlim(0,10)
    ax.set_ylim(0,1)
    ax.set_xticks([0,2,4,6,8,10])
    ax.set_yticks([0,.25,.5,.75,1])
    ax.set_title(f"({chr(97+k)}) {LABELS[scenario]}",pad=5)
    if k>=2: ax.set_xlabel(r"Future interaction round ($10^3$)",labelpad=3)
    if k%2==0: ax.set_ylabel("Mean cooperation probability",labelpad=4)
    clean(ax)
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper center",ncol=4,frameon=False,
           bbox_to_anchor=(.53,.995),columnspacing=1.5,handlelength=2.7)
save(fig,"application_trajectories")


# FIGURE2: archive budget sensitivity of the later-period tracking endpoint.
fig,axs=plt.subplots(2,2,figsize=(7.16,3.9),sharex=True,sharey=True)
fig.subplots_adjust(left=.085,right=.985,bottom=.14,top=.83,wspace=.20,hspace=.39)
all_high=[]
for k,(ax,scenario) in enumerate(zip(axs.ravel(),SCENARIOS)):
    for method in METHODS:
        triples=[]
        for m in MS:
            name=config_name(scenario,m,method)
            ss=metric_summary(name,"track_err_post")
            triples.append([ss["mean"],ss["ci_low"],ss["ci_high"]])
            manifest["tracking_error"].append({"config":name,"scenario":scenario,"m":m,"method":method,
                "metric":"track_err_post",**ss})
        mean,lo,hi=np.array(triples).T
        style=STYLES[method]
        ax.errorbar(MS,mean,yerr=np.vstack([mean-lo,hi-mean]),capsize=2.5,elinewidth=1.0,
                    color=style["color"],linestyle=style["linestyle"],marker=style["marker"],
                    markerfacecolor=style["markerfacecolor"],label=style["label"])
        all_high.extend(hi.tolist())
    ax.set_xscale("log",base=2)
    ax.set_xticks(MS,[str(m) for m in MS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(6,170)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
    ax.set_title(f"({chr(97+k)}) {LABELS[scenario]}",pad=5)
    if k>=2: ax.set_xlabel(r"Historical observations per cell $m$",labelpad=3)
    if k%2==0: ax.set_ylabel("Tracking error after period 1",labelpad=4)
    clean(ax)
axs[0,0].set_ylim(0,max(all_high)*1.13)
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper center",ncol=3,frameon=False,
           bbox_to_anchor=(.53,.995),columnspacing=2.5,handlelength=2.7)
save(fig,"application_archive_sensitivity")


# FIGURE3: compare learning against the SAME estimated initial policy held fixed.
fig,axs=plt.subplots(1,2,figsize=(7.16,2.15),sharey=True)
fig.subplots_adjust(left=.14,right=.985,bottom=.29,top=.80,wspace=.35)
outcome_keys=["track_err_post","avg_reward_post"]
for j,(ax,key,color,marker) in enumerate(zip(axs,outcome_keys,[BLUE,ORANGE],["o","s"])):
    extremal=[]
    for y,scenario in enumerate(SCENARIOS[::-1]):
        learned=config_name(scenario,32,"learned")
        frozen=config_name(scenario,32,"frozen")
        difference=values(learned,key)-values(frozen,key)
        ss=summarize(difference)
        check=next(row for row in paired_source if row["scenario"]==scenario and row["m"]==32
                   and row["contrast"]=="learned_minus_frozen" and row["metric"]==key)
        deltas=[abs(ss[k]-check[k]) for k in ss]
        paired_differences.extend(deltas)
        assert max(deltas)<1e-14
        manifest["paired_outcomes"].append({"scenario":scenario,"m":32,"contrast":"learned_minus_frozen", "metric":key,**ss})
        mean,lo,hi=(ss[k] for k in ["mean","ci_low","ci_high"])
        ax.errorbar(mean,y,xerr=np.array([[mean-lo],[hi-mean]]),fmt=marker,color=color,
                    markerfacecolor="white" if j==0 else color,capsize=3,linewidth=1.3,markersize=4.5)
        extremal.extend([lo,hi])
    ax.axvline(0,color=GRAY,linestyle=(0,(3,2)),linewidth=.8)
    lo,hi=min(0,min(extremal)),max(0,max(extremal))
    pad=max((hi-lo)*.12,1e-5)
    ax.set_xlim(lo-pad,hi+pad)
    ax.set_yticks(range(4),[LABELS[x] for x in SCENARIOS[::-1]])
    ax.set_ylim(-.45,3.45)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
    ax.tick_params(axis="y",length=0,pad=6)
    ax.spines["left"].set_visible(False)
    if j==0:
        ax.set_title("(a) Tracking error difference",pad=7)
        ax.set_xlabel(r"$\Delta$ tracking error (learning $-$ frozen)",labelpad=4)
    else:
        ax.set_title("(b) Realized reward difference",pad=7)
        ax.set_xlabel(r"$\Delta$ reward (learning $-$ frozen)",labelpad=4)
    clean(ax,axis="x")
    ax.tick_params(axis="y",length=0)
save(fig,"application_paired_outcomes")


# Portable exact numbers for every plotted curve and scalar/paired outcome.
(OUT/"figure_data.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
for key in ["tracking_error","paired_outcomes"]:
    with (OUT/f"{key}_plot_data.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(manifest[key][0]))
        writer.writeheader();writer.writerows(manifest[key])
checks={"source_summary_metric_difference_max":max(metric_differences),"source_paired_metric_difference_max":max(paired_differences),
        "n_configs":len(configs),"n_seeds":len(seeds),"all_figures_vector":True,
        "label_point_size":8.5,"tick_point_size":8}
(OUT/"figure_verification.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")
print("All application figures complete; scalar and paired summaries match the runner.",flush=True)
