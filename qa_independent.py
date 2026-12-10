"""Independent scalar replay and raw-output audit. Does not edit the runner."""
from pathlib import Path
import csv
import importlib.util
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent/'results'/'application_study'
spec = importlib.util.spec_from_file_location("application", Path(__file__).resolve().parent / "run_application_study.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

# Stable interior, invalid boundary, unstable interior, and degenerate denominator.
test_payoffs = np.array([[.68,.8472,.5128,.24], [.68,.84,.24,.24],
                         [.84,.68,.24,.52], [.68,.68,.24,.24]])
center, valid, _, _ = m.estimate_center(test_payoffs)
assert np.allclose(center, [.62,.5,.5,.5])
assert np.array_equal(valid, [True,False,False,False])

archives = np.load(ROOT / "historical_archives.npz")
sample = archives["samples"]
offsets = archives["normal_offsets"]
ahat = archives["payoff_hat"]
centers = archives["initial_center"]
assert sample.shape == (50,4,128)
for i,size in enumerate(m.MS):
    assert np.array_equal(sample[:,:,:size].mean(axis=2), ahat[i])

raw = np.load(ROOT / "trajectories.npz")
names = raw["names"].tolist()
paths = raw["p_mean"]
reward_paths = raw["reward_mean"]
targets = raw["target"]
initial_p = raw["initial_p"]
config = json.loads((ROOT / "configs.json").read_text(encoding="utf-8"))
max_replay_mean_error = max_replay_reward_error = max_archive_reproduction_error = 0.
replay_seeds, replay_steps = 3, 37
selected = ["unchanged_m32_neutral", "unchanged_m32_frozen", "unchanged_m32_learned",
            "reversal_m8_neutral", "reversal_m8_frozen", "reversal_m8_learned"]
for seed in range(replay_seeds):
    streams = np.random.SeedSequence(seed).spawn(4)
    expected_archive = np.random.default_rng(streams[0]).normal(m.HIST[:,None],.12,(4,128))
    expected_offsets = np.random.default_rng(streams[1]).standard_normal(200)
    max_archive_reproduction_error = max(max_archive_reproduction_error,
        float(np.max(np.abs(expected_archive-sample[seed]))))
    assert np.array_equal(expected_offsets,offsets[seed])
    uniforms = np.random.default_rng(streams[2]).random((100,200))
    orders = np.random.default_rng(streams[3]).permuted(np.broadcast_to(np.arange(200),(100,200)),axis=1)
    for name in selected:
        j = names.index(name)
        c = config[j]
        p0 = .5 if c["method"]=="neutral" else float(centers[m.MS.index(c["m"]),seed])
        theta = np.log(p0/(1-p0)) + .1*offsets[seed].copy()
        baseline = 0.
        target = m.SCHEDULES[c["scenario"]][0]
        R,T,S,P = .68,.68+.44*(1-target),.24+.44*target,.24
        matrix = [[P,T],[S,R]]
        for step in range(replay_steps):
            prob = 1/(1+np.exp(-theta))
            action = uniforms[step] < prob
            rewards = np.empty(200)
            for position in range(0,200,2):
                i,k = map(int,orders[step,position:position+2])
                rewards[i] = matrix[int(action[i])][int(action[k])]
                rewards[k] = matrix[int(action[k])][int(action[i])]
            mean_reward = sum(rewards)/200
            if c["method"] != "frozen":
                for i in range(200):
                    theta[i] += .01*(rewards[i]-baseline)*(int(action[i])-prob[i])
            baseline = .95*baseline+.05*mean_reward
            mean_p = (1/(1+np.exp(-theta))).mean()
            max_replay_mean_error = max(max_replay_mean_error,abs(float(mean_p)-paths[j,seed,step+1]))
            max_replay_reward_error = max(max_replay_reward_error,abs(float(mean_reward)-reward_paths[j,seed,step]))

with (ROOT / "metrics.csv").open(newline="",encoding="utf-8") as f:
    rows = {(r["config"],int(r["seed"])):r for r in csv.DictReader(f)}
summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
max_metric_error = max_summary_mean_error = 0.
for j,c in enumerate(config):
    expected_targets = np.repeat(m.SCHEDULES[c["scenario"]],2000)
    assert np.array_equal(targets[j,1:],expected_targets)
    assert targets[j,0] == expected_targets[0]
    e = np.abs(paths[j,:,1:]-expected_targets)
    calc = {
        "track_err_all": e.sum(axis=1)/10000,
        "track_err_post": e[:,2000:].sum(axis=1)/8000,
        "occupancy_all": np.count_nonzero(e<=.02,axis=1)/10000,
        "occupancy_post": np.count_nonzero(e[:,2000:]<=.02,axis=1)/8000,
        "avg_reward_all": reward_paths[j].sum(axis=1)/10000,
        "avg_reward_post": reward_paths[j,:,2000:].sum(axis=1)/8000,
        "cum_reward_all": reward_paths[j].sum(axis=1),
        "cum_reward_post": reward_paths[j,:,2000:].sum(axis=1),
        "final_error": e[:,-500:].sum(axis=1)/500,
    }
    for key,vals in calc.items():
        stored = np.array([float(rows[(c["name"],seed)][key]) for seed in range(50)])
        max_metric_error = max(max_metric_error,float(np.max(np.abs(vals-stored))))
        max_summary_mean_error = max(max_summary_mean_error,abs(float(vals.mean())-summary[c["name"]][key]["mean"]))
    if c["method"] == "frozen":
        assert np.array_equal(paths[j],np.broadcast_to(paths[j,:,0,None],(50,10001)))
        learned = names.index(c["name"].replace("_frozen","_learned"))
        assert np.array_equal(initial_p[j],initial_p[learned])

max_frozen_reward_scenario_error = 0.
for budget in (8,32,128):
    ref = names.index(f"unchanged_m{budget}_frozen")
    for scenario in ("shifted","gradual","reversal"):
        other = names.index(f"{scenario}_m{budget}_frozen")
        max_frozen_reward_scenario_error = max(max_frozen_reward_scenario_error,
            float(np.max(np.abs(reward_paths[ref]-reward_paths[other]))))

assert max_frozen_reward_scenario_error < 1e-12
assert max_archive_reproduction_error == 0
assert max_replay_mean_error < 1e-12
assert max_replay_reward_error < 1e-12
assert max_metric_error < 1e-10
assert max_summary_mean_error < 1e-10
report = dict(status="passed",runner_edited=False,
    archive_nested_prefix_and_rng_reproduction="passed",estimate_fallback_cases=4,
    scalar_replay_configs=selected,scalar_replay_seeds=replay_seeds,scalar_replay_updates=replay_steps,
    scalar_replay_max_policy_mean_error=max_replay_mean_error,
    scalar_replay_max_reward_error=max_replay_reward_error,
    target_alignment_and_frozen_policies="passed",raw_metric_rows_checked=len(rows),
    raw_metric_max_error=max_metric_error,summary_mean_max_error=max_summary_mean_error,
    frozen_reward_cross_scenario_max_error=max_frozen_reward_scenario_error)
(ROOT / "qa_independent.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps(report,indent=2))
