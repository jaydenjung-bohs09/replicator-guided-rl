# Replicator-Guided Policy Initialization for Online Reinforcement Learning in Multi-Agent Interfirm Co-opetition

Source code for **Replicator-Guided Policy Initialization for Online Reinforcement Learning in Multi-Agent Interfirm Co-opetition**.

**Conference:** Scheduled for Full Paper presentation at **IEEE BigComp 2027**.

**Authors:** Jayden Jung (first author; Brea Olinda High School) and Myoung-Wan Koo (corresponding author; Department of Computer Science and Engineering, Sogang University; mwkoo@sogang.ac.kr).

**Code repository:** [https://github.com/jaydenjung-bohs09/Multi-Agent-Reinforcement-Learning-Through-Game-Theoretic-Replicator-Dynamics](https://github.com/jaydenjung-bohs09/Multi-Agent-Reinforcement-Learning-Through-Game-Theoretic-Replicator-Dynamics).

This repository contains code and execution instructions. Experiment outputs, raw logs, manuscript files and precomputed figures are not included. The instructions below reproduce the analyses without an external account or API key.

## Research question

Firms choose whether to contribute to a shared data-maintenance task or defer to a partner. A cost-sharing game links this decision to baseline utility, a common maintenance benefit and a divisible contribution cost. A historical payoff estimate supplies an initial contribution probability through replicator analysis. A Bernoulli REINFORCE learner subsequently updates it from observed rewards.

Three policies distinguish initialization from adaptation: neutral initialization with learning, an estimated initialization held fixed, and the same estimated initialization with learning. Comparisons use shared seed streams and exactly matched initial logits for the latter two policies.

## Setup and one-command reproduction

The recorded environment is Python 3.12.14, NumPy 2.5.3, Matplotlib 3.11.2 and PyMuPDF 1.28.2. Python 3.12 is recommended.

```bash
python -m pip install -r requirements.txt
python run_all.py
```

To generate numerical experiments and tables without rendering plots:

```bash
python run_all.py --no-figures
```

All generated files are written below `results/`, which is excluded by `.gitignore`. The scripts resolve paths relative to their own location. Runtime depends on the CPU; rerunning replaces the corresponding generated outputs.

## Source files

| File | Purpose |
| --- | --- |
| `run_application_study.py` | Main experiment: four incentive schedules × three historical archive sizes × three policies |
| `qa_independent.py` | Independent scalar replay, archive/seed reproduction, fallback and metric checks for the main experiment |
| `run_cost_benefit_study.py` | Independent cost increase, benefit decrease and benefit increase, each with all three policies; includes implementation checks |
| `verify_artifact.py` | Reaggregate tracking and utility metrics for both experiments |
| `create_application_figures.py` | Regenerate the three experiment plots from raw trajectories and scalar results |
| `figure_style.py` | Shared plot settings |
| `build_tables.py` | Regenerate numerical tables and manuscript value macros |
| `run_all.py` | Execute the complete pipeline in dependency order |

The root-level scripts listed above form the current paper reproduction pipeline. The existing `src/` directory and `firm_replicator_bandit.py` are retained as earlier prototype code and are not used by `run_all.py`.

## Experimental design

Both studies use 200 agents, 10,000 rounds, 50 paired seeds, learning rate .01, reward-baseline rate .05, and initial logit standard deviation .1. Independent historical-observation noise has standard deviation .12.

The main experiment uses 8, 32 and 128 observations per payoff cell and unchanged, shifted, gradual and reversing incentive schedules. The additional experiment uses 32 observations per cell and varies maintenance cost or shared benefit independently. Each runner writes its full protocol before execution, followed by all configurations, seed-level metrics, raw arrays, aggregate summaries and bootstrap contrasts. No condition is selected based on outcomes.

Tracking is scored after each update against the game that generated that update's reward. Whole-horizon scores cover 10,000 rounds; suffix scores exclude the first 2,000. Confidence intervals resample the 50 independent seeds, using paired differences for policy comparisons. The future payoff matrix and equilibrium are available to the evaluator, not to the policies.

## Run components separately

```bash
python run_application_study.py
python qa_independent.py
python run_cost_benefit_study.py
python verify_artifact.py
python build_tables.py
python create_application_figures.py
```

Generated outputs are organized as:

```text
results/
  application_study/       # main protocols, raw arrays, metrics, summaries and audits
  cost_benefit_study/      # independent perturbation protocols and all outcomes
  application_paper/       # numerical tables and value macros
  application_figures/     # plot PDFs, preview images and plot data
```

The table generator produces numerical assets only. It does not generate or overwrite a bibliography. Figure 1 is the manuscript's workflow illustration; the plotting script regenerates the three experimental figures.

## Scope

The implementation evaluates the specified cost-sharing mechanism and reports equilibrium tracking, realized utility and, in the independent checks, task-maintenance frequency. A tracking improvement does not by itself establish a utility gain. Results depend on the payoff structure, initialization, incentive schedule and evaluation horizon. The update and experiment conventions follow the paper; the distribution organizes experiment outputs below `results/`.
