"""Run every experiment and save graphs + metrics to results/.  Usage: python run_all.py"""
import json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import numpy as np
from agents import QLearningAgent, SarsaAgent
from train import train, evaluate
from plots import plot_learning, plot_test_summary

EPISODES, SEEDS = 10000, [0, 1, 2, 3, 4]
os.makedirs("results", exist_ok=True)

configs = {
    "Q-Learning": (QLearningAgent, {}),
    "SARSA": (SarsaAgent, {}),
    "No epsilon, random tie-break": (QLearningAgent, dict(epsilon_start=0.0, epsilon_min=0.0)),
    "No epsilon, plain argmax": (QLearningAgent, dict(epsilon_start=0.0, epsilon_min=0.0, random_ties=False)),
}

curves, evals, tables = {}, {}, {}
for name, (cls, kw) in configs.items():
    curves[name] = dict(reward=[], steps=[], success=[])
    evals[name] = []
    for s in SEEDS:
        agent, r, st, su = train(cls, EPISODES, seed=s, **kw)
        curves[name]["reward"].append(r); curves[name]["steps"].append(st); curves[name]["success"].append(su)
        evals[name].append(evaluate(agent))
        tables[(name, s)] = agent.q
    print(name, "done")

evals["Random baseline"] = [evaluate(None)]

summary = {}
for name, runs in evals.items():
    summary[name] = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))]
                     for k in runs[0]}
# Convergence: first episode where the 200-episode moving-average reward reaches >= 0
def first_ep(runs, w=200, thr=0.0):
    out = []
    for r in runs:
        m = np.convolve(r, np.ones(w) / w, mode="valid")
        idx = np.flatnonzero(m >= thr)
        out.append(int(idx[0] + w) if len(idx) else None)
    return out
conv = {n: first_ep(curves[n]["reward"]) for n in curves}
summary["_episodes_to_converge"] = conv
json.dump(summary, open("results/summary.json", "w"), indent=2)
print("episodes to converge:", conv)

main = {k: curves[k] for k in ["Q-Learning", "SARSA"]}
plot_learning(main, "reward", "Reward per episode (smoothed)", "Learning curve: reward", "results/learning_reward.png")
plot_learning(main, "steps", "Steps per episode (smoothed)", "Learning curve: episode length", "results/learning_steps.png")
plot_learning(main, "success", "Success rate (smoothed)", "Learning curve: success rate", "results/learning_success.png")
plot_learning({k: curves[k] for k in ["Q-Learning", "No epsilon, random tie-break", "No epsilon, plain argmax"]}, "success",
              "Success rate (smoothed)", "Exploration ablation (success rate)", "results/exploration_ablation.png")

names = ["Random baseline", "Q-Learning", "SARSA"]
plot_test_summary(summary, names, "results/test_summary.png")

# Save one trained Q-table for inspection
np.save("results/q_table_qlearning_seed0.npy", tables[("Q-Learning", 0)])
