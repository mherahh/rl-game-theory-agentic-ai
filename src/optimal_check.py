"""Sanity check: compute the TRUE optimal value of Taxi with value iteration and compare
it to what the learned agent achieves. Uses the environment's own transition model env.P."""
import gymnasium as gym, numpy as np

env = gym.make("Taxi-v4")
P = env.unwrapped.P
nS, nA, gamma = env.observation_space.n, env.action_space.n, 1.0   # undiscounted: matches the reward we report

V = np.zeros(nS)
for _ in range(1000):
    newV = np.array([max(sum(p * (r + (0 if done else gamma * V[s2])) for p, s2, r, done in P[s][a])
                         for a in range(nA)) for s in range(nS)])
    if np.abs(newV - V).max() < 1e-9:
        break
    V = newV

starts = []
for ep in range(500):                      # same 500 start states used in evaluate()
    s, _ = env.reset(seed=123 + ep)
    starts.append(V[s])
print(f"Optimal average reward over the 500 test start states: {np.mean(starts):.3f}")
