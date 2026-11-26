"""Training and evaluation loops for the Taxi-v4 environment."""
import gymnasium as gym
import numpy as np
from agents import QLearningAgent, SarsaAgent


def make_env():
    return gym.make("Taxi-v4")


def train(agent_cls, episodes=10000, seed=0, **agent_kwargs):
    env = make_env()
    agent = agent_cls(env.observation_space.n, env.action_space.n,
                      seed=seed, **agent_kwargs)
    rewards, steps, successes = [], [], []

    for ep in range(episodes):
        state, _ = env.reset(seed=seed if ep == 0 else None)
        action = agent.act(state)          # SARSA needs the first action up front
        total, n, done = 0.0, 0, False

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_action = agent.act(next_state)
            agent.update(state, action, reward, next_state, next_action, terminated)
            state, action = next_state, next_action
            total += reward
            n += 1
            done = terminated or truncated

        agent.decay_epsilon()
        rewards.append(total)
        steps.append(n)
        successes.append(1 if terminated else 0)   # terminated = passenger dropped off

    env.close()
    return agent, np.array(rewards), np.array(steps), np.array(successes)


def evaluate(agent=None, episodes=500, seed=123):
    """Run the learned (greedy) policy with NO exploration. agent=None -> random baseline."""
    env = make_env()
    rng = np.random.default_rng(seed)
    rewards, steps, successes = [], [], []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total, n, done = 0.0, 0, False
        while not done:
            action = agent.greedy(state) if agent else int(rng.integers(env.action_space.n))
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            n += 1
            done = terminated or truncated
        rewards.append(total)
        steps.append(n)
        successes.append(1 if terminated else 0)
    env.close()
    return dict(avg_reward=float(np.mean(rewards)), std_reward=float(np.std(rewards)),
                avg_steps=float(np.mean(steps)), success_rate=float(np.mean(successes)))
