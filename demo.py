"""Train a Q-Learning agent quickly and print one full greedy episode step by step."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import gymnasium as gym
from agents import QLearningAgent
from train import train

ACTIONS = ["South", "North", "East", "West", "Pickup", "Dropoff"]
agent, *_ = train(QLearningAgent, episodes=5000, seed=0)
env = gym.make("Taxi-v4")
state, _ = env.reset(seed=7)
total, done, step = 0, False, 0
while not done:
    a = agent.greedy(state)
    taxi_row, taxi_col, passenger, dest = env.unwrapped.decode(state)
    state, r, term, trunc, _ = env.step(a)
    total += r; step += 1; done = term or trunc
    print(f"step {step:2d}: taxi=({taxi_row},{taxi_col}) passenger_loc={passenger} dest={dest} -> {ACTIONS[a]:7s} reward={r:+.0f}")
print("Total reward:", total, "| delivered:", term)
