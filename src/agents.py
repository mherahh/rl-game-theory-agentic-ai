"""Tabular RL agents: Q-Learning and SARSA.

Both agents keep a Q-table: a 2D array Q[state, action] that stores how good
each action is in each state. They differ in ONE line (the update target).
"""
import numpy as np


class TabularAgent:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.99,
                 epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.999,
                 random_ties=True, seed=0):
        self.n_actions = n_actions
        self.alpha = alpha            # learning rate: how far to move toward the new estimate
        self.gamma = gamma            # discount factor: how much future reward matters
        self.epsilon = epsilon_start  # probability of exploring (random action)
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.random_ties = random_ties  # False = plain argmax (always first best action)
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((n_states, n_actions))   # Q-table starts at zero

    def act(self, state):
        """Epsilon-greedy: explore with prob. epsilon, otherwise exploit."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))      # explore
        return self.greedy(state)                              # exploit

    def greedy(self, state):
        """Best known action. Ties are broken randomly so the agent doesn't
        always pick action 0 while the table is still empty."""
        row = self.q[state]
        if not self.random_ties:
            return int(np.argmax(row))
        best = np.flatnonzero(row == row.max())
        return int(self.rng.choice(best))

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def update(self, s, a, r, s_next, a_next, terminated):
        raise NotImplementedError


class QLearningAgent(TabularAgent):
    """Off-policy: learns about the BEST next action, whatever it actually does."""

    def update(self, s, a, r, s_next, a_next, terminated):
        # If the episode ended, there is no future reward to add.
        target = r if terminated else r + self.gamma * self.q[s_next].max()
        self.q[s, a] += self.alpha * (target - self.q[s, a])


class SarsaAgent(TabularAgent):
    """On-policy: learns about the action it will REALLY take next (incl. exploration)."""

    def update(self, s, a, r, s_next, a_next, terminated):
        target = r if terminated else r + self.gamma * self.q[s_next, a_next]
        self.q[s, a] += self.alpha * (target - self.q[s, a])
