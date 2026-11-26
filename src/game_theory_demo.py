"""Tiny game-theory demo: find the mixed-strategy Nash equilibrium of a 2x2 game.

Game: refund-claim game between a Customer (honest / inflated claim) and the support
Agent (approve automatically / verify first). Payoffs are illustrative design numbers.
"""
import numpy as np

# rows = Customer: [Honest, Inflated]; cols = Agent: [Approve, Verify]
cust = np.array([[3, 2],
                 [5, -3]], dtype=float)
agent = np.array([[2, 1],
                  [-5, 1]], dtype=float)

# 1) Pure Nash equilibria: a cell where neither player gains by switching alone.
pure = [(i, j) for i in range(2) for j in range(2)
        if cust[i, j] == cust[:, j].max() and agent[i, j] == agent[i, :].max()]
print("Pure Nash equilibria:", pure or "none")

# 2) Mixed equilibrium: each player mixes so the OTHER is indifferent.
# p = P(Agent verifies) makes the customer indifferent between rows.
a, b, c, d = cust[0, 0], cust[0, 1], cust[1, 0], cust[1, 1]
p = (c - a) / ((c - a) + (b - d))
# q = P(Customer inflates) makes the agent indifferent between columns.
e, f, g, h = agent[0, 0], agent[0, 1], agent[1, 0], agent[1, 1]
q = (e - f) / ((e - f) + (h - g))
print(f"Agent verifies with prob  p = {p:.3f}")
print(f"Customer inflates with prob q = {q:.3f}")
print(f"Customer expected payoff: {(1-p)*a + p*b:.3f} | Agent expected payoff: {(1-q)*e + q*g:.3f}")
