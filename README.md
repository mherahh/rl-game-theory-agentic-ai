# Task 5: Reinforcement Learning, Game Theory and Agentic AI

Companion code for the Task 5 technical report (`Task5_RL_GameTheory_Report.docx`).

**What is implemented:** tabular Q-Learning and SARSA on Gymnasium `Taxi-v4`, with a random baseline,
a no-exploration ablation, an exact optimal-value check, and a small game-theory demo.
**What is analysis only:** the ResolveFlow case study (see report Sections 8 to 10).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python run_all.py              # trains 3 variants x 5 seeds, tests, saves graphs and results/summary.json
python demo.py                 # prints one greedy episode step by step
python src/optimal_check.py    # value iteration: true optimal average reward (about 7.87)
python src/game_theory_demo.py # mixed Nash equilibrium of the refund-claim game
```

## Layout
| Path | Purpose |
|---|---|
| `src/agents.py` | `QLearningAgent` and `SarsaAgent` (differ in one line: the update target) |
| `src/train.py` | training loop and greedy evaluation |
| `src/plots.py` | learning curves and test summary |
| `src/optimal_check.py` | value iteration on the environment's own transition model |
| `src/game_theory_demo.py` | pure and mixed Nash equilibrium for a 2x2 game |
| `diagrams/` | Graphviz `.dot` sources and rendered `.png` (regenerate: `dot -Tpng -Gdpi=150 x.dot -o x.png`) |
| `results/` | graphs, `summary.json`, saved Q-table |

## Results (5 seeds, 500 greedy test episodes each)
| Agent | Avg reward | Avg steps | Success |
|---|---|---|---|
| Random | -768.66 | 196.4 | 4.4% |
| Q-Learning | 7.87 | 13.13 | 100% |
| SARSA | 7.77 | 13.23 | 100% |
| Optimal | 7.87 | - | 100% |

## Notes
- `Taxi-v3` is deprecated in Gymnasium 1.4, so this project uses `Taxi-v4`.
- Hyperparameters: alpha 0.1, gamma 0.99, epsilon 1.0 decaying by 0.999 per episode to 0.05, 10,000 episodes.
- Ablation finding: epsilon-greedy was not needed in Taxi because a zero-initialized Q-table with negative rewards explores by itself. This is specific to this environment.
