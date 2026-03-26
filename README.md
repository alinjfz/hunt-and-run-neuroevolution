# Hunt-and-Run: Neuroevolution in a Multi-Agent Predator-Prey Environment

A multi-agent simulation in which **Runner** agents learn to escape a 20×40 grid while avoiding **Hunter** agents. Runners are controlled by a **CNN policy network** whose weights are evolved over generations using a **Genetic Algorithm (GA)** — no gradient-based training, no labelled data. Hunters use a fixed greedy pursuit strategy.

![demo](assets/demo.gif)

---

## Abstract

> *This study extends the Hunters and Runners game within the scope of adaptive systems by combining Genetic Algorithms (GA) and Neural Networks (NN). The goal is to enable agents to develop optimal behaviour without supervised learning. Results highlight the importance of designing fitness functions in guiding evolution and show how genetic evolution improves the learning of neural networks to create self-improving artificial intelligence.*

---

## How it works

```
┌──────────────────────────────┐
│  Exit row  (y = 0)   ↑       │
│                              │
│  Hunters start near top      │  Red   = Hunter (greedy chase)
│                              │  Blue  = Runner (CNN policy, GA-evolved)
│  Runners start near bottom   │  Green = Escaped runner
│                              │  Black = Wall / caught runner
│  Wall row  (y = 39)  ↓       │
└──────────────────────────────┘
```

Each step, a Runner's CNN receives the full 20×40 grid encoded as integers (`0`=empty, `1`=obstacle, `2`=runner, `3`=hunter, `4`=self) and outputs a move action over the **Moore neighbourhood** (9 directions including stay). The GA evolves the CNN weights across 15 generations.

---

## Neural Network Architecture

```
Input: 20×40 grid (flat → 1×40×20)
  │
  ├─ Conv2d(1→16, 3×3, pad=1) → ReLU → MaxPool(2×2)
  ├─ Conv2d(16→32, 3×3, pad=1) → ReLU → MaxPool(2×2)
  ├─ Flatten → Linear(1600→128) → ReLU → Dropout(0.5)
  └─ Linear(128→9)   ← 9 movement logits
```

A CNN was chosen over a flat MLP because the grid has inherent spatial structure — convolutional layers extract local patterns (nearby hunters, obstacle clusters) without requiring the network to learn spatial relationships from scratch.

---

## Genetic Algorithm

| Component | Detail |
|---|---|
| Population size | 30 individuals |
| Encoding | Raw weight tensors (each network is a "chromosome") |
| Selection | Fitness-proportional (roulette) with 50% random exploration to prevent premature convergence |
| Crossover | Uniform layer-wise: each parameter tensor is inherited from one parent with equal probability |
| Mutation | Gaussian noise (σ=0.12) added per-parameter tensor with probability 0.11 |
| Generations | 15 |

### Fitness function

```
fitness(runner) = forward_progress × 3           # reward moving toward exit
               + max(0, nearest_neighbour_dist - 1)  # spacing bonus
               + 12,000  if escaped              # escape bonus
```

**Fitness function iterations:** Several versions were tested before reaching this design. Rewarding steps-survived led to passive tactics. Rewarding only forward movement made runners predictable. A grouping strategy (2/3/5 groups) had little effect. The final design — forward progress + spacing bonus — produced diverse, unpredictable movement and the highest escape rates.

---

## Results

| Generation | Avg Fitness | Escaped Runners |
|---|---|---|
| 1–7 | Low, inconsistent | 0–2 |
| 8–9 | Sharp increase, peak 6088.5 | Up to 6 |
| 10–15 | Stabilised 3000–5000 | 3–6 |

By generation 8–9 runners developed emergent behaviours: **zig-zag evasion**, **spacing out** to avoid clustering, and exploiting blind spots in the greedy hunter strategy.

---

## Project structure

```
hunt-and-run-neuroevolution/
├── main.py              # Simulation, GA, neural network, visualisation
├── requirements.txt     # Python dependencies
├── nn_t23_first.pth     # Weights — generation 1  (untrained baseline)
├── nn_t23_best.pth      # Weights — best fitness overall
├── nn_t23_last.pth      # Weights — final generation
└── assets/
    └── demo.gif         # Animated demo
```

---

## Getting started

```bash
pip install -r requirements.txt
python main.py
```

By default (`TRAINING_PHASE = False`) the script loads all three checkpoints and plays them back in sequence so you can see how behaviour evolved. To retrain from scratch:

```python
# top of main.py
TRAINING_PHASE = True
```

Training runs 15 generations (~10–20 min on CPU, faster on MPS/CUDA).

---

## Design decisions

| Decision | Reason |
|---|---|
| CNN over MLP | Preserves spatial structure of the grid through conv layers |
| 50% exploration in parent selection | Prevents premature convergence to a local optimum |
| Layer-wise crossover | Keeps coherent feature hierarchies from each parent |
| Stuck-detection fallback | Breaks oscillation loops without extra training signal |
| Fixed greedy Hunter | Keeps focus on Runner evolution; adaptive hunters are future work |

---

## Tech stack

- **[Mesa](https://mesa.readthedocs.io/)** — multi-agent simulation framework
- **PyTorch** — CNN + GPU inference (MPS on Apple Silicon, CUDA on Nvidia)
- **Pygame** — real-time visualisation
- **NumPy** — fitness evaluation and array operations
