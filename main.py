"""
Hunt-and-Run: Neuroevolution in a Multi-Agent Predator-Prey Environment

Runners (blue) use a CNN policy evolved with a Genetic Algorithm to navigate
from the bottom to the top of a grid, while Hunters (red) pursue them using
a greedy shortest-path strategy.

Training loop:  run with TRAINING_PHASE = True
Inference/demo: run with TRAINING_PHASE = False  (loads saved .pth weights)
"""

import mesa
import numpy as np
import random
import pygame
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# ─── Simulation constants ──────────────────────────────────────────────────────
GRID_WIDTH = 20
GRID_HEIGHT = 40
NUM_RUNNERS = 12
NUM_HUNTERS = 2
DELAY_TIME = 50           # milliseconds between Pygame frames during demo
POPULATION_SIZE = 30
MAX_STEPS = 120           # steps per episode before the simulation ends
MAX_GENERATION = 15
MUTATION_RATE = 0.11
EXPLORATION_FACTOR = 0.5  # probability of random parent selection (exploration)
GAUSSIAN_NOISE = 0.12     # std-dev of weight perturbation during mutation

# Model checkpoint paths
FIRST_PATH = "nn_t23_first.pth"
BEST_PATH = "nn_t23_best.pth"
LAST_PATH = "nn_t23_last.pth"

TRAINING_PHASE = False
VISUALIZE_ON_TRAINING_STEPS = False

# 3×3 Moore neighbourhood: (dx, dy) offsets including stay-in-place
MOVE_MAPPING = [
    (-1, -1), (0, -1), (1, -1),
    (-1,  0), (0,  0), (1,  0),
    (-1,  1), (0,  1), (1,  1),
]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")


# ─── Neural Network ────────────────────────────────────────────────────────────
class AgentNN(nn.Module):
    """
    Convolutional policy network for a Runner agent.

    Input : flat grid state (GRID_HEIGHT × GRID_WIDTH) encoded as integers
            {0=empty, 1=obstacle, 2=runner, 3=hunter, 4=self}.
    Output: logits over 9 movement actions (Moore neighbourhood).

    Architecture: two Conv2d blocks with MaxPool, followed by two FC layers.
    Dropout regularises the representation during the crossover/mutation loop.
    """

    def __init__(self, output_size: int = 9, dropout_prob: float = 0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.fc1 = nn.Linear(32 * 10 * 5, 128)
        self.fc2 = nn.Linear(128, output_size)
        self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 1, GRID_HEIGHT, GRID_WIDTH)
        x = torch.relu(self.pool(self.conv1(x)))
        x = torch.relu(self.pool(self.conv2(x)))
        x = x.view(-1, 32 * 10 * 5)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


# ─── Genetic Algorithm ─────────────────────────────────────────────────────────
class GeneticAlgorithm:
    """
    Neuroevolution loop: maintains a population of AgentNN instances and
    iteratively improves them through selection, crossover, and mutation.
    """

    def __init__(self):
        self.population = np.array([AgentNN().to(device) for _ in range(POPULATION_SIZE)])

    def evaluate_fitness(self, nn_model: AgentNN) -> tuple[float, int]:
        """Run one full episode and return (avg_fitness, num_escaped)."""
        nn_model.to(device)
        sim = HuntNRun(ga_mode=True, ga_population=[nn_model] * NUM_RUNNERS)
        while not sim.terminated:
            sim.step()

        total_fitness = 0
        num_escaped = 0
        for runner in sim.runners:
            # Reward forward progress toward the exit (y=0).
            forward_reward = (GRID_HEIGHT - 1 - runner.pos[1]) * 3
            fitness = forward_reward

            # Bonus for spacing out — reduces crowding at bottlenecks.
            min_distance = min(
                (np.linalg.norm(np.array(runner.pos) - np.array(other.pos))
                 for other in sim.runners if other is not runner),
                default=0.0,
            )
            fitness += max(0, min_distance - 1)

            if runner.escaped:
                fitness += 12_000
                num_escaped += 1

            total_fitness += fitness

        return total_fitness / NUM_RUNNERS, num_escaped

    def select_parents(self, fitnesses: tuple) -> tuple:
        """
        Fitness-proportional selection with random exploration.

        With probability EXPLORATION_FACTOR two parents are chosen uniformly
        at random to prevent premature convergence.
        """
        if random.random() < EXPLORATION_FACTOR:
            selected = random.sample(self.population.tolist(), 2)
        else:
            selected = random.choices(self.population, weights=fitnesses, k=2)
        return selected[0], selected[1]

    def crossover(self, parent1: AgentNN, parent2: AgentNN) -> AgentNN:
        """Uniform layer-wise crossover: each parameter tensor is copied from one parent."""
        child = AgentNN().to(device)
        for child_param, p1_param, p2_param in zip(
            child.parameters(), parent1.parameters(), parent2.parameters()
        ):
            if random.randint(0, 1) == 0:
                child_param.data.copy_(p1_param.data)
            else:
                child_param.data.copy_(p2_param.data)
        return child

    def mutate(self, nn_model: AgentNN) -> None:
        """Gaussian weight perturbation applied per-parameter tensor."""
        nn_model.to(device)
        for param in nn_model.parameters():
            if random.random() < MUTATION_RATE:
                noise = torch.randn(param.size(), device=param.device) * GAUSSIAN_NOISE
                param.data.add_(noise)

    def evolve(self) -> tuple[AgentNN, float]:
        """Produce the next generation and return the best individual."""
        fitness_results = [self.evaluate_fitness(nn) for nn in self.population]
        fitnesses, _ = zip(*fitness_results)

        new_population = []
        while len(new_population) < POPULATION_SIZE:
            parent1, parent2 = self.select_parents(fitnesses)
            child = self.crossover(parent1, parent2)
            self.mutate(child)
            new_population.append(child)

        self.population = np.array(new_population)
        best_index = int(np.argmax(fitnesses))
        return self.population[best_index], fitnesses[best_index]


# ─── Agent Base Class ──────────────────────────────────────────────────────────
class Critter(mesa.Agent):
    """
    Shared base for Runner and Hunter agents.

    Provides grid scanning (get_sensors) and occupancy checking utilities
    so subclasses focus only on their movement policies.
    """

    # Cell encoding used by get_sensors
    _CELL_EMPTY = 0
    _CELL_OBSTACLE = 1
    _CELL_RUNNER = 2
    _CELL_HUNTER = 3
    _CELL_SELF = 4

    def __init__(self, unique_id, model, pos):
        super().__init__(unique_id, model)
        self.pos = pos

    def get_sensors(self) -> np.ndarray:
        """Return a flat (GRID_HEIGHT × GRID_WIDTH,) integer array of the full grid state."""
        sensors = []
        for y in range(GRID_HEIGHT):
            for x in range(GRID_WIDTH):
                cell_contents = self.model.grid.get_cell_list_contents((x, y))
                cell_value = self._CELL_EMPTY
                for agent in cell_contents:
                    if agent is self:
                        cell_value = self._CELL_SELF
                    elif getattr(agent, "type", None) == "Obstacle":
                        cell_value = self._CELL_OBSTACLE
                    elif getattr(agent, "type", None) == "Hunter":
                        cell_value = self._CELL_HUNTER
                    elif getattr(agent, "type", None) == "Runner":
                        cell_value = self._CELL_RUNNER
                    if cell_value:
                        break
                sensors.append(cell_value)
        return np.array(sensors, dtype=np.float32)

    def check_if_occupied(self, x: int, y: int) -> int:
        """Return the occupancy code for cell (x, y), treating out-of-bounds as obstacle."""
        if x < 0 or y < 0 or x >= GRID_WIDTH or y >= GRID_HEIGHT:
            return self._CELL_OBSTACLE
        cell_contents = self.model.grid.get_cell_list_contents((x, y))
        if not cell_contents:
            return self._CELL_EMPTY
        agent = cell_contents[0]
        type_map = {"Obstacle": self._CELL_OBSTACLE, "Runner": self._CELL_RUNNER, "Hunter": self._CELL_HUNTER}
        return type_map.get(agent.type, self._CELL_EMPTY)


# ─── Runner ────────────────────────────────────────────────────────────────────
class Runner(Critter):
    """
    Agent that tries to reach y=0 (the exit row) without being caught.

    Movement is decided by the CNN policy network. If the runner detects it
    is stuck (oscillating between ≤2 positions), it falls back to a random
    valid move to break out of the loop.
    """

    def __init__(self, unique_id, model, pos, nn_model: AgentNN):
        super().__init__(unique_id, model, pos)
        self.type = "Runner"
        self.nn = nn_model
        self.alive = True
        self.escaped = False
        self.max_history = 5
        self.position_history = []
        self.disabled = True   # prevents duplicate obstacle placement after escape

    def get_random_move(self) -> tuple[int, int]:
        """Pick a random valid (dx, dy) from the Moore neighbourhood."""
        valid_moves = [
            (dx, dy) for dx, dy in MOVE_MAPPING
            if self.check_if_occupied(self.pos[0] + dx, self.pos[1] + dy) == self._CELL_EMPTY
        ]
        return random.choice(valid_moves) if valid_moves else (0, 0)

    def is_stuck(self) -> bool:
        """Return True if the runner has been cycling through ≤2 positions recently."""
        if len(self.position_history) < self.max_history:
            return False
        return len(set(self.position_history)) <= 2

    def step(self):
        if not self.alive:
            return

        if self.pos[1] == 0:
            self.escaped = True
            self.alive = False
            return

        self.position_history.append(self.pos)
        if len(self.position_history) > self.max_history:
            self.position_history.pop(0)

        if self.is_stuck():
            dx, dy = self.get_random_move()
        else:
            sensors = self.get_sensors()
            sensors_tensor = torch.tensor(sensors, dtype=torch.float32, device=device)
            outputs = self.nn(sensors_tensor)
            action_index = int(torch.argmax(outputs).item()) % 9
            dx, dy = MOVE_MAPPING[action_index]

        new_x, new_y = self.pos[0] + dx, self.pos[1] + dy
        if self.check_if_occupied(new_x, new_y) == self._CELL_EMPTY:
            self.model.grid.move_agent(self, (new_x, new_y))
            self.pos = (new_x, new_y)
            if new_y == 0:
                self.escaped = True
                self.alive = False


# ─── Hunter ────────────────────────────────────────────────────────────────────
class Hunter(Critter):
    """
    Greedy predator that always moves toward the nearest living Runner.

    After each move it eliminates any Runner within a 1-cell radius.
    """

    def __init__(self, unique_id, model, pos):
        super().__init__(unique_id, model, pos)
        self.type = "Hunter"

    def find_nearest_runner(self):
        """Return the closest living Runner, or None if none remain."""
        nearest, min_dist = None, float("inf")
        for runner in self.model.runners:
            if runner.alive:
                dist = np.linalg.norm(np.array(self.pos) - np.array(runner.pos))
                if dist < min_dist:
                    min_dist, nearest = dist, runner
        return nearest

    def step(self):
        target = self.find_nearest_runner()
        if target is None:
            return

        rx, ry = target.pos
        possible_moves = [
            (self.pos[0] + dx, self.pos[1] + dy)
            for dx, dy in MOVE_MAPPING
            if self.check_if_occupied(self.pos[0] + dx, self.pos[1] + dy) == self._CELL_EMPTY
        ]
        if not possible_moves:
            return

        distances = [np.linalg.norm(np.array(move) - np.array((rx, ry))) for move in possible_moves]
        min_dist = min(distances)
        best_moves = [m for m, d in zip(possible_moves, distances) if d == min_dist]
        chosen = random.choice(best_moves)

        self.model.grid.move_agent(self, chosen)
        self.pos = chosen

        # Catch any runner within the 1-cell neighbourhood
        for runner in self.model.runners:
            if (runner.alive
                    and abs(self.pos[0] - runner.pos[0]) <= 1
                    and abs(self.pos[1] - runner.pos[1]) <= 1):
                runner.alive = False


# ─── Obstacle ─────────────────────────────────────────────────────────────────
class Obstacle(mesa.Agent):
    """Static cell blocker — used for walls and the tombstones of caught runners."""

    def __init__(self, unique_id, model, pos, was_runner_and_won: bool = False, runner_id=None):
        super().__init__(unique_id, model)
        self.type = "Obstacle"
        self.pos = pos
        self.runner_id = runner_id
        self.was_runner_and_won = was_runner_and_won  # rendered green to mark a successful escape

    def step(self):
        pass


# ─── Mesa Model ───────────────────────────────────────────────────────────────
class HuntNRun(mesa.Model):
    """
    Top-level simulation model.

    Manages the grid, agent schedule, and episode termination logic.
    Can run in GA mode (headless, fast) or interactive Pygame mode.
    """

    def __init__(self, delay: int = 0, ga_mode: bool = False, ga_population=None):
        super().__init__()
        self.grid = mesa.space.MultiGrid(GRID_WIDTH, GRID_HEIGHT, torus=False)
        self.schedule = mesa.time.RandomActivation(self)
        self.delay = delay
        self.step_count = 0
        self.terminated = False
        self.runners = []
        self.hunters = []
        self.obstacles = []
        self.ga_mode = ga_mode
        self.ga_population = ga_population
        self._obstacle_counter = 0
        self._create_boundaries()
        self._create_agents()

    def _next_obstacle_id(self) -> str:
        self._obstacle_counter += 1
        return f"obs_{self._obstacle_counter}"

    def _create_boundaries(self):
        """Place wall obstacles along the bottom row and both side columns."""
        for x in range(GRID_WIDTH):
            obs = Obstacle(self._next_obstacle_id(), self, (x, GRID_HEIGHT - 1))
            self.grid.place_agent(obs, (x, GRID_HEIGHT - 1))

        for y in range(GRID_HEIGHT):
            for x in [0, GRID_WIDTH - 1]:
                obs = Obstacle(self._next_obstacle_id(), self, (x, y))
                self.grid.place_agent(obs, (x, y))

    def _create_agents(self):
        """Spawn Runners near the bottom and Hunters near the top."""
        runner_positions = []
        y = GRID_HEIGHT - 2
        while len(runner_positions) < NUM_RUNNERS and y >= 1:
            for x in range(1, GRID_WIDTH - 1, 3):
                if len(runner_positions) < NUM_RUNNERS:
                    runner_positions.append((x, y))
            y -= 1

        for i, pos in enumerate(runner_positions):
            nn_model = AgentNN() if not self.ga_population else random.choice(self.ga_population)
            runner = Runner(f"r_{i}", self, pos, nn_model)
            self.grid.place_agent(runner, pos)
            self.schedule.add(runner)
            self.runners.append(runner)

        for i in range(NUM_HUNTERS):
            while True:
                x = random.randint(1, GRID_WIDTH - 2)
                if self.grid.is_cell_empty((x, 1)):
                    hunter = Hunter(f"h_{i}", self, (x, 1))
                    self.grid.place_agent(hunter, (x, 1))
                    self.schedule.add(hunter)
                    self.hunters.append(hunter)
                    break

    def step(self):
        self.schedule.step()
        self.step_count += 1

        for runner in self.runners:
            if runner.escaped and not runner.disabled:
                runner.disabled = True
                obs = Obstacle(
                    self._next_obstacle_id(), self, runner.pos,
                    was_runner_and_won=True, runner_id=runner.unique_id,
                )
                self.grid.place_agent(obs, runner.pos)
                self.schedule.add(obs)
                self.obstacles.append(obs)
            elif not runner.alive and not runner.escaped:
                obs = Obstacle(self._next_obstacle_id(), self, runner.pos)
                self.grid.place_agent(obs, runner.pos)
                self.obstacles.append(obs)

        if all(not r.alive for r in self.runners) or self.step_count >= MAX_STEPS:
            self.terminated = True

    def reset(self):
        self.grid = mesa.space.MultiGrid(GRID_WIDTH, GRID_HEIGHT, torus=False)
        self.schedule = mesa.time.RandomActivation(self)
        self.runners, self.hunters, self.obstacles = [], [], []
        self.step_count = 0
        self.terminated = False
        self._obstacle_counter = 0
        self._create_boundaries()
        self._create_agents()


# ─── Pygame Visualisation ─────────────────────────────────────────────────────
def run_pygame(model: HuntNRun, generation: int = None):
    """Render the simulation in a Pygame window, stepping the model each frame."""
    pygame.init()
    cell_size = 20
    screen = pygame.display.set_mode((GRID_WIDTH * cell_size, GRID_HEIGHT * cell_size))
    pygame.display.set_caption("Hunt and Run Simulation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        screen.fill((200, 200, 200))

        if generation is not None:
            text = font.render(f"Generation: {generation + 1}  Step: {model.step_count}", True, (0, 0, 0))
            screen.blit(text, (10, 10))

        num_escaped = 0
        for agent in model.schedule.agents:
            if not hasattr(agent, "pos"):
                continue
            x, y = agent.pos
            obj_type = getattr(agent, "type", None)

            if obj_type == "Obstacle":
                color = (0, 255, 0) if agent.was_runner_and_won else (0, 0, 0)
            elif obj_type == "Hunter":
                color = (255, 0, 0)
            elif obj_type == "Runner":
                if agent.alive:
                    color = (0, 0, 255)
                elif agent.escaped:
                    num_escaped += 1
                    color = (0, 255, 0)
                else:
                    color = (50, 50, 50)
            else:
                continue

            pygame.draw.circle(
                screen, color,
                (x * cell_size + cell_size // 2, y * cell_size + cell_size // 2),
                cell_size // 2,
            )

        if model.terminated:
            running = False
            msg = f"Runners won. Score: {num_escaped}" if num_escaped > 0 else "Hunters won"
            label = font.render(msg, True, (0, 0, 0))
            screen.blit(label, (GRID_WIDTH * cell_size // 2 - label.get_width() // 2, 40))

        pygame.display.flip()
        model.step()
        clock.tick(60)
        pygame.time.delay(model.delay)

    pygame.display.flip()
    pygame.time.delay(1000)
    pygame.quit()


# ─── Training ─────────────────────────────────────────────────────────────────
def run_ga_evolution():
    """Run the full GA training loop and save checkpoints after each generation."""
    ga = GeneticAlgorithm()
    best_overall_avg_fitness = -float("inf")
    best_overall = None
    avg_fitness_list, best_fitness_list, escaped_list = [], [], []

    for gen in range(MAX_GENERATION):
        fitness_results = [ga.evaluate_fitness(nn) for nn in ga.population]
        fitnesses, num_escaped_list = zip(*fitness_results)

        avg_fitness = float(np.mean(fitnesses))
        max_fitness = float(np.max(fitnesses))
        best_index = int(np.argmax(fitnesses))
        best_nn = ga.population[best_index]

        escaped_list.append(num_escaped_list[best_index])
        avg_fitness_list.append(avg_fitness)
        best_fitness_list.append(max_fitness)

        print(f"Generation {gen + 1}: Avg={avg_fitness:.2f}  Max={max_fitness:.2f}  Escaped={escaped_list[-1]}")

        if avg_fitness > best_overall_avg_fitness:
            best_overall_avg_fitness = avg_fitness
            best_overall = best_nn
            torch.save(best_overall.state_dict(), BEST_PATH)

        if gen == 0:
            torch.save(best_nn.state_dict(), FIRST_PATH)

        torch.save(best_nn.state_dict(), LAST_PATH)
        ga.evolve()

        if VISUALIZE_ON_TRAINING_STEPS:
            _run_visual(LAST_PATH)

    plot_evolution_progress(avg_fitness_list, best_fitness_list)
    plot_escape_rate(escaped_list)


# ─── Inference helpers ────────────────────────────────────────────────────────
def _load_model(path: str) -> AgentNN:
    model = AgentNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model


def _run_visual(path: str):
    sim = HuntNRun(delay=DELAY_TIME, ga_population=[_load_model(path)])
    run_pygame(sim)


def run_simulation_with_saved_model(path: str = BEST_PATH):
    """Load a saved model and run an interactive Pygame demo."""
    _run_visual(path)


def compare_generations():
    """Play back first, best, and last saved checkpoints in sequence."""
    for path in (FIRST_PATH, BEST_PATH, LAST_PATH):
        _run_visual(path)


# ─── Plotting ─────────────────────────────────────────────────────────────────
def plot_evolution_progress(avg_fitness: list, best_fitness: list):
    generations = range(1, MAX_GENERATION + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(generations, avg_fitness, marker="o", label="Average Fitness")
    plt.plot(generations, best_fitness, marker="s", label="Max Fitness")
    for i, (a, b) in enumerate(zip(avg_fitness, best_fitness)):
        plt.text(i + 1, a, f"{a:.1f}", ha="right", va="bottom", fontsize=9, color="blue")
        plt.text(i + 1, b, f"{b:.1f}", ha="right", va="bottom", fontsize=9, color="red")
    plt.xlabel("Generation")
    plt.ylabel("Fitness Score")
    plt.title("Evolutionary Performance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_escape_rate(escaped: list):
    generations = range(1, MAX_GENERATION + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(generations, escaped, marker="o", label="Escaped")
    for i, v in enumerate(escaped):
        plt.text(i + 1, v, str(v), ha="right", va="bottom", fontsize=9)
    plt.xlabel("Generation")
    plt.ylabel("Runners Escaped")
    plt.title("Escape Rate Over Generations")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if TRAINING_PHASE:
        run_ga_evolution()
    else:
        compare_generations()
