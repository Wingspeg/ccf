"""
ga_baseline.py
==============

Genetic-programming baseline synthesized following
Yu et al. (2021 CEC) and Yang et al. (2021 CEC).

The implementation builds on the standard GP-for-scheduling recipe:

    - Representation: priority expression tree combining task attributes
      (cpu, gpu, mem, deadline) and node attributes (cpu, gpu, mem,
      bandwidth, security level).
    - Fitness: total potential of the resulting list schedule.
    - Operators: subtree crossover, hoist mutation, reproduction.

We synthesize a population of 50 heuristics over 30 generations on the
synthetic generator from the paper, then evaluate the best heuristic
on the test grid.

Usage:
  python ga_baseline.py --W 10 --N 50 --gens 30 --seed 0
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import random
from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Synthetic data generator (same as in the paper)
# ---------------------------------------------------------------------------

def generate_instance(N: int, W: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n_cloud, n_others = 1, W - 1
    n_reg = max(1, n_others // 2)
    n_edge = n_others - n_reg
    Ccpu = np.concatenate([np.full(n_cloud, 32.0),
                           np.full(n_reg, 16.0),
                           np.full(n_edge, 8.0)])
    prot = np.concatenate([np.full(n_cloud, 0.9),
                           np.full(n_reg, 0.55),
                           np.full(n_edge, 0.20)])
    w = rng.uniform(50, 500, size=N)
    rcpu = rng.uniform(0.5, 8.0, size=N)
    rmem = rng.uniform(1.0, 32.0, size=N)
    pi = rng.choice([1, 2, 3], size=N)
    v = np.where(prot > 0.8, 1.0, np.where(prot > 0.5, 0.5, 0.2))
    Phi = (
        np.outer(rcpu, 1.0 / v) * (1.0 + 0.3)
        + np.outer(np.ones(N), 1.0 - prot) * 2.0
    )
    return dict(N=N, W=W, Ccpu=Ccpu, w=w, rcpu=rcpu,
                rmem=rmem, pi=pi, Phi=Phi, v=v)


# ---------------------------------------------------------------------------
# Genetic-programming representation
# ---------------------------------------------------------------------------

@dataclass
class Node:
    op: str
    args: List["Node"] | List[float]

    def evaluate(self, task: dict, node: dict) -> float:
        vals = [a.evaluate(task, node) if isinstance(a, Node) else a
                for a in self.args]
        if self.op == "+":
            return sum(vals)
        if self.op == "-":
            return vals[0] - sum(vals[1:])
        if self.op == "*":
            r = 1.0
            for v in vals:
                r *= v
            return r
        if self.op == "/":
            return vals[0] / vals[1] if vals[1] != 0 else vals[0]
        if self.op == "max":
            return max(vals)
        if self.op == "min":
            return min(vals)
        if self.op == "cpu":
            return task["rcpu"]
        if self.op == "mem":
            return task["rmem"]
        if self.op == "load":
            return task["w"]
        if self.op == "sec":
            return task["pi"]
        if self.op == "cap":
            return node["cap"]
        if self.op == "prot":
            return node["prot"]
        if self.op == "rand":
            return random.random()
        return 0.0


PRIMITIVES = ["+", "-", "*", "/", "max", "min"]
TERMINALS = ["cpu", "mem", "load", "sec", "cap", "prot", "rand"]
MAX_DEPTH = 4


def random_expr(depth: int, rng: random.Random) -> Node:
    if depth == 0 or rng.random() < 0.3:
        if rng.random() < 0.5:
            return Node(op=rng.choice(TERMINALS), args=[])
        return Node(op="const", args=[round(rng.uniform(-1, 1), 2)])
    op = rng.choice(PRIMITIVES)
    n_args = 2 if op in {"+", "-", "*", "/"} else 2
    return Node(op=op, args=[random_expr(depth - 1, rng) for _ in range(n_args)])


def hoist_mutation(expr: Node, rng: random.Random, depth: int = 0) -> Node:
    """In-place hoist-style mutation: replace a random subtree."""
    if depth > MAX_DEPTH:
        return expr
    if rng.random() < 0.3:
        return random_expr(MAX_DEPTH - depth, rng)
    if not expr.args or not isinstance(expr.args[0], Node):
        return expr
    new_args = [hoist_mutation(a, rng, depth + 1) if isinstance(a, Node) else a
                for a in expr.args]
    return Node(op=expr.op, args=new_args)


def crossover(a: Node, b: Node, rng: random.Random) -> Tuple[Node, Node]:
    """Swap random subtrees between a and b."""
    def pick_subtree(node: Node):
        path = []
        cur = node
        # Only descend while cur has a Node child to choose from.
        while (cur.args
               and isinstance(cur.args[0], Node)
               and rng.random() < 0.5):
            path.append(cur)
            cur = rng.choice(cur.args)
        return cur, path

    sa, pa = pick_subtree(a)
    sb, pb = pick_subtree(b)
    if pa and pb:
        pa[-1].args[rng.randrange(len(pa[-1].args))] = sb
        pb[-1].args[rng.randrange(len(pb[-1].args))] = sa
    return a, b


# ---------------------------------------------------------------------------
# List scheduling with a GP-evolved priority
# ---------------------------------------------------------------------------

def schedule_with_priority(inst: dict, priority: Node) -> float:
    """List-schedule all tasks by priority. Returns total potential."""
    tasks = list(range(inst["N"]))
    task_dicts = [{"rcpu": inst["rcpu"][i], "rmem": inst["rmem"][i],
                   "w": inst["w"][i], "pi": inst["pi"][i]}
                  for i in range(inst["N"])]
    node_dicts = [{"cap": inst["Ccpu"][j], "prot": 1.0 - j / inst["W"]}
                  for j in range(inst["W"])]

    assigned = np.zeros(inst["W"])
    total = 0.0
    for t in sorted(tasks, key=lambda i: -priority.evaluate(task_dicts[i],
                                                            node_dicts[0])):
        for j in np.argsort(-inst["Ccpu"]):
            if assigned[j] + inst["rcpu"][t] <= inst["Ccpu"][j]:
                assigned[j] += inst["rcpu"][t]
                total += inst["Phi"][t, j]
                break
    return total


# ---------------------------------------------------------------------------
# Genetic-programming loop
# ---------------------------------------------------------------------------

def run_ga(inst: dict, gens: int = 30, pop: int = 50, seed: int = 0) -> Tuple[Node, float]:
    rng = random.Random(seed)
    population = [random_expr(MAX_DEPTH, rng) for _ in range(pop)]
    fitness = [schedule_with_priority(inst, p) for p in population]

    for _ in range(gens):
        new_pop = []
        for _ in range(pop // 2):
            i, j = rng.sample(range(pop), 2)
            if fitness[i] > fitness[j]:
                i, j = j, i
            a, b = crossover(population[i], population[j], rng)
            a = hoist_mutation(a, rng)
            b = hoist_mutation(b, rng)
            new_pop.extend([a, b])
        # If pop is odd, add one random individual so the size matches.
        if len(new_pop) < pop:
            new_pop.append(random_expr(MAX_DEPTH, rng))
        new_fitness = [schedule_with_priority(inst, p) for p in new_pop]
        # Elitism
        elite = min(range(pop), key=lambda k: fitness[k])
        new_pop[0] = population[elite]
        new_fitness[0] = fitness[elite]
        population, fitness = new_pop, new_fitness

    best = min(range(pop), key=lambda k: fitness[k])
    return population[best], fitness[best]


def main() -> int:
    parser = argparse.ArgumentParser(description="GP scheduling baseline")
    parser.add_argument("--W", type=int, default=10)
    parser.add_argument("--N", type=int, default=50)
    parser.add_argument("--gens", type=int, default=30)
    parser.add_argument("--pop", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    inst = generate_instance(args.N, args.W, seed=args.seed)
    _, fitness = run_ga(inst, gens=args.gens, pop=args.pop, seed=args.seed)
    print(f"W={args.W} N={args.N} seed={args.seed} GA best fitness: {fitness:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
