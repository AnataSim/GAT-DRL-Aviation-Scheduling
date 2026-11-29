"""
baseline_ga.py – Genetic Algorithm Baseline for Flight Rescheduling
=====================================================================
Standard GA with tournament selection, crossover, mutation operating on
per-flight action chromosomes. Uses the same environment & reward function
as the GAT-PPO agent for fair comparison.
"""

import os, time, copy
import numpy as np
from src.env_flight import FlightSchedulingEnv, NUM_ACTIONS

# ═══════════════════════════════════════════════════════════════════════════
# Genetic Algorithm
# ═══════════════════════════════════════════════════════════════════════════
class GeneticAlgorithm:
    """GA for flight rescheduling – chromosome = per-flight action vector."""

    def __init__(self, env: FlightSchedulingEnv,
                 pop_size=30, n_generations=25,
                 crossover_rate=0.85, mutation_rate=0.15,
                 tournament_k=5, elitism=4, seed=42):
        self.env = env
        self.n_flights = env.n_flights
        self.n_actions = NUM_ACTIONS
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_k = tournament_k
        self.elitism = elitism
        self.rng = np.random.RandomState(seed)

    # ── fitness evaluation ───────────────────────────────────────────────
    def _evaluate(self, chromosome):
        """Reset env, apply chromosome actions, return cumulative reward."""
        self.env.reset()
        total_reward = 0.0
        for step in range(self.env.max_steps):
            _, reward, done, info = self.env.step(chromosome)
            total_reward += reward
            if done:
                break
        return total_reward, info

    # ── initialisation ───────────────────────────────────────────────────
    def _init_population(self):
        # Guarantee that unoptimized baseline (all keep) is in initial population
        pop = [np.zeros(self.n_flights, dtype=int)]
        for _ in range(self.pop_size - 1):
            chrom = self.rng.choice(self.n_actions, size=self.n_flights, p=[0.4, 0.2, 0.15, 0.1, 0.05, 0.1])
            pop.append(chrom)
        return pop

    # ── selection ────────────────────────────────────────────────────────
    def _tournament_select(self, pop, fitnesses):
        indices = self.rng.choice(len(pop), size=self.tournament_k, replace=False)
        best_idx = indices[np.argmax([fitnesses[i] for i in indices])]
        return pop[best_idx].copy()

    # ── crossover ────────────────────────────────────────────────────────
    def _crossover(self, p1, p2):
        if self.rng.random() < self.crossover_rate:
            # two-point crossover
            pts = sorted(self.rng.choice(self.n_flights, size=2, replace=False))
            c1, c2 = p1.copy(), p2.copy()
            c1[pts[0]:pts[1]] = p2[pts[0]:pts[1]]
            c2[pts[0]:pts[1]] = p1[pts[0]:pts[1]]
            return c1, c2
        return p1.copy(), p2.copy()

    # ── mutation ─────────────────────────────────────────────────────────
    def _mutate(self, chrom):
        for i in range(len(chrom)):
            if self.rng.random() < self.mutation_rate:
                chrom[i] = self.rng.randint(0, self.n_actions)
        return chrom

    # ── main GA loop ─────────────────────────────────────────────────────
    def run(self, verbose=True, callback=None):
        """
        Run GA optimisation.

        Parameters
        ----------
        verbose : bool
        callback : callable, optional
            Called as callback(gen, n_generations, gen_best_fit) after each generation.

        Returns
        -------
        best_chromosome, best_fitness, history (list of best fitness per gen)
        """
        pop = self._init_population()
        history = []
        best_overall = None
        best_fitness_overall = -1e9
        best_info = {}

        t0 = time.perf_counter()

        for gen in range(self.n_generations):
            # evaluate all
            fitnesses = []
            infos = []
            for chrom in pop:
                f, info = self._evaluate(chrom)
                fitnesses.append(f)
                infos.append(info)

            gen_best_idx = np.argmax(fitnesses)
            gen_best_fit = fitnesses[gen_best_idx]
            history.append(gen_best_fit)

            if gen_best_fit > best_fitness_overall:
                best_fitness_overall = gen_best_fit
                best_overall = pop[gen_best_idx].copy()
                best_info = infos[gen_best_idx]

            if callback is not None:
                callback(gen, self.n_generations, gen_best_fit)

            if verbose and (gen % 20 == 0 or gen == self.n_generations-1):
                avg_fit = np.mean(fitnesses)
                print(f"  [GA] Gen {gen:4d}/{self.n_generations}  "
                      f"best={gen_best_fit:+.2f}  avg={avg_fit:+.2f}  "
                      f"violations={infos[gen_best_idx].get('violations',0)}")

            # elitism
            elite_idx = np.argsort(fitnesses)[-self.elitism:]
            new_pop = [pop[i].copy() for i in elite_idx]

            # breed rest
            while len(new_pop) < self.pop_size:
                p1 = self._tournament_select(pop, fitnesses)
                p2 = self._tournament_select(pop, fitnesses)
                c1, c2 = self._crossover(p1, p2)
                c1 = self._mutate(c1)
                c2 = self._mutate(c2)
                new_pop.extend([c1, c2])

            pop = new_pop[:self.pop_size]

        elapsed = time.perf_counter() - t0

        if verbose:
            print(f"  [GA] Done in {elapsed:.2f}s  best_fitness={best_fitness_overall:+.2f}")

        return best_overall, best_fitness_overall, history, elapsed, best_info
