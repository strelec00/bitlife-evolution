"""Genetic training loop for the three-team survival simulation.

The trainer co-evolves three independent genome populations (one per team). Each
generation runs under a season (cycling spring->summer->autumn->winter) that
modulates the world via :func:`apply_season`, so the fitness landscape is
non-stationary and teams must keep adapting. Per-generation metrics (fitness,
genome diversity, average blob count, win rate, season) are accumulated for
export by the headless runner.
"""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from survival_common import (
    ELITE,
    GENOME_SIZE,
    LABELS,
    MUT_RATE,
    MUT_SIGMA,
    N_EVALS,
    NN_HIDDEN,
    NN_HIDDEN2,
    NN_INPUT,
    NN_OUTPUT,
    POP,
    SimParams,
    TOURNAMENT_K,
    apply_season,
    season_for_generation,
)
from survival_world import World, load_or_create_biomes


def random_genome(rng_):
    # Xavier uniform init per layer keeps activations from saturating at the start
    lim1 = np.sqrt(6.0 / (NN_INPUT + NN_HIDDEN))
    lim2 = np.sqrt(6.0 / (NN_HIDDEN + NN_HIDDEN2))
    lim3 = np.sqrt(6.0 / (NN_HIDDEN2 + NN_OUTPUT))
    w1 = rng_.uniform(-lim1, lim1, NN_HIDDEN * NN_INPUT)
    b1 = np.zeros(NN_HIDDEN)
    w2 = rng_.uniform(-lim2, lim2, NN_HIDDEN2 * NN_HIDDEN)
    b2 = np.zeros(NN_HIDDEN2)
    w3 = rng_.uniform(-lim3, lim3, NN_OUTPUT * NN_HIDDEN2)
    b3 = np.zeros(NN_OUTPUT)
    return np.concatenate([w1, b1, w2, b2, w3, b3])


def mutate(g, rng_):
    out = g.copy()
    mask = rng_.random(GENOME_SIZE) < MUT_RATE
    n = int(mask.sum())
    if n:
        out[mask] += rng_.normal(0.0, MUT_SIGMA, n)
    return np.clip(out, -2.0, 2.0)


def crossover(a, b, rng_):
    mask = rng_.random(GENOME_SIZE) < 0.5
    return np.where(mask, a, b)


def tournament(pop, scores, rng_):
    idx = rng_.choice(len(pop), TOURNAMENT_K, replace=False)
    return pop[max(idx, key=lambda i: scores[i])].copy()


def _genome_diversity(pop):
    """Mean pairwise Euclidean distance across a team's population genomes."""
    arr = np.asarray(pop, dtype=float)
    n = len(arr)
    if n < 2:
        return 0.0
    diff = arr[:, None, :] - arr[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    iu = np.triu_indices(n, k=1)
    return float(dist[iu].mean())


class Trainer:
    def __init__(self, rng_, params=None, season_length=1, pop=POP):
        self.rng = rng_
        self.base_params = params or SimParams()
        self.season_length = max(1, season_length)
        self.pop = pop
        self.pops = [[random_genome(rng_) for _ in range(pop)] for _ in range(3)]
        self.champions = [self.pops[t][0].copy() for t in range(3)]
        self.champ_score = [-np.inf] * 3
        self.gen = 0
        self.history_best = [[], [], []]
        self.history_mean = [[], [], []]
        self.history_season = []
        self.metrics = []
        self.total_wins = [0, 0, 0]
        self.demo_gen = 0
        self.best_genomes_saved = False
        self._last_scores = [np.zeros(pop) for _ in range(3)]
        self._biomes = load_or_create_biomes(rng_, self.base_params)
        self.world = World([c.copy() for c in self.champions], rng_,
                           self.episode_params(0), biomes=self._biomes,
                           corner_order=list(rng_.permutation(3)))

    def episode_params(self, gen):
        season = season_for_generation(gen, self.season_length)
        return apply_season(self.base_params, season)

    def current_season(self):
        return season_for_generation(self.gen, self.season_length)

    def start_demo(self):
        self.demo_gen = self.gen
        self.world = World([c.copy() for c in self.champions], self.rng,
                           self.episode_params(self.gen), biomes=self._biomes,
                           corner_order=list(self.rng.permutation(3)))

    def evaluate_and_breed(self):
        params = self.episode_params(self.gen)
        season = season_for_generation(self.gen, self.season_length)
        pop = self.pop
        scores = [np.zeros(pop) for _ in range(3)]
        wins = [0, 0, 0]
        blob_totals = [0, 0, 0]
        total_matches = pop * N_EVALS
        for _ in range(N_EVALS):
            idxs = [self.rng.permutation(pop) for _ in range(3)]
            for k in range(pop):
                triple = [self.pops[t][idxs[t][k]] for t in range(3)]
                corner_order = list(self.rng.permutation(3))
                w = World([g.copy() for g in triple], self.rng, params, biomes=self._biomes,
                          corner_order=corner_order)
                while not w.done:
                    w.step()
                fit = w.fitness()
                for t in range(3):
                    scores[t][idxs[t][k]] += fit[t]
                counts = w.team_blob_counts()
                for t in range(3):
                    blob_totals[t] += counts[t]
                if w.end_reason == "winner":
                    survivors = w.alive_teams()
                    if len(survivors) == 1:
                        wins[next(iter(survivors)) - 1] += 1
        for t in range(3):
            scores[t] /= N_EVALS

        row = {"generation": self.gen, "season": season}
        for t in range(3):
            self.history_best[t].append(float(scores[t].max()))
            self.history_mean[t].append(float(scores[t].mean()))
            self.total_wins[t] += wins[t]
            diversity = _genome_diversity(self.pops[t])
            row[f"{LABELS[t]}_best"] = round(float(scores[t].max()), 3)
            row[f"{LABELS[t]}_mean"] = round(float(scores[t].mean()), 3)
            row[f"{LABELS[t]}_diversity"] = round(diversity, 4)
            row[f"{LABELS[t]}_avg_blobs"] = round(blob_totals[t] / total_matches, 3)
            row[f"{LABELS[t]}_win_rate"] = round(wins[t] / total_matches, 3)
            best_idx = int(np.argmax(scores[t]))
            if scores[t][best_idx] > self.champ_score[t]:
                self.champ_score[t] = float(scores[t][best_idx])
                self.champions[t] = self.pops[t][best_idx].copy()
        self.history_season.append(season)
        self.metrics.append(row)

        print("gen {:3d} [{:6s}] | ".format(self.gen, season) + " | ".join(
            "{:6s} best={:7.1f} mean={:7.1f} blobs={:.1f}".format(
                LABELS[t], self.history_best[t][-1], self.history_mean[t][-1],
                blob_totals[t] / total_matches)
            for t in range(3)))

        for t in range(3):
            elite_idx = sorted(range(pop), key=lambda i: scores[t][i], reverse=True)[:ELITE]
            new_pop = [self.pops[t][i].copy() for i in elite_idx]
            while len(new_pop) < pop:
                a = tournament(self.pops[t], scores[t], self.rng)
                b = tournament(self.pops[t], scores[t], self.rng)
                child = mutate(crossover(a, b, self.rng), self.rng)
                new_pop.append(child)
            self.pops[t] = new_pop

        self._last_scores = scores
        self.gen += 1

    def run(self, generations):
        """Headless training: breed for ``generations`` generations."""
        while self.gen < generations:
            self.evaluate_and_breed()

    # -- output -----------------------------------------------------------
    def save_best_genomes(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "generation": self.gen,
            "teams": [
                {
                    "team": LABELS[t],
                    "best_score": self.champ_score[t],
                    "genome": self.champions[t].tolist(),
                }
                for t in range(3)
            ],
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.best_genomes_saved = True
        print(f"saved best genomes to {path}")
        return path

    def save_last_generation(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        champ_genomes = [self.champions[t].tolist() for t in range(3)]
        fields = ["team", "genome_index", "score", "is_champion"]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for t in range(3):
                sorted_idx = sorted(range(self.pop),
                                    key=lambda i: self._last_scores[t][i], reverse=True)
                for rank, i in enumerate(sorted_idx):
                    genome = self.pops[t][i]
                    row = {
                        "team": LABELS[t],
                        "genome_index": rank + 1,
                        "score": round(float(self._last_scores[t][i]), 3),
                        "is_champion": genome.tolist() == champ_genomes[t],
                    }
                    writer.writerow(row)
        print(f"saved last generation genomes to {path}")
        return path

    def save_metrics(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.metrics:
            return path
        fields = list(self.metrics[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.metrics)
        print(f"saved metrics to {path}")
        return path

    def save_summary(self, path, seed):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "generations": self.gen,
            "season_length": self.season_length,
            "total_wins": {LABELS[t]: self.total_wins[t] for t in range(3)},
            "final_champions": [
                {
                    "team": LABELS[t],
                    "best_score": self.champ_score[t],
                    "genome": self.champions[t].tolist(),
                }
                for t in range(3)
            ],
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"saved summary to {path}")
        return path
