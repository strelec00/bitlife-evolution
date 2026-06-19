"""Headless experiment runner for the survival simulation.

Trains the genetic algorithm without any matplotlib UI (fast, batchable) and
writes reproducible artifacts under ``outputs/run_<seed>/``:

  * ``best_genomes.json`` -- champion genome per team
  * ``metrics.csv``       -- one row per generation (fitness, diversity,
                             avg blob count, win rate, season)
  * ``summary.json``      -- seed, config, total wins, final champions

Example:
    python run_experiment.py --seed 42 --gens 20
"""

import argparse
from pathlib import Path

import numpy as np

from survival_common import GENERATIONS, POP, SEASON_LENGTH, SimParams
from survival_training import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="RNG seed (reproducible)")
    parser.add_argument("--gens", type=int, default=GENERATIONS, help="generations to train")
    parser.add_argument("--pop", type=int, default=POP, help="population size per team")
    parser.add_argument("--season-length", type=int, default=SEASON_LENGTH,
                        help="generations per season before it changes")
    parser.add_argument("--out", type=Path, default=None,
                        help="output dir (default: outputs/run_<seed>)")
    args = parser.parse_args()

    seed_seq = np.random.SeedSequence(args.seed)
    rng = np.random.default_rng(seed_seq)
    print(f"[seed] {args.seed} (entropy {seed_seq.entropy})")

    out_dir = args.out or (Path(__file__).with_name("outputs") / f"run_{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(rng, SimParams(), season_length=args.season_length, pop=args.pop)
    trainer.run(args.gens)

    trainer.save_best_genomes(out_dir / "best_genomes.json")
    trainer.save_metrics(out_dir / "metrics.csv")
    trainer.save_summary(out_dir / "summary.json", seed=args.seed)
    trainer.save_last_generation(out_dir / "last_generation.csv")
    print(f"done. artifacts in {out_dir}")


if __name__ == "__main__":
    main()
