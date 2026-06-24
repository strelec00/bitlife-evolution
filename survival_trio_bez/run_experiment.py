"""Headless experiment runner for the survival simulation.

Trains the genetic algorithm without any matplotlib UI (fast, batchable) and
writes reproducible artifacts under ``outputs/run_<N>/`` where N is the next
available run number:

  * ``metrics.csv``   -- one row per generation (fitness, diversity,
                         avg blob count, win rate, season)
  * ``run_info.json`` -- seed, config, total wins, champion scores,
                         per-season aggregated stats
  * ``champions.json``-- champion genome per team

Example:
    python run_experiment.py --gens 20
"""

import argparse
from pathlib import Path

import numpy as np

from survival_common import GENERATIONS, POP, SEASON_LENGTH, SimParams, next_run_dir
from survival_training import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=None, help="RNG seed (random if omitted)")
    parser.add_argument("--gens", type=int, default=GENERATIONS, help="generations to train")
    parser.add_argument("--pop", type=int, default=POP, help="population size per team")
    parser.add_argument("--season-length", type=int, default=SEASON_LENGTH,
                        help="generations per season before it changes")
    parser.add_argument("--out", type=Path, default=None,
                        help="output dir (default: outputs/run_<N>)")
    args = parser.parse_args()

    seed_seq = np.random.SeedSequence(args.seed)
    rng = np.random.default_rng(seed_seq)
    seed = seed_seq.entropy
    print(f"[seed] {seed}")

    out_dir = args.out or next_run_dir(Path(__file__).with_name("outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run]  {out_dir.name}")

    trainer = Trainer(rng, SimParams(), season_length=args.season_length, pop=args.pop)
    trainer.run(args.gens)

    trainer.save_metrics(out_dir / "metrics.csv")
    trainer.save_run_info(out_dir / "run_info.json", seed=seed)
    trainer.save_champions(out_dir / "champions.json")
    print(f"done. artifacts in {out_dir}")


if __name__ == "__main__":
    main()
