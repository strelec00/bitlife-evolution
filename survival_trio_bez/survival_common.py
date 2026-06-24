"""Shared configuration, season rules, and constants for the survival simulation.

Gameplay tunables live in the :class:`SimParams` dataclass so that seasons can
modulate them per episode and experiments can vary them deterministically. The
module-level constants below are the dataclass defaults; nothing creates a global
RNG at import time -- entry points build the RNG from an explicit seed and pass it
down (see ``run_experiment.py`` and ``survival_trio_bez.py``).
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Static board / render constants (not season-dependent)
# ---------------------------------------------------------------------------
BOARD = 100
INIT_BODY_SIZE = 4

# Neural network architecture: 24 inputs -> 12 hidden1 (tanh) -> 8 hidden2 (tanh) -> 4 outputs
NN_INPUT   = 24   # 20 sensors + 4 one-hot last action
NN_HIDDEN  = 12   # first hidden layer
NN_HIDDEN2 = 8    # second hidden layer
NN_OUTPUT  = 4    # one score per CARDINAL (no stay)

# Genome / GA
# W1(12x24)+b1(12) + W2(8x12)+b2(8) + W3(4x8)+b3(4) = 288+12+96+8+32+4 = 440
GENOME_SIZE = (NN_HIDDEN * NN_INPUT + NN_HIDDEN
               + NN_HIDDEN2 * NN_HIDDEN + NN_HIDDEN2
               + NN_OUTPUT * NN_HIDDEN2 + NN_OUTPUT)
POP = 20
GENERATIONS = 100
SEASON_LENGTH = 25       # generations per season before cycling to the next
TOURNAMENT_K = 4
ELITE = 2
N_EVALS = 3          # matches per genome per generation; averaging reduces fitness noise
MUT_SIGMA = 0.15
MUT_RATE = 0.1

# Render timing
FRAME_INTERVAL = 10
STEPS_PER_FRAME = 10

TEAM_COLORS = [
    (1.0, 0.2, 0.2),   # red
    (1.0, 0.85, 0.1),  # yellow
    (0.7, 0.3, 1.0),   # purple
]
FOOD_COLOR = (0.2, 0.85, 0.2)
MOUNTAIN_COLOR = (0.55, 0.55, 0.58)
RIVER_COLOR = (0.35, 0.7, 0.95)
EMPTY_COLOR = (0.97, 0.97, 0.95)
LABELS = ["red", "yellow", "purple"]

CARDINALS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
CORNERS = [(2, 2), (2, BOARD - 5), (BOARD - 5, BOARD // 2 - 1)]

EMPTY_COLOR_ARR = np.array(EMPTY_COLOR)
FOOD_COLOR_ARR = np.array(FOOD_COLOR)
MOUNTAIN_COLOR_ARR = np.array(MOUNTAIN_COLOR)
RIVER_COLOR_ARR = np.array(RIVER_COLOR)
TEAM_COLOR_ARR = np.array(TEAM_COLORS)


# ---------------------------------------------------------------------------
# SimParams: per-episode gameplay tunables (season modulates these)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SimParams:
    board: int = BOARD
    init_body_size: int = INIT_BODY_SIZE

    # Hunger / food
    max_hunger: int = 120
    starve_period: int = 15
    food_target: int = 40
    spawn_tries: int = 6
    river_immunity: bool = False         # rivers no longer stop hunger
    food_respawn: bool = True            # food respawns each step up to food_target

    stalemate_cap: int = 1000

    # Biomes
    n_mountain_patches: int = 6
    n_river_patches: int = 4
    biome_patch_radius: tuple = (2, 4)

    # Oversize behaviour
    big_size_threshold: int = 25
    size_slowdown_step: int = 5
    oversize_combat_factor: float = 0.5
    mountain_combat_bonus: float = 10.0   # per-cell shelter bonus (winter raises it)

    # Fitness weights
    w_kill: float = 0
    w_food: float = 0.2
    w_size: float = 0
    w_surv: float = 1
    w_stagnation: float = 1.0
    win_bonus: float = 100
    win_speed_bonus: float = 0.0
    survive_bonus: float = 0

    # Stagnation penalty: hunger scales linearly with consecutive stationary steps
    stagnation_threshold: int = 3
    stagnation_hunger_penalty: float = 1.0

    # Reproduction
    repro_allowed: bool = True
    repro_threshold: int = 18            # min blob size to split
    max_blobs_per_team: int = 6



# ---------------------------------------------------------------------------
# Seasons: cycle across generations, modulating SimParams per episode
# ---------------------------------------------------------------------------
SPRING = "spring"
SUMMER = "summer"
AUTUMN = "autumn"
WINTER = "winter"
SEASONS = [SPRING, SUMMER, AUTUMN, WINTER]

# Light tint per season for the learning-curve background bands
SEASON_TINTS = {
    SPRING: (0.85, 0.97, 0.85),
    SUMMER: (1.0, 0.97, 0.80),
    AUTUMN: (0.97, 0.88, 0.78),
    WINTER: (0.85, 0.92, 1.0),
}


def season_for_generation(gen, season_length=1):
    """Return the season active at generation ``gen`` (cycles every ``season_length``)."""
    return SEASONS[(gen // max(1, season_length)) % len(SEASONS)]


def apply_season(base, season):
    """Return a season-adjusted copy of ``base`` :class:`SimParams`."""
    if season == SPRING:
        # Renewal: abundant food, easy breeding, slightly more forgiving starvation
        return replace(
            base,
            food_target=int(base.food_target * 1.3),
            starve_period=base.starve_period + 3,
            repro_allowed=True,
            repro_threshold=max(6, int(base.repro_threshold * 0.75)),
        )
    if season == SUMMER:
        # Hot and active: good food but heat punishes staying still
        return replace(
            base,
            food_target=int(base.food_target * 1.15),
            max_hunger=max(20, int(base.max_hunger * 0.85)),
            stagnation_hunger_penalty=base.stagnation_hunger_penalty * 1.4,
        )
    if season == AUTUMN:
        # Harvest: food slightly scarcer, conditions otherwise neutral
        return replace(
            base,
            food_target=max(10, int(base.food_target * 0.85)),
        )
    if season == WINTER:
        # Cold: scarce food, cold drains faster, mountains give shelter, no breeding
        return replace(
            base,
            food_target=max(10, int(base.food_target * 0.65)),
            max_hunger=max(10, int(base.max_hunger * 0.8)),
            starve_period=max(5, base.starve_period - 1),
            stagnation_hunger_penalty=base.stagnation_hunger_penalty * 1.2,
            mountain_combat_bonus=15.0,
            repro_allowed=False,
        )
    raise ValueError(f"unknown season {season!r}")


def next_run_dir(base: Path) -> Path:
    """Return the next available ``base/run_N`` directory (does not create it)."""
    base.mkdir(parents=True, exist_ok=True)
    existing = [
        int(p.name.split("_")[1])
        for p in base.iterdir()
        if p.is_dir() and p.name.startswith("run_") and p.name.split("_")[1].isdigit()
    ]
    return base / f"run_{max(existing, default=-1) + 1}"
