"""Shared configuration, season rules, and constants for the survival simulation.

Gameplay tunables live in the :class:`SimParams` dataclass so that seasons can
modulate them per episode and experiments can vary them deterministically. The
module-level constants below are the dataclass defaults; nothing creates a global
RNG at import time -- entry points build the RNG from an explicit seed and pass it
down (see ``run_experiment.py`` and ``survival_trio_bez.py``).
"""

from dataclasses import dataclass, replace

import numpy as np

# ---------------------------------------------------------------------------
# Static board / render constants (not season-dependent)
# ---------------------------------------------------------------------------
BOARD = 100
INIT_BODY_SIZE = 4

# Genome / GA
GENOME_SIZE = 12
POP = 24
GENERATIONS = 20
TOURNAMENT_K = 4
ELITE = 2
MUT_SIGMA = 0.2
MUT_RATE = 0.5

# Gene indices (named for readability; world code reads these positions)
G_FOOD_PULL = 0
G_HUNGER_FOOD = 1
G_NEAR_AGGRO = 2
G_RANDOMNESS = 3
G_STAY_PENALTY = 4
G_FAR_AGGRO = 5
G_WALL_REPULSION = 6
G_MOUNTAIN_PULL = 7
G_RIVER_PULL = 8
G_OVERSIZE_AVERSION = 9
G_REPRO_EAGERNESS = 10
G_KIN_COHESION = 11

GENE_LABELS = [
    "food pull",
    "hunger food",
    "near aggression",
    "randomness",
    "obstacle penalty",
    "far aggression",
    "wall repulsion",
    "mountain pull",
    "river pull",
    "oversize aversion",
    "repro eagerness",
    "kin cohesion",
]

# Render timing
FRAME_INTERVAL = 50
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

CARDINALS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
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
    max_hunger: int = 40
    starve_period: int = 5
    food_target: int = 50
    spawn_tries: int = 3
    river_immunity: bool = True          # rivers stop hunger (summer dries them)

    stalemate_cap: int = 500

    # Biomes
    n_mountain_patches: int = 5
    n_river_patches: int = 4
    biome_patch_radius: tuple = (2, 4)

    # Oversize behaviour
    big_size_threshold: int = 25
    size_slowdown_step: int = 5
    oversize_combat_factor: float = 0.5
    mountain_combat_bonus: float = 1.0   # per-cell shelter bonus (winter raises it)

    wall_repulsion_range: int = 4

    # Fitness weights
    w_kill: float = 2.0
    w_food: float = 1.0
    w_size: float = 0.5
    w_surv: float = 1.0
    win_bonus: float = 200.0

    # Reproduction
    repro_allowed: bool = True
    repro_threshold: int = 18            # min blob size to split
    repro_gene_threshold: float = 0.0    # genome[G_REPRO_EAGERNESS] must exceed this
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
        return replace(
            base,
            food_target=int(base.food_target * 1.4),
            repro_allowed=True,
            repro_threshold=max(6, int(base.repro_threshold * 0.8)),
        )
    if season == SUMMER:
        return replace(
            base,
            food_target=int(base.food_target * 1.4),
            river_immunity=False,            # rivers dry up
        )
    if season == AUTUMN:
        return base                           # neutral baseline
    if season == WINTER:
        return replace(
            base,
            max_hunger=max(8, int(base.max_hunger * 0.5)),
            food_target=max(10, int(base.food_target * 0.6)),
            mountain_combat_bonus=2.0,        # mountains give shelter
            repro_allowed=False,              # die-off, no breeding
        )
    raise ValueError(f"unknown season {season!r}")
