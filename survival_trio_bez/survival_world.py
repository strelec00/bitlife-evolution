"""World rules for the three-team survival simulation.

A *team* (1..3) owns a genome; a *creature* is one blob of cells on the board.
Teams start with a single blob but reproduce into several, so ``World.creatures``
is a dynamic list and many blobs may share a ``team_id``. Same-team blobs are
friendly: they never attack each other, they avoid overlapping, and a kin-cohesion
gene pulls them together. All per-episode tunables come from a :class:`SimParams`.
"""

import json
from pathlib import Path

import numpy as np

from survival_common import (
    CARDINALS,
    CORNERS,
    NN_HIDDEN,
    NN_HIDDEN2,
    NN_INPUT,
    NN_OUTPUT,
)


class Creature:
    __slots__ = ("uid", "team_id", "cells", "hunger", "alive", "move_skip_counter", "stationary_steps", "steps_since_ate", "last_action")

    def __init__(self, team_id, cells, uid=-1):
        self.uid = uid
        self.team_id = team_id
        self.cells = set(cells)
        self.hunger = 0
        self.alive = True
        self.move_skip_counter = 0
        self.stationary_steps = 0
        self.steps_since_ate = 0
        self.last_action = -1   # -1 = no action yet; 0-3 = last CARDINALS index taken

    def centroid(self):
        n = len(self.cells)
        if n == 0:
            return 0.0, 0.0
        rs = 0
        cs = 0
        for r, c in self.cells:
            rs += r
            cs += c
        return rs / n, cs / n


def _make_body(rng_, corner, params):
    r0, c0 = corner
    body = set()
    while len(body) < params.init_body_size:
        body.add((r0 + int(rng_.integers(0, 3)), c0 + int(rng_.integers(0, 3))))
    return body


def _free_cell(rng_, occupied, board):
    for _ in range(60):
        p = (int(rng_.integers(0, board)), int(rng_.integers(0, board)))
        if p not in occupied:
            return p
    return None


def _spawn_biomes(rng_, params):
    """Spawn mountain and river patches, avoiding starting corners."""
    board = params.board
    forbidden = set()
    for (r0, c0) in CORNERS:
        for dr in range(params.init_body_size + 2):
            for dc in range(params.init_body_size + 2):
                forbidden.add((r0 + dr, c0 + dc))

    def _patch(center, radius, exclude):
        out = set()
        cr_, cc_ = center
        r2 = radius * radius
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if dr * dr + dc * dc <= r2:
                    nr, nc = cr_ + dr, cc_ + dc
                    if 0 <= nr < board and 0 <= nc < board and (nr, nc) not in exclude:
                        out.add((nr, nc))
        return out

    lo, hi = params.biome_patch_radius
    mountains = set()
    for _ in range(params.n_mountain_patches):
        cr_r = int(rng_.integers(6, board - 6))
        cr_c = int(rng_.integers(6, board - 6))
        rad = int(rng_.integers(lo, hi + 1))
        mountains |= _patch((cr_r, cr_c), rad, forbidden)
    rivers = set()
    for _ in range(params.n_river_patches):
        cr_r = int(rng_.integers(6, board - 6))
        cr_c = int(rng_.integers(6, board - 6))
        rad = int(rng_.integers(lo, hi + 1))
        rivers |= _patch((cr_r, cr_c), rad, forbidden | mountains)
    return mountains, rivers


_BIOMES_CACHE = Path(__file__).with_name("biomes.json")


def load_or_create_biomes(rng_, params, cache_path=None):
    """Load biomes from cache file if it exists; otherwise generate and save."""
    path = Path(cache_path) if cache_path is not None else _BIOMES_CACHE
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        mountains = set(tuple(c) for c in data["mountains"])
        rivers = set(tuple(c) for c in data["rivers"])
        all_cells = mountains | rivers
        if not any(r >= params.board or c >= params.board for r, c in all_cells):
            return mountains, rivers
        print(f"[biomes] cache board size mismatch, regenerating {path.name}")
    mountains, rivers = _spawn_biomes(rng_, params)
    path.write_text(
        json.dumps({"mountains": sorted(mountains), "rivers": sorted(rivers)}, indent=2),
        encoding="utf-8",
    )
    return mountains, rivers


def _nearest_to(centroid, targets):
    if not targets:
        return None, 10**9
    cr_r, cr_c = centroid
    best, best_d = None, 10**9
    for tc in targets:
        d = abs(tc[0] - cr_r) + abs(tc[1] - cr_c)
        if d < best_d:
            best_d, best = d, tc
    return best, best_d


def _nearest_body(centroid, bodies):
    """Return (target_cell, size, dist) for the nearest blob in ``bodies``."""
    best_t, best_s, best_d = None, 0, 10**9
    for b in bodies:
        if not b:
            continue
        et, ed = _nearest_to(centroid, b)
        if et is not None and ed < best_d:
            best_d, best_t, best_s = ed, et, len(b)
    return best_t, best_s, best_d


def _build_inputs(cr, food_cells, enemy_bodies, mountains, rivers, params):
    """Build the 19-element sensor vector fed into the creature's neural network.

    Index  Signal
    -----  ------
    0-1    Nearest food direction (row, col): -1/0/1 each
    2      Nearest food proximity: 1.0 = on top of it, 0.0 = far away
    3      Hunger level normalised 0-1
    4      Own size relative to oversize threshold
    5-6    Nearest enemy direction (row, col): -1/0/1 each
    7      Size ratio vs nearest enemy (own/enemy), capped at 3; >1 means larger
    8      Nearest enemy proximity: 1.0 = adjacent, 0.0 = far away
    9-10   Nearest mountain direction (row, col)
    11-12  Nearest river direction (row, col)
    13     Distance to TOP wall: 1.0 = at top edge, 0.0 = at bottom edge
    14     Distance to BOTTOM wall: 1.0 = at bottom edge, 0.0 = at top edge
    15     Distance to LEFT wall: 1.0 = at left edge, 0.0 = at right edge
    16     Distance to RIGHT wall: 1.0 = at right edge, 0.0 = at left edge
    17     Currently on river: 1.0 / 0.0
    18     Currently on mountain: 1.0 / 0.0
    19     Satiation: 1.0 = just ate, decays toward 0 over max_hunger steps
    20-23  Last action one-hot: [up, down, left, right]; all zeros on first step
    """
    centroid_r, centroid_c = cr.centroid()
    size_self = len(cr.cells)
    board = params.board
    inp = np.zeros(NN_INPUT)

    # Food direction + proximity (0-2)
    if food_cells:
        ft, fd = _nearest_to((centroid_r, centroid_c), food_cells)
        if ft is not None:
            inp[0] = float(np.sign(ft[0] - centroid_r))
            inp[1] = float(np.sign(ft[1] - centroid_c))
            inp[2] = 1.0 - fd / (board * 2.0)

    # Hunger & size (3-4)
    inp[3] = min(1.0, cr.hunger / max(1, params.max_hunger))
    inp[4] = size_self / max(1, params.big_size_threshold)

    # Nearest enemy: direction + size ratio + proximity (5-8)
    et, es, ed = _nearest_body((centroid_r, centroid_c), enemy_bodies)
    if et is not None:
        inp[5] = float(np.sign(et[0] - centroid_r))
        inp[6] = float(np.sign(et[1] - centroid_c))
        inp[7] = min(3.0, size_self / max(1, es))
        inp[8] = 1.0 - ed / (board * 2.0)

    # Nearest mountain direction (9-10)
    if mountains:
        mt, _ = _nearest_to((centroid_r, centroid_c), mountains)
        if mt is not None:
            inp[9]  = float(np.sign(mt[0] - centroid_r))
            inp[10] = float(np.sign(mt[1] - centroid_c))

    # Nearest river direction (11-12)
    if rivers:
        rt, _ = _nearest_to((centroid_r, centroid_c), rivers)
        if rt is not None:
            inp[11] = float(np.sign(rt[0] - centroid_r))
            inp[12] = float(np.sign(rt[1] - centroid_c))

    # Four directional wall distances (13-16): 1.0 = right against that wall
    bm1 = board - 1
    inp[13] = 1.0 - centroid_r / bm1   # top
    inp[14] = centroid_r / bm1          # bottom
    inp[15] = 1.0 - centroid_c / bm1   # left
    inp[16] = centroid_c / bm1          # right

    # Terrain flags (17-18)
    if rivers and any(c in rivers for c in cr.cells):
        inp[17] = 1.0
    if mountains and any(c in mountains for c in cr.cells):
        inp[18] = 1.0

    # Satiation (19): 1.0 right after eating, decays to 0 over max_hunger steps
    inp[19] = max(0.0, 1.0 - cr.steps_since_ate / max(1, params.max_hunger))

    # Last action one-hot (20-23): gives the network momentum / direction persistence
    if cr.last_action >= 0:
        inp[20 + cr.last_action] = 1.0

    return inp


def _nn_forward(genome, inputs):
    """Three-layer feedforward: inputs -> tanh hidden1 -> tanh hidden2 -> linear output."""
    s1 = NN_HIDDEN * NN_INPUT
    s2 = s1 + NN_HIDDEN
    s3 = s2 + NN_HIDDEN2 * NN_HIDDEN
    s4 = s3 + NN_HIDDEN2
    s5 = s4 + NN_OUTPUT * NN_HIDDEN2
    w1 = genome[:s1].reshape(NN_HIDDEN, NN_INPUT)
    b1 = genome[s1:s2]
    w2 = genome[s2:s3].reshape(NN_HIDDEN2, NN_HIDDEN)
    b2 = genome[s3:s4]
    w3 = genome[s4:s5].reshape(NN_OUTPUT, NN_HIDDEN2)
    b3 = genome[s5:]
    h1 = np.tanh(w1 @ inputs + b1)
    h2 = np.tanh(w2 @ h1 + b2)
    return w3 @ h2 + b3


def _decide_move(genome, cr, enemy_bodies, collision_cells,
                 food_cells, mountains, rivers, params, rng_):
    inputs = _build_inputs(cr, food_cells, enemy_bodies, mountains, rivers, params)
    scores = _nn_forward(genome, inputs) + rng_.random(NN_OUTPUT) * 1e-3
    board = params.board
    for idx in np.argsort(scores)[::-1]:
        action = int(idx)
        dr, dc = CARDINALS[action]
        new_cells = {(r + dr, c + dc) for (r, c) in cr.cells}
        if any(r < 0 or r >= board or c < 0 or c >= board for r, c in new_cells):
            continue
        if new_cells & collision_cells:
            continue
        cr.last_action = action
        return new_cells
    return set(cr.cells)  # all directions blocked; last_action unchanged


def _grow(cr, food_cells, occupied_by_others, rng_, board):
    cands = []
    for (r, c) in cr.cells:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < board and 0 <= nc < board and (nr, nc) not in cr.cells:
                cands.append((nr, nc))
    if not cands:
        return
    cands = [x for x in cands if x not in occupied_by_others and x not in food_cells]
    if not cands:
        return
    cr.cells.add(cands[int(rng_.integers(0, len(cands)))])


def _shrink(cr):
    if not cr.cells:
        cr.alive = False
        return
    cr_r, cr_c = cr.centroid()
    far = max(cr.cells, key=lambda x: (x[0] - cr_r) ** 2 + (x[1] - cr_c) ** 2)
    cr.cells.discard(far)
    if not cr.cells:
        cr.alive = False


def _effective_combat_size(cells, mountains, params):
    raw = len(cells)
    if raw == 0:
        return 0.0
    mountain_bonus = params.mountain_combat_bonus * sum(1 for c in cells if c in mountains)
    if raw > params.big_size_threshold:
        excess = raw - params.big_size_threshold
        size = params.big_size_threshold + excess * params.oversize_combat_factor
    else:
        size = raw
    return size + mountain_bonus


def _split_cells(cells):
    """Partition a blob's cells into two non-empty halves along its longer axis.

    Returns ``(half_a, half_b)`` or ``None`` if it cannot split cleanly.
    """
    if len(cells) < 2:
        return None
    pts = list(cells)
    rs = [p[0] for p in pts]
    cs = [p[1] for p in pts]
    spread_r = max(rs) - min(rs)
    spread_c = max(cs) - min(cs)
    axis = 0 if spread_r >= spread_c else 1
    coords = sorted(p[axis] for p in pts)
    median = coords[len(coords) // 2]
    a = {p for p in pts if p[axis] < median}
    b = {p for p in pts if p[axis] >= median}
    if not a or not b:
        # degenerate (all equal on axis) -> split by list halves
        half = len(pts) // 2
        a, b = set(pts[:half]), set(pts[half:])
    if not a or not b:
        return None
    return a, b


def _dilate8(grid):
    out = grid.copy()
    out[1:, :] |= grid[:-1, :]
    out[:-1, :] |= grid[1:, :]
    out[:, 1:] |= grid[:, :-1]
    out[:, :-1] |= grid[:, 1:]
    out[1:, 1:] |= grid[:-1, :-1]
    out[:-1, :-1] |= grid[1:, 1:]
    out[1:, :-1] |= grid[:-1, 1:]
    out[:-1, 1:] |= grid[1:, :-1]
    return out


class World:
    def __init__(self, genomes, rng_, params, biomes=None, corner_order=None):
        self.rng = rng_
        self.genomes = genomes
        self.params = params
        self._next_uid = 0
        if biomes is not None:
            self.mountains, self.rivers = biomes
        else:
            self.mountains, self.rivers = _spawn_biomes(rng_, params)
        self.creatures = []
        _corners = [CORNERS[j] for j in (corner_order if corner_order is not None else range(3))]
        for i in range(3):
            self.creatures.append(
                self._new_creature(i + 1, _make_body(rng_, _corners[i], params))
            )
        self.food_cells = set()
        self._fill_food()
        self.step_no = 0
        # Per-team aggregate stats (index = team_id - 1)
        self.food_eaten = [0, 0, 0]
        self.kills_dealt = [0.0, 0.0, 0.0]
        self.survival_steps = [0, 0, 0]
        self.stationary_steps_total = [0, 0, 0]
        self.done = False
        self.end_reason = None

    def _new_creature(self, team_id, cells):
        cr = Creature(team_id, cells, uid=self._next_uid)
        self._next_uid += 1
        return cr

    def alive_creatures(self):
        return [cr for cr in self.creatures if cr.alive and cr.cells]

    def team_blob_counts(self):
        counts = [0, 0, 0]
        for cr in self.creatures:
            if cr.alive and cr.cells:
                counts[cr.team_id - 1] += 1
        return counts

    def team_biomass(self):
        mass = [0, 0, 0]
        for cr in self.creatures:
            if cr.alive:
                mass[cr.team_id - 1] += len(cr.cells)
        return mass

    def alive_teams(self):
        return {cr.team_id for cr in self.creatures if cr.alive and cr.cells}

    def _fill_food(self):
        board = self.params.board
        occupied = set(self.food_cells)
        for cr in self.creatures:
            occupied |= cr.cells
        while len(self.food_cells) < self.params.food_target:
            f = _free_cell(self.rng, occupied, board)
            if not f:
                break
            self.food_cells.add(f)
            occupied.add(f)

    def _spawn_food(self):
        if not self.params.food_respawn:
            return
        board = self.params.board
        occupied = set(self.food_cells)
        for cr in self.alive_creatures():
            occupied |= cr.cells
        for _ in range(self.params.spawn_tries):
            if len(self.food_cells) >= self.params.food_target:
                break
            f = _free_cell(self.rng, occupied, board)
            if f:
                self.food_cells.add(f)
                occupied.add(f)

    def _move_phase(self):
        alive = self.alive_creatures()
        if not alive:
            return

        movers = []
        for cr in alive:
            size = len(cr.cells)
            period = 1
            if size > self.params.big_size_threshold:
                period = 1 + (size - self.params.big_size_threshold) // self.params.size_slowdown_step
            if cr.move_skip_counter < period - 1:
                cr.move_skip_counter += 1
            else:
                cr.move_skip_counter = 0
                movers.append(cr)

        if not movers:
            return

        snapshot = {cr.uid: frozenset(cr.cells) for cr in alive}
        team_by_uid = {cr.uid: cr.team_id for cr in alive}
        order = list(movers)
        self.rng.shuffle(order)

        plans = {}
        for cr in order:
            uid = cr.uid
            tid = cr.team_id
            enemy_bodies = [snapshot[u] for u in snapshot if team_by_uid[u] != tid]
            collision = set().union(*(snapshot[u] for u in snapshot if u != uid))
            plans[uid] = _decide_move(
                self.genomes[tid - 1], cr, enemy_bodies, collision,
                self.food_cells, self.mountains, self.rivers, self.params, self.rng,
            )

        # Resolve simultaneous claims: larger blobs win contested cells.
        cr_by_uid = {cr.uid: cr for cr in alive}
        non_mover_cells = set()
        for cr in alive:
            if cr.uid not in plans:
                non_mover_cells |= snapshot[cr.uid]
        claimed = set(non_mover_cells)

        size_order = sorted(plans.keys(), key=lambda u: -len(snapshot[u]))
        for uid in size_order:
            plan = plans[uid]
            if plan & claimed:
                plan = set(snapshot[uid])
            cr_by_uid[uid].cells = set(plan)
            claimed |= plan

        for uid, cr in cr_by_uid.items():
            if uid in plans:
                if frozenset(cr.cells) == snapshot[uid]:
                    cr.stationary_steps += 1
                    self.stationary_steps_total[cr.team_id - 1] += 1
                else:
                    cr.stationary_steps = 0

    def _eat_phase(self):
        alive = self.alive_creatures()
        for cr in alive:
            eaten = cr.cells & self.food_cells
            if not eaten:
                continue
            self.food_cells -= eaten
            cr.hunger = 0
            cr.steps_since_ate = 0
            self.food_eaten[cr.team_id - 1] += len(eaten)
            others_cells = set()
            for oc in alive:
                if oc is not cr:
                    others_cells |= oc.cells
            for _ in range(len(eaten)):
                _grow(cr, self.food_cells, others_cells | cr.cells, self.rng, self.params.board)

    def _combat_phase(self):
        alive = self.alive_creatures()
        if len(alive) < 2:
            return
        board = self.params.board

        bodies = {cr.uid: cr.cells for cr in alive}
        team_of = {cr.uid: cr.team_id for cr in alive}
        cr_by_uid = {cr.uid: cr for cr in alive}
        sizes = {uid: _effective_combat_size(b, self.mountains, self.params)
                 for uid, b in bodies.items()}

        grids = {}
        for uid, body in bodies.items():
            g = np.zeros((board, board), dtype=bool)
            for (r, c) in body:
                g[r, c] = True
            grids[uid] = g
        dilations = {uid: _dilate8(g) for uid, g in grids.items()}

        for victim_uid in list(bodies.keys()):
            larger = sorted(
                u for u in bodies
                if team_of[u] != team_of[victim_uid] and sizes[u] > sizes[victim_uid]
            )
            if not larger:
                continue
            v_grid = grids[victim_uid]
            attribution = np.full((board, board), -1, dtype=np.int16)
            death_mask = np.zeros((board, board), dtype=bool)
            for local_idx, atk_uid in enumerate(larger):
                contact = v_grid & dilations[atk_uid]
                new_kill = contact & (attribution == -1)
                attribution[new_kill] = local_idx
                death_mask |= contact

            if not death_mask.any():
                continue

            dead_rs, dead_cs = np.where(death_mask)
            lost_cells = set(zip(dead_rs.tolist(), dead_cs.tolist()))
            v_cr = cr_by_uid[victim_uid]
            v_cr.cells -= lost_cells
            if not v_cr.cells:
                v_cr.alive = False

            victim_size_factor = len(bodies[victim_uid]) / 10.0
            for local_idx, atk_uid in enumerate(larger):
                kill_count = int((attribution == local_idx).sum())
                if kill_count == 0:
                    continue
                self.kills_dealt[team_of[atk_uid] - 1] += kill_count * victim_size_factor
                a_cr = cr_by_uid[atk_uid]
                if not a_cr.alive:
                    continue
                occupied_others = set()
                for ocr in self.alive_creatures():
                    if ocr is not a_cr:
                        occupied_others |= ocr.cells
                for _ in range(kill_count):
                    _grow(a_cr, self.food_cells, occupied_others | a_cr.cells,
                          self.rng, board)

    def _reproduce_phase(self):
        if not self.params.repro_allowed:
            return
        counts = self.team_blob_counts()
        new_children = []
        for cr in self.alive_creatures():
            tid = cr.team_id
            if counts[tid - 1] >= self.params.max_blobs_per_team:
                continue
            if len(cr.cells) < self.params.repro_threshold:
                continue
            halves = _split_cells(cr.cells)
            if halves is None:
                continue
            keep, give = halves
            cr.cells = set(keep)
            cr.hunger = 0
            child = self._new_creature(tid, give)
            new_children.append(child)
            counts[tid - 1] += 1
        self.creatures.extend(new_children)

    def _hunger_phase(self):
        for cr in self.alive_creatures():
            on_river = (
                self.params.river_immunity
                and self.rivers
                and any(c in self.rivers for c in cr.cells)
            )
            if not on_river:
                cr.hunger += 1
            cr.steps_since_ate += 1
            if cr.stationary_steps > self.params.stagnation_threshold:
                excess = cr.stationary_steps - self.params.stagnation_threshold
                cr.hunger += int(self.params.stagnation_hunger_penalty * excess)
            if cr.hunger > self.params.max_hunger and \
                    (cr.hunger - self.params.max_hunger) % self.params.starve_period == 0:
                _shrink(cr)

    def step(self):
        if self.done:
            return
        self._spawn_food()
        self._move_phase()
        self._eat_phase()
        self._combat_phase()
        self._reproduce_phase()
        self._hunger_phase()

        biomass = self.team_biomass()
        alive_now = self.alive_teams()
        for t in range(3):
            if (t + 1) in alive_now:
                self.survival_steps[t] += 1

        self.step_no += 1
        n_alive_teams = len(alive_now)
        if n_alive_teams <= 1:
            self.done = True
            self.end_reason = "winner" if n_alive_teams == 1 else "wipeout"
        elif self.step_no >= self.params.stalemate_cap:
            self.done = True
            self.end_reason = "stalemate"

    def fitness(self):
        p = self.params
        biomass = self.team_biomass()
        survivors = self.alive_teams()
        winner_idx = None
        if self.end_reason == "winner" and len(survivors) == 1:
            winner_idx = next(iter(survivors)) - 1
        out = []
        for t in range(3):
            bonus = p.win_bonus if t == winner_idx else 0.0
            if t == winner_idx:
                bonus += p.win_speed_bonus * (p.stalemate_cap - self.step_no)
            bonus += p.survive_bonus if (t + 1) in survivors else 0.0
            out.append(
                p.w_kill * self.kills_dealt[t]
                + p.w_food * self.food_eaten[t]
                + p.w_size * biomass[t]
                + p.w_surv * self.survival_steps[t]
                - p.w_stagnation * self.stationary_steps_total[t]
                + bonus
            )
        return out
