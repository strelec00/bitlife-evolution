"""World rules for the three-team survival simulation.

A *team* (1..3) owns a genome; a *creature* is one blob of cells on the board.
Teams start with a single blob but reproduce into several, so ``World.creatures``
is a dynamic list and many blobs may share a ``team_id``. Same-team blobs are
friendly: they never attack each other, they avoid overlapping, and a kin-cohesion
gene pulls them together. All per-episode tunables come from a :class:`SimParams`.
"""

import numpy as np

from survival_common import (
    CARDINALS,
    CORNERS,
    G_FAR_AGGRO,
    G_FOOD_PULL,
    G_HUNGER_FOOD,
    G_KIN_COHESION,
    G_MOUNTAIN_PULL,
    G_NEAR_AGGRO,
    G_OVERSIZE_AVERSION,
    G_RANDOMNESS,
    G_REPRO_EAGERNESS,
    G_RIVER_PULL,
    G_STAY_PENALTY,
    G_WALL_REPULSION,
)


class Creature:
    __slots__ = ("uid", "team_id", "cells", "hunger", "alive", "move_skip_counter")

    def __init__(self, team_id, cells, uid=-1):
        self.uid = uid
        self.team_id = team_id
        self.cells = set(cells)
        self.hunger = 0
        self.alive = True
        self.move_skip_counter = 0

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


def _two_nearest_bodies(centroid, bodies):
    """Return up to two (target_cell, size) for the nearest blobs in ``bodies``."""
    out = []
    for b in bodies:
        if not b:
            continue
        et, ed = _nearest_to(centroid, b)
        out.append((ed, et, len(b)))
    out.sort(key=lambda x: x[0])
    return [(t, s) for _, t, s in out[:2]]


def _decide_move(genome, cr, enemy_bodies, mate_cells, collision_cells,
                 food_cells, mountains, rivers, params, rng_):
    centroid = cr.centroid()
    centroid_r, centroid_c = centroid
    size_self = len(cr.cells)
    board = params.board

    food_t, _ = _nearest_to(centroid, food_cells) if food_cells else (None, 0)
    enemies = _two_nearest_bodies(centroid, enemy_bodies)
    mtn_t, _ = _nearest_to(centroid, mountains) if mountains else (None, 0)
    riv_t, _ = _nearest_to(centroid, rivers) if rivers else (None, 0)
    mate_t, _ = _nearest_to(centroid, mate_cells) if mate_cells else (None, 0)

    pref_r = pref_c = 0.0

    if food_t is not None:
        hunger_factor = 1.0 + genome[G_HUNGER_FOOD] * (cr.hunger / params.max_hunger)
        oversize_factor = 1.0
        if size_self > params.big_size_threshold and genome[G_OVERSIZE_AVERSION] > 0:
            excess_norm = (size_self - params.big_size_threshold) / params.big_size_threshold
            oversize_factor = max(0.0, 1.0 - genome[G_OVERSIZE_AVERSION] * excess_norm)
        scale = genome[G_FOOD_PULL] * hunger_factor * oversize_factor
        pref_r += scale * np.sign(food_t[0] - centroid_r)
        pref_c += scale * np.sign(food_t[1] - centroid_c)

    if len(enemies) >= 1:
        et, esize = enemies[0]
        ratio = size_self / max(1, esize)
        strength = genome[G_NEAR_AGGRO] * (ratio - 1.0)
        pref_r += strength * np.sign(et[0] - centroid_r)
        pref_c += strength * np.sign(et[1] - centroid_c)

    if len(enemies) >= 2:
        et2, esize2 = enemies[1]
        ratio2 = size_self / max(1, esize2)
        strength2 = genome[G_FAR_AGGRO] * (ratio2 - 1.0)
        pref_r += strength2 * np.sign(et2[0] - centroid_r)
        pref_c += strength2 * np.sign(et2[1] - centroid_c)

    if mate_t is not None:
        pref_r += genome[G_KIN_COHESION] * np.sign(mate_t[0] - centroid_r)
        pref_c += genome[G_KIN_COHESION] * np.sign(mate_t[1] - centroid_c)

    if mtn_t is not None:
        pref_r += genome[G_MOUNTAIN_PULL] * np.sign(mtn_t[0] - centroid_r)
        pref_c += genome[G_MOUNTAIN_PULL] * np.sign(mtn_t[1] - centroid_c)

    if riv_t is not None:
        pref_r += genome[G_RIVER_PULL] * np.sign(riv_t[0] - centroid_r)
        pref_c += genome[G_RIVER_PULL] * np.sign(riv_t[1] - centroid_c)

    if genome[G_WALL_REPULSION] != 0.0:
        wr = params.wall_repulsion_range
        gw = genome[G_WALL_REPULSION]
        dist_top = centroid_r
        dist_bot = (board - 1) - centroid_r
        dist_lft = centroid_c
        dist_rgt = (board - 1) - centroid_c
        if dist_top < wr:
            pref_r += gw * (wr - dist_top)
        if dist_bot < wr:
            pref_r -= gw * (wr - dist_bot)
        if dist_lft < wr:
            pref_c += gw * (wr - dist_lft)
        if dist_rgt < wr:
            pref_c -= gw * (wr - dist_rgt)

    pref_r += genome[G_RANDOMNESS] * (rng_.random() - 0.5) * 2
    pref_c += genome[G_RANDOMNESS] * (rng_.random() - 0.5) * 2

    scored = []
    for dr, dc in CARDINALS:
        s = dr * pref_r + dc * pref_c
        if (dr, dc) == (0, 0):
            s -= genome[G_STAY_PENALTY]
        s += rng_.random() * 1e-3
        scored.append((s, dr, dc))
    scored.sort(reverse=True)

    for _, dr, dc in scored:
        new_cells = {(r + dr, c + dc) for (r, c) in cr.cells}
        if any(r < 0 or r >= board or c < 0 or c >= board for r, c in new_cells):
            continue
        if new_cells & collision_cells:
            continue
        return new_cells
    return set(cr.cells)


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
    def __init__(self, genomes, rng_, params):
        self.rng = rng_
        self.genomes = genomes
        self.params = params
        self._next_uid = 0
        self.mountains, self.rivers = _spawn_biomes(rng_, params)
        self.creatures = []
        for i in range(3):
            self.creatures.append(
                self._new_creature(i + 1, _make_body(rng_, CORNERS[i], params))
            )
        self.food_cells = set()
        self.step_no = 0
        # Per-team aggregate stats (index = team_id - 1)
        self.food_eaten = [0, 0, 0]
        self.kills_dealt = [0.0, 0.0, 0.0]
        self.max_size = [params.init_body_size] * 3
        self.survival_steps = [0, 0, 0]
        self.repro_events = [0, 0, 0]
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

    def _spawn_food(self):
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
            mate_cells = set()
            collision = set()
            for u in snapshot:
                if u == uid:
                    continue
                collision |= snapshot[u]
                if team_by_uid[u] == tid:
                    mate_cells |= snapshot[u]
            plans[uid] = _decide_move(
                self.genomes[tid - 1], cr, enemy_bodies, mate_cells, collision,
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

    def _eat_phase(self):
        alive = self.alive_creatures()
        for cr in alive:
            eaten = cr.cells & self.food_cells
            if not eaten:
                continue
            self.food_cells -= eaten
            cr.hunger = 0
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

            for local_idx, atk_uid in enumerate(larger):
                kill_count = int((attribution == local_idx).sum())
                if kill_count == 0:
                    continue
                self.kills_dealt[team_of[atk_uid] - 1] += kill_count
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
            if self.genomes[tid - 1][G_REPRO_EAGERNESS] <= self.params.repro_gene_threshold:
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
            self.repro_events[tid - 1] += 1
        self.creatures.extend(new_children)

    def _hunger_phase(self):
        for cr in self.alive_creatures():
            on_river = (
                self.params.river_immunity
                and self.rivers
                and any(c in self.rivers for c in cr.cells)
            )
            if on_river:
                continue
            cr.hunger += 1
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
                if biomass[t] > self.max_size[t]:
                    self.max_size[t] = biomass[t]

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
        winner_idx = None
        if self.end_reason == "winner":
            survivors = self.alive_teams()
            if len(survivors) == 1:
                winner_idx = next(iter(survivors)) - 1
        out = []
        for t in range(3):
            bonus = p.win_bonus if t == winner_idx else 0.0
            out.append(
                p.w_kill * self.kills_dealt[t]
                + p.w_food * self.food_eaten[t]
                + p.w_size * biomass[t]
                + p.w_surv * self.survival_steps[t]
                + bonus
            )
        return out
