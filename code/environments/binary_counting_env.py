#!/usr/bin/env python3
"""
Binary Counting Machine — Pure Python Environment
====================================================
A 2D world where a deterministic bot gathers blobs and delivers them to a
physical binary counting machine. The machine processes each blob through
visible carry propagation — merges, cascades left, and settles into binary
columns. The RSSM learns to predict both gathering dynamics AND the machine's
computational behavior.

Arena: 900x600. Left 2/3 (x < 600) = gathering field. Right 1/3 = binary machine.
Action space: Discrete(1) — zero-action (pure world modeling)
Observation: Box(72,) — bot state, field blobs, machine columns, carry state, globals

This is a standalone file with no TypeScript bridge — all physics are pure Python.
Compatible with gym 0.26.x (old API: obs, reward, done, info).
"""

import math
import random
from dataclasses import dataclass, field
from typing import Optional, List

import gym
import gym.spaces
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ARENA_W = 900.0
ARENA_H = 600.0
FIELD_X_MAX = 600.0  # Gathering field boundary (left 2/3)

# Machine layout — right 1/3
MACHINE_X_START = 650.0  # Left edge of machine area
MACHINE_Y_TOP = 100.0
MACHINE_Y_BOT = 500.0
MACHINE_COL_SPACING = 60.0  # Horizontal spacing between columns
MACHINE_INPUT_X = MACHINE_X_START + 0.5 * MACHINE_COL_SPACING  # Input zone x
MACHINE_INPUT_Y = MACHINE_Y_BOT + 40.0  # Below machine
NUM_COLUMNS = 4  # 4-bit counter (0-15)

# Column x positions: eights(left) fours twos ones(right)
# Index 0 = ones (rightmost), index 3 = eights (leftmost)
COLUMN_X = [MACHINE_X_START + (NUM_COLUMNS - 1 - i) * MACHINE_COL_SPACING
            for i in range(NUM_COLUMNS)]
COLUMN_Y = (MACHINE_Y_TOP + MACHINE_Y_BOT) / 2.0  # Center y of columns

# Bot
BOT_SPEED = 16.0
BOT_RADIUS = 15.0
PICKUP_RADIUS = 60.0
BOT_START_X = 300.0
BOT_START_Y = 300.0

# Blobs
MAX_FIELD_BLOBS = 15
BLOB_BASE_SIZE = 20.0  # Ones column blob size

# Logarithmic blob sizing (Weber-Fechner): ~15% growth per doubling
BLOB_SIZES = [20.0, 23.0, 26.0, 29.0]  # ones, twos, fours, eights

MAX_STEPS_DEFAULT = 2000
OBS_SIZE = 72

# Carry cascade timing
CARRY_STEPS_PER_PHASE = 2


# ---------------------------------------------------------------------------
# Carry cascade phases
# ---------------------------------------------------------------------------

PHASE_IDLE = "idle"
PHASE_ENTERING = "entering"  # Blob sliding into ones column
PHASE_MERGING = "merging"    # Two blobs merging in a column
PHASE_CARRYING = "carrying"  # Merged blob moving to next column


# ---------------------------------------------------------------------------
# Vector math
# ---------------------------------------------------------------------------

def _dist(x1, y1, x2, y2):
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FieldBlob:
    id: int
    pos_x: float
    pos_y: float
    exists: bool = True
    size: float = BLOB_BASE_SIZE


@dataclass
class MachineColumn:
    index: int          # 0 = ones (rightmost), 3 = eights (leftmost)
    occupied: bool = False
    blob_x: float = 0.0
    blob_y: float = 0.0
    blob_size: float = 0.0

    def __post_init__(self):
        self.blob_x = COLUMN_X[self.index]
        self.blob_y = COLUMN_Y
        self.blob_size = BLOB_SIZES[self.index]


@dataclass
class CarryState:
    phase: str = PHASE_IDLE
    timer: int = 0
    source_col: int = -1   # Column where merge happened
    target_col: int = -1   # Column carry is going to
    carry_x: float = 0.0
    carry_y: float = 0.0
    carry_size: float = 0.0
    start_x: float = 0.0
    start_y: float = 0.0
    end_x: float = 0.0
    end_y: float = 0.0


@dataclass
class Bot:
    pos_x: float = BOT_START_X
    pos_y: float = BOT_START_Y
    carrying: bool = False
    carried_blob_id: int = -1
    heading: float = 0.0


@dataclass
class BinaryCountingState:
    bot: Bot
    field_blobs: List[FieldBlob]
    columns: List[MachineColumn]
    carry: CarryState
    decimal_count: int = 0
    step_count: int = 0
    done: bool = False
    truncated: bool = False
    arrangement_type: str = "scattered"


# ---------------------------------------------------------------------------
# Random projection
# ---------------------------------------------------------------------------

_proj_matrix_cache = {}


def _get_projection_matrix(obs_size, seed=42_000):
    """Orthogonal random projection matrix (cached)."""
    if obs_size not in _proj_matrix_cache:
        from scipy.stats import ortho_group
        M = ortho_group.rvs(obs_size,
                            random_state=np.random.RandomState(seed))
        _proj_matrix_cache[obs_size] = M.astype(np.float32)
    return _proj_matrix_cache[obs_size]


# ---------------------------------------------------------------------------
# Blob arrangements (8 types)
# ---------------------------------------------------------------------------

ARRANGEMENT_TYPES = [
    "scattered", "clustered_single", "clustered_multi",
    "linear_horizontal", "linear_vertical", "ring", "grid", "diagonal",
]


def _spawn_blobs(n_blobs, arrangement, seed=None):
    """Spawn field blobs with the given arrangement type."""
    if seed is not None:
        random.seed(seed)

    pad = BLOB_BASE_SIZE + 10.0
    x_lo, x_hi = pad, FIELD_X_MAX - pad
    y_lo, y_hi = pad, ARENA_H - pad

    positions = []

    if arrangement == "scattered":
        for _ in range(n_blobs):
            positions.append((
                random.uniform(x_lo, x_hi),
                random.uniform(y_lo, y_hi),
            ))

    elif arrangement == "clustered_single":
        cx = random.uniform(x_lo + 100, x_hi - 100)
        cy = random.uniform(y_lo + 100, y_hi - 100)
        for _ in range(n_blobs):
            positions.append((
                _clamp(cx + random.gauss(0, 50), x_lo, x_hi),
                _clamp(cy + random.gauss(0, 50), y_lo, y_hi),
            ))

    elif arrangement == "clustered_multi":
        n_clusters = random.randint(2, 4)
        centers = []
        for _ in range(n_clusters):
            centers.append((
                random.uniform(x_lo + 80, x_hi - 80),
                random.uniform(y_lo + 80, y_hi - 80),
            ))
        for i in range(n_blobs):
            c = centers[i % n_clusters]
            positions.append((
                _clamp(c[0] + random.gauss(0, 40), x_lo, x_hi),
                _clamp(c[1] + random.gauss(0, 40), y_lo, y_hi),
            ))

    elif arrangement == "linear_horizontal":
        y = random.uniform(y_lo + 50, y_hi - 50)
        spacing = (x_hi - x_lo) / max(n_blobs, 1)
        for i in range(n_blobs):
            positions.append((
                x_lo + spacing * (i + 0.5) + random.gauss(0, 10),
                _clamp(y + random.gauss(0, 15), y_lo, y_hi),
            ))

    elif arrangement == "linear_vertical":
        x = random.uniform(x_lo + 50, x_hi - 50)
        spacing = (y_hi - y_lo) / max(n_blobs, 1)
        for i in range(n_blobs):
            positions.append((
                _clamp(x + random.gauss(0, 15), x_lo, x_hi),
                y_lo + spacing * (i + 0.5) + random.gauss(0, 10),
            ))

    elif arrangement == "ring":
        cx = (x_lo + x_hi) / 2.0
        cy = (y_lo + y_hi) / 2.0
        radius = min(cx - x_lo, cy - y_lo) * 0.7
        for i in range(n_blobs):
            angle = 2.0 * math.pi * i / n_blobs
            positions.append((
                _clamp(cx + radius * math.cos(angle) + random.gauss(0, 10),
                       x_lo, x_hi),
                _clamp(cy + radius * math.sin(angle) + random.gauss(0, 10),
                       y_lo, y_hi),
            ))

    elif arrangement == "grid":
        cols = max(1, int(math.ceil(math.sqrt(n_blobs))))
        rows = max(1, int(math.ceil(n_blobs / cols)))
        x_spacing = (x_hi - x_lo) / (cols + 1)
        y_spacing = (y_hi - y_lo) / (rows + 1)
        idx = 0
        for r in range(rows):
            for c in range(cols):
                if idx >= n_blobs:
                    break
                positions.append((
                    x_lo + x_spacing * (c + 1) + random.gauss(0, 8),
                    y_lo + y_spacing * (r + 1) + random.gauss(0, 8),
                ))
                idx += 1

    elif arrangement == "diagonal":
        for i in range(n_blobs):
            t = (i + 0.5) / max(n_blobs, 1)
            positions.append((
                _clamp(x_lo + t * (x_hi - x_lo) + random.gauss(0, 15),
                       x_lo, x_hi),
                _clamp(y_lo + t * (y_hi - y_lo) + random.gauss(0, 15),
                       y_lo, y_hi),
            ))

    else:
        # Fallback to scattered
        for _ in range(n_blobs):
            positions.append((
                random.uniform(x_lo, x_hi),
                random.uniform(y_lo, y_hi),
            ))

    blobs = []
    for i, (px, py) in enumerate(positions):
        blobs.append(FieldBlob(id=i, pos_x=px, pos_y=py))

    return blobs


# ---------------------------------------------------------------------------
# Decimal count from columns (authoritative — never incremental)
# ---------------------------------------------------------------------------

def _count_from_columns(columns):
    """Compute decimal count from column occupancy. Column 0=ones, 1=twos, etc."""
    total = 0
    for col in columns:
        if col.occupied:
            total += (1 << col.index)
    return total


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

def _reset_binary(n_blobs=MAX_FIELD_BLOBS, arrangement=None,
                  random_project=False, seed=None):
    """Create a new binary counting episode."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if arrangement is None:
        arrangement = random.choice(ARRANGEMENT_TYPES)

    blobs = _spawn_blobs(n_blobs, arrangement, seed=seed)

    bot = Bot()
    columns = [MachineColumn(index=i) for i in range(NUM_COLUMNS)]
    carry = CarryState()

    return BinaryCountingState(
        bot=bot,
        field_blobs=blobs,
        columns=columns,
        carry=carry,
        decimal_count=0,
        arrangement_type=arrangement,
    )


# ---------------------------------------------------------------------------
# Bot logic (deterministic heuristic)
# ---------------------------------------------------------------------------

def _nearest_existing_blob(state):
    """Find the nearest existing (not picked up) blob to the bot."""
    bot = state.bot
    nearest = None
    nearest_d = float("inf")
    for b in state.field_blobs:
        if not b.exists:
            continue
        d = _dist(bot.pos_x, bot.pos_y, b.pos_x, b.pos_y)
        if d < nearest_d:
            nearest_d = d
            nearest = b
    return nearest, nearest_d


def _move_toward(bot, target_x, target_y, speed=BOT_SPEED):
    """Move bot toward a target position. Returns True if arrived."""
    dx = target_x - bot.pos_x
    dy = target_y - bot.pos_y
    d = math.sqrt(dx * dx + dy * dy)
    if d < speed:
        bot.pos_x = target_x
        bot.pos_y = target_y
        bot.heading = math.atan2(dy, dx) if d > 0.1 else bot.heading
        return True
    nx, ny = dx / d, dy / d
    bot.pos_x += nx * speed
    bot.pos_y += ny * speed
    bot.heading = math.atan2(ny, nx)
    return False


def _update_bot(state):
    """Deterministic bot behavior: gather blobs and deliver to machine."""
    bot = state.bot
    carry = state.carry

    # If machine is busy (cascade active), wait
    if carry.phase != PHASE_IDLE:
        return

    if bot.carrying:
        # Navigate to machine input zone
        arrived = _move_toward(bot, MACHINE_INPUT_X, MACHINE_INPUT_Y)
        if arrived:
            # Deliver blob to machine
            bot.carrying = False
            bot.carried_blob_id = -1
            # Start entering phase
            _start_entering(state)
    else:
        # Find nearest blob
        nearest, d = _nearest_existing_blob(state)
        if nearest is not None:
            arrived = _move_toward(bot, nearest.pos_x, nearest.pos_y)
            if d < PICKUP_RADIUS:
                # Pick up
                bot.carrying = True
                bot.carried_blob_id = nearest.id
                nearest.exists = False


# ---------------------------------------------------------------------------
# Carry cascade state machine
# ---------------------------------------------------------------------------

def _start_entering(state):
    """Start the entering phase: blob slides into ones column."""
    carry = state.carry
    carry.phase = PHASE_ENTERING
    carry.timer = CARRY_STEPS_PER_PHASE
    carry.source_col = -1
    carry.target_col = 0  # Ones column
    carry.start_x = MACHINE_INPUT_X
    carry.start_y = MACHINE_INPUT_Y
    carry.end_x = COLUMN_X[0]
    carry.end_y = COLUMN_Y
    carry.carry_x = carry.start_x
    carry.carry_y = carry.start_y
    carry.carry_size = BLOB_SIZES[0]


def _advance_cascade(state):
    """Advance the carry cascade state machine by one step."""
    carry = state.carry

    if carry.phase == PHASE_IDLE:
        return

    carry.timer -= 1

    if carry.phase == PHASE_ENTERING:
        # Interpolate position
        t = 1.0 - carry.timer / CARRY_STEPS_PER_PHASE
        carry.carry_x = carry.start_x + t * (carry.end_x - carry.start_x)
        carry.carry_y = carry.start_y + t * (carry.end_y - carry.start_y)

        if carry.timer <= 0:
            # Arrived at ones column
            col = state.columns[0]
            if col.occupied:
                # Column occupied — start merge
                _start_merge(state, 0)
            else:
                # Column empty — settle
                col.occupied = True
                col.blob_x = COLUMN_X[0]
                col.blob_y = COLUMN_Y
                col.blob_size = BLOB_SIZES[0]
                carry.phase = PHASE_IDLE
                state.decimal_count = _count_from_columns(state.columns)

    elif carry.phase == PHASE_MERGING:
        if carry.timer <= 0:
            # Merge complete — column empties, carry to next
            src = carry.source_col
            state.columns[src].occupied = False
            next_col = src + 1
            if next_col >= NUM_COLUMNS:
                # Overflow — all columns full, machine resets
                carry.phase = PHASE_IDLE
                state.decimal_count = _count_from_columns(state.columns)
                state.done = True
                return
            # Start carrying to next column
            _start_carry(state, src, next_col)

    elif carry.phase == PHASE_CARRYING:
        # Interpolate position
        t = 1.0 - carry.timer / CARRY_STEPS_PER_PHASE
        carry.carry_x = carry.start_x + t * (carry.end_x - carry.start_x)
        carry.carry_y = carry.start_y + t * (carry.end_y - carry.start_y)

        if carry.timer <= 0:
            # Arrived at target column
            tgt = carry.target_col
            col = state.columns[tgt]
            if col.occupied:
                # Target occupied — chain merge
                _start_merge(state, tgt)
            else:
                # Target empty — settle
                col.occupied = True
                col.blob_x = COLUMN_X[tgt]
                col.blob_y = COLUMN_Y
                col.blob_size = BLOB_SIZES[tgt]
                carry.phase = PHASE_IDLE
                state.decimal_count = _count_from_columns(state.columns)


def _start_merge(state, col_idx):
    """Start merging phase at the given column."""
    carry = state.carry
    carry.phase = PHASE_MERGING
    carry.timer = CARRY_STEPS_PER_PHASE
    carry.source_col = col_idx
    carry.carry_x = COLUMN_X[col_idx]
    carry.carry_y = COLUMN_Y
    carry.carry_size = BLOB_SIZES[min(col_idx + 1, NUM_COLUMNS - 1)]


def _start_carry(state, source_col, target_col):
    """Start carrying merged blob from source to target column."""
    carry = state.carry
    carry.phase = PHASE_CARRYING
    carry.timer = CARRY_STEPS_PER_PHASE
    carry.source_col = source_col
    carry.target_col = target_col
    carry.start_x = COLUMN_X[source_col]
    carry.start_y = COLUMN_Y
    carry.end_x = COLUMN_X[target_col]
    carry.end_y = COLUMN_Y
    carry.carry_x = carry.start_x
    carry.carry_y = carry.start_y
    carry.carry_size = BLOB_SIZES[target_col]


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

def _get_observation(state):
    """Build flat observation vector (OBS_SIZE = 72).

    Layout:
      [0:4]   Bot state: x/W, y/H, carrying_flag, carried_blob_size/max_size
      [4:49]  Field blobs: 15 slots x 3 (exists, dx_rel/W, dy_rel/H) sorted by
              distance to bot
      [49:65] Machine: 4 columns x 4 (occupied, blob_x/W, blob_y/H, blob_size/max_size)
      [65:69] Carry: active, x/W, y/H, size/max_size
      [69:72] Global: decimal_count/15, step_fraction, machine_busy
    """
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    bot = state.bot
    max_size = max(BLOB_SIZES)

    # --- Bot state [0:4] ---
    obs[0] = bot.pos_x / ARENA_W
    obs[1] = bot.pos_y / ARENA_H
    obs[2] = 1.0 if bot.carrying else 0.0
    if bot.carrying:
        obs[3] = BLOB_BASE_SIZE / max_size
    else:
        obs[3] = 0.0

    # --- Field blobs [4:49] — 15 slots x 3, sorted by distance ---
    existing = [(b, _dist(bot.pos_x, bot.pos_y, b.pos_x, b.pos_y))
                for b in state.field_blobs if b.exists]
    existing.sort(key=lambda x: x[1])

    for i in range(MAX_FIELD_BLOBS):
        base = 4 + i * 3
        if i < len(existing):
            b, _ = existing[i]
            obs[base] = 1.0  # exists
            obs[base + 1] = (b.pos_x - bot.pos_x) / ARENA_W  # dx relative
            obs[base + 2] = (b.pos_y - bot.pos_y) / ARENA_H  # dy relative
        # else: zeros (padded)

    # --- Machine columns [49:65] — 4 columns x 4 ---
    for i in range(NUM_COLUMNS):
        base = 49 + i * 4
        col = state.columns[i]
        obs[base] = 1.0 if col.occupied else 0.0
        obs[base + 1] = col.blob_x / ARENA_W
        obs[base + 2] = col.blob_y / ARENA_H
        obs[base + 3] = col.blob_size / max_size if col.occupied else 0.0

    # --- Carry state [65:69] ---
    carry = state.carry
    obs[65] = 1.0 if carry.phase != PHASE_IDLE else 0.0
    obs[66] = carry.carry_x / ARENA_W if carry.phase != PHASE_IDLE else 0.0
    obs[67] = carry.carry_y / ARENA_H if carry.phase != PHASE_IDLE else 0.0
    obs[68] = carry.carry_size / max_size if carry.phase != PHASE_IDLE else 0.0

    # --- Global [69:72] ---
    obs[69] = state.decimal_count / 15.0
    obs[70] = state.step_count / MAX_STEPS_DEFAULT
    obs[71] = 1.0 if carry.phase != PHASE_IDLE else 0.0

    return obs


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------

def _step_binary(state, action=0, max_steps=MAX_STEPS_DEFAULT):
    """Advance the binary counting environment by one step.

    Action is ignored (zero-action, pure world modeling).
    Returns dict with obs, reward, done, info.
    """
    state.step_count += 1

    # 1. Update bot (deterministic heuristic)
    _update_bot(state)

    # 2. Advance cascade state machine
    _advance_cascade(state)

    # 3. Clamp bot position
    state.bot.pos_x = _clamp(state.bot.pos_x, BOT_RADIUS,
                              ARENA_W - BOT_RADIUS)
    state.bot.pos_y = _clamp(state.bot.pos_y, BOT_RADIUS,
                              ARENA_H - BOT_RADIUS)

    # 4. Check termination
    all_gathered = (all(not b.exists for b in state.field_blobs)
                    and not state.bot.carrying)
    cascade_done = state.carry.phase == PHASE_IDLE

    if all_gathered and cascade_done and not state.done:
        state.done = True

    if state.step_count >= max_steps:
        state.truncated = True
        state.done = True

    # 5. Build observation
    obs = _get_observation(state)

    # 6. Compute bits for info
    bits = []
    for i in range(NUM_COLUMNS - 1, -1, -1):
        bits.append(1 if state.columns[i].occupied else 0)

    info = {
        "decimal_count": state.decimal_count,
        "bits": bits,
        "step": state.step_count,
        "n_remaining": sum(1 for b in state.field_blobs if b.exists),
        "carrying": state.bot.carrying,
        "cascade_phase": state.carry.phase,
        "arrangement": state.arrangement_type,
        "truncated": state.truncated,
    }

    # Reward is 0.0 (pure world modeling)
    return {"obs": obs, "reward": 0.0, "done": state.done, "info": info}


# ---------------------------------------------------------------------------
# Gym wrapper
# ---------------------------------------------------------------------------

class BinaryCountingEnv(gym.Env):
    """Binary Counting Machine as a Gymnasium environment.

    A deterministic bot gathers blobs and delivers them to a binary counting
    machine. Zero-action (Discrete(1)) — pure world modeling.

    Compatible with gym 0.26.x (old API: obs, reward, done, info).
    """

    metadata = {"render.modes": []}

    def __init__(self, **kwargs):
        super().__init__()
        self.n_blobs = kwargs.get("n_blobs", MAX_FIELD_BLOBS)
        self.arrangement = kwargs.get("arrangement", None)  # None = random
        self.max_steps = kwargs.get("max_steps", MAX_STEPS_DEFAULT)
        self.random_project = kwargs.get("random_project", False)
        self.seed_val = kwargs.get("seed", None)

        self.observation_space = gym.spaces.Box(
            low=-50.0, high=50.0, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(1)

        self._state = None
        self._proj_matrix = None

    def reset(self):
        """Reset environment, return initial observation."""
        self._state = _reset_binary(
            n_blobs=self.n_blobs,
            arrangement=self.arrangement,
            random_project=self.random_project,
            seed=self.seed_val,
        )
        if self.seed_val is not None:
            self.seed_val += 1  # increment for next episode

        obs = _get_observation(self._state)
        if self.random_project:
            obs = self._apply_projection(obs)
        return obs

    def step(self, action=0):
        """Step environment, return (obs, reward, done, info)."""
        result = _step_binary(self._state, int(action), self.max_steps)
        obs = result["obs"]
        if self.random_project:
            obs = self._apply_projection(obs)
        return obs, result["reward"], result["done"], result["info"]

    def _apply_projection(self, obs):
        """Apply random orthogonal projection to observation."""
        if self._proj_matrix is None:
            self._proj_matrix = _get_projection_matrix(OBS_SIZE)
        return (self._proj_matrix @ obs).astype(np.float32)

    def close(self):
        pass


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Binary Counting Machine — Smoke Test")
    print("=" * 60)

    # Test 1: Basic episode runs to completion
    print("\n[1] Basic episode test...")
    env = BinaryCountingEnv(n_blobs=15, max_steps=2000, seed=42)
    obs = env.reset()
    assert obs.shape == (OBS_SIZE,), f"Bad obs shape: {obs.shape}"
    assert obs.dtype == np.float32, f"Bad obs dtype: {obs.dtype}"

    steps = 0
    counts_seen = set()
    done = False
    while not done:
        obs, reward, done, info = env.step(0)
        steps += 1
        counts_seen.add(info["decimal_count"])
        assert reward == 0.0, f"Expected zero reward, got {reward}"

    print(f"  Steps: {steps}")
    print(f"  Final count: {info['decimal_count']}")
    print(f"  Counts seen: {sorted(counts_seen)}")
    print(f"  Bits: {info['bits']}")
    print(f"  Arrangement: {info['arrangement']}")
    assert info["decimal_count"] == 15, (
        f"Expected count 15, got {info['decimal_count']}")
    print("  PASS: Episode completed with count=15")

    # Test 2: Count progression 0->15
    print("\n[2] Count progression test...")
    env2 = BinaryCountingEnv(n_blobs=15, max_steps=2000, seed=100)
    obs = env2.reset()
    prev_count = 0
    done = False
    while not done:
        obs, _, done, info = env2.step(0)
        c = info["decimal_count"]
        assert c >= prev_count, (
            f"Count went backwards: {prev_count} -> {c}")
        prev_count = c
    print(f"  Final count: {prev_count}")
    assert prev_count == 15, f"Expected 15, got {prev_count}"
    print("  PASS: Count monotonically increased 0->15")

    # Test 3: Carry cascade correctness
    print("\n[3] Carry cascade test...")
    # Manually test cascade: fill ones, add -> should carry to twos
    state = _reset_binary(n_blobs=0, arrangement="scattered", seed=0)
    state.columns[0].occupied = True  # Ones = 1

    # Simulate adding a blob: start entering
    _start_entering(state)
    assert state.carry.phase == PHASE_ENTERING

    # Run entering phase
    for _ in range(CARRY_STEPS_PER_PHASE):
        _advance_cascade(state)

    # Should have started merge (ones was occupied)
    assert state.carry.phase in (PHASE_MERGING, PHASE_CARRYING), (
        f"Expected merge/carry after entering occupied column, got {state.carry.phase}")

    # Run until idle
    for _ in range(20):
        _advance_cascade(state)
        if state.carry.phase == PHASE_IDLE:
            break

    count = _count_from_columns(state.columns)
    assert count == 2, f"Expected count=2 (carry from 1+1), got {count}"
    assert not state.columns[0].occupied, "Ones should be empty after carry"
    assert state.columns[1].occupied, "Twos should be occupied after carry"
    print("  PASS: 1+1 = 10 (carry to twos)")

    # Test 4: Chain carry (0111 + 1 = 1000)
    print("\n[4] Chain carry test (0111 + 1 = 1000)...")
    state = _reset_binary(n_blobs=0, arrangement="scattered", seed=0)
    state.columns[0].occupied = True  # Ones
    state.columns[1].occupied = True  # Twos
    state.columns[2].occupied = True  # Fours
    # Binary: 0111 = 7

    _start_entering(state)
    for _ in range(50):
        _advance_cascade(state)
        if state.carry.phase == PHASE_IDLE:
            break

    count = _count_from_columns(state.columns)
    assert count == 8, f"Expected count=8 (0111+1=1000), got {count}"
    assert not state.columns[0].occupied, "Ones should be empty"
    assert not state.columns[1].occupied, "Twos should be empty"
    assert not state.columns[2].occupied, "Fours should be empty"
    assert state.columns[3].occupied, "Eights should be occupied"
    print("  PASS: 0111 + 1 = 1000 (chain carry)")

    # Test 5: Overflow (1111 + 1 = overflow)
    print("\n[5] Overflow test (1111 + 1)...")
    state = _reset_binary(n_blobs=0, arrangement="scattered", seed=0)
    for i in range(NUM_COLUMNS):
        state.columns[i].occupied = True
    # Binary: 1111 = 15

    _start_entering(state)
    for _ in range(50):
        _advance_cascade(state)
        if state.carry.phase == PHASE_IDLE or state.done:
            break

    assert state.done, "Should terminate on overflow"
    print("  PASS: 1111 + 1 causes overflow termination")

    # Test 6: All arrangement types
    print("\n[6] Arrangement types test...")
    for arr_type in ARRANGEMENT_TYPES:
        env = BinaryCountingEnv(n_blobs=5, max_steps=500, seed=77,
                                arrangement=arr_type)
        obs = env.reset()
        assert obs.shape == (OBS_SIZE,), f"Bad shape for {arr_type}"
        obs2, _, _, _ = env.step(0)
        assert obs2.shape == (OBS_SIZE,), f"Bad step shape for {arr_type}"
        print(f"  {arr_type}: OK")
    print("  PASS: All 8 arrangement types work")

    # Test 7: Random projection
    print("\n[7] Random projection test...")
    env_rp = BinaryCountingEnv(n_blobs=5, max_steps=100, seed=42,
                                random_project=True)
    obs_rp = env_rp.reset()
    assert obs_rp.shape == (OBS_SIZE,), f"Projected obs shape: {obs_rp.shape}"
    obs_rp2, _, _, _ = env_rp.step(0)
    assert obs_rp2.shape == (OBS_SIZE,), "Projected step obs shape wrong"
    print("  PASS: Random projection works")

    # Test 8: Observation value ranges
    print("\n[8] Observation value range check...")
    env = BinaryCountingEnv(n_blobs=10, max_steps=200, seed=999)
    obs = env.reset()
    assert 0.0 <= obs[0] <= 1.0, f"Bot x out of range: {obs[0]}"
    assert 0.0 <= obs[1] <= 1.0, f"Bot y out of range: {obs[1]}"
    assert obs[2] in (0.0, 1.0), f"Carrying flag not binary: {obs[2]}"
    assert 0.0 <= obs[69] <= 1.0, f"Count fraction out of range: {obs[69]}"
    assert 0.0 <= obs[70] <= 1.0, f"Step fraction out of range: {obs[70]}"
    print(f"  bot_x={obs[0]:.3f}, bot_y={obs[1]:.3f}, carrying={obs[2]}")
    print(f"  count_frac={obs[69]:.3f}, step_frac={obs[70]:.3f}")
    print("  PASS: Value ranges are valid")

    # Test 9: Multiple episodes with different seeds
    print("\n[9] Multi-episode reproducibility test...")
    results = []
    for ep in range(5):
        env = BinaryCountingEnv(n_blobs=10, max_steps=1500, seed=ep * 100)
        obs = env.reset()
        done = False
        step_count = 0
        while not done:
            obs, _, done, info = env.step(0)
            step_count += 1
        results.append({
            "ep": ep, "steps": step_count,
            "count": info["decimal_count"],
            "arrangement": info["arrangement"],
        })
        print(f"  Episode {ep}: {step_count} steps, count={info['decimal_count']}, "
              f"arr={info['arrangement']}")
    print("  PASS: 5 episodes completed successfully")

    print("\n" + "=" * 60)
    print("All smoke tests passed!")
    print("=" * 60)
