# /// script
# requires-python = ">=3.10"
# dependencies = ["gradio"]
# ///
"""Gradio front end for the map key cracker.

Recovers a Dofus Retro map's decryption key from its encrypted data alone, with no
trained statistics. Run it with uv and the dependencies resolve themselves :

    uv run scripts/cracker_app.py

Give it either a map id -- the encrypted data is then fetched from the public
bucket -- or paste the hex EncryptedMapData directly when no id is available.

The cryptanalysis between the BEGIN/END markers below is copied verbatim from
scripts/find_map_key.py, which is the reference implementation and carries the full
explanation of how and why it works. This file is deliberately self-contained -- no
project imports, sprite whitelists embedded -- so it can be run or deployed on its
own. After changing the reference, run scripts/sync_cracker_app.py to refresh the
copy; nothing outside the markers is touched.
"""

import base64
import json
import math
import urllib.error
import urllib.request
import zlib
from collections import Counter
from functools import cache
from urllib.parse import unquote

import gradio as gr

MAP_JSON_URL = "https://pub-0a42c3f1a95b4c198465b01a7deba67e.r2.dev/maps/{map_id}.json"
FETCH_TIMEOUT = 20
USER_AGENT = "Mozilla/5.0 (compatible; noxine-map-key-cracker)"
CSS = """
.gradio-container {
    overflow-y: auto !important;
    max-height: 100vh;
}
"""

# Sprite ids that have a json in resources/sprites/{g,o}, as zlib-compressed bitsets:
# bit n of the decompressed blob is set when id n exists. 624 ground ids (1..635) and
# 5078 object ids (1..10002). Embedded rather than globbed so this file stands alone;
# regenerate them if the extracted assets change.
GROUND_SPRITE_BITS = (
    "eNr7958w+I5DvP4fkPiJ4M/9X8cHAIzETU0="
)

OBJECT_SPRITE_BITS = (
    "eNr7938IgftQ+v33/98xJOtR1fz/B1QHov/CZP4jGEDw+f9PArZ9/41Fmz2U/o3mgD8keuU3nAV0"
    "ZP1fXMrmge2fD+HIgxyFRdH+/di0tmMEDdbwIg58hzi5/h+RMQQETAr1DH8YGYYdOAD020dgUFyF"
    "eJMdKPQB7ml8/oWEOnF2MGMIQez4a88wCkgD7ADty3Xy"
)


@cache
def load_sprite_ids(kind: str) -> frozenset[int]:
    """Decode one of the embedded bitsets. 'g' for ground, 'o' for objects."""
    blob = GROUND_SPRITE_BITS if kind == "g" else OBJECT_SPRITE_BITS
    raw = zlib.decompress(base64.b64decode(blob))
    return frozenset(
        i * 8 + bit
        for i, byte in enumerate(raw)
        for bit in range(8)
        if byte >> bit & 1
    )


# --- BEGIN COPIED FROM find_map_key.py (regenerate with sync_cracker_app.py) ---

ZKARRAY = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
ZKORD = [ord(c) for c in ZKARRAY]
ZKSET = set(ZKORD)
ZKIDX = {ord(c): i for i, c in enumerate(ZKARRAY)}

MAP_VIEWER_URL = "https://dofus-retro-maps.pages.dev/?map_id={map_id}&key={key}"

DEFAULT_MAP_WIDTH = 15  # matches src/Constants.js, for maps whose json omits it

MAX_KEYLEN = 512
MAX_SOLUTIONS = 20000  # sprite-valid combinations to collect before ranking them
MAX_REPORTED = 5
SPRITE_TOLERANCES = (0, 2, 8)  # unknown sprite ids to allow, tried in order
CELL = 10

# Which characters of a cell feed each sprite id.
GROUND_POS = (0, 2, 3)
OBJ1_POS = (0, 4, 5, 6)
OBJ2_POS = (0, 7, 8, 9)


# --------------------------------------------------------------------------- #
# cipher (mirrors the client's prepare_map_key / map_checksum / decypher)
# --------------------------------------------------------------------------- #

def prepare_key(key_hex: str) -> bytes:
    raw = "".join(chr(int(key_hex[i : i + 2], 16)) for i in range(0, len(key_hex), 2))
    return unquote(raw).encode("latin-1")


def map_checksum(prepared: bytes) -> int:
    return sum(b % 16 for b in prepared) % 16


def to_key_hex(prepared: bytes) -> str:
    """Inverse of prepare_key.

    unquote() only reacts to '%', so a literal '%' in the key is the one byte that
    has to be re-escaped -- as the three characters '%25', i.e. hex 25 32 35.
    """
    return "".join("253235" if b == 0x25 else f"{b:02x}" for b in prepared)


def decrypt(ct: bytes, keystream: bytes, offset: int = 0) -> str:
    n = len(keystream)
    return bytes(ct[i] ^ keystream[(i + offset) % n] for i in range(len(ct))).decode("latin-1")


def cell_sprite_ids(d):
    """(layerGroundNum, layerObject1Num, layerObject2Num) from 10 ZKARRAY indices."""
    return (
        ((d[0] & 24) << 6) + ((d[2] & 7) << 6) + d[3],
        ((d[0] & 4) << 11) + ((d[4] & 1) << 12) + (d[5] << 6) + d[6],
        ((d[0] & 2) << 12) + ((d[7] & 1) << 12) + (d[8] << 6) + d[9],
    )


# --------------------------------------------------------------------------- #
# stage 1 : key length, from ZKARRAY membership only
# --------------------------------------------------------------------------- #

def candidate_keylengths(ct: bytes, limit: int):
    """Yield every L admitting a legal keystream, smallest first.

    A too-short L forces one key index to explain characters encrypted under
    several different real key bytes, which leaves it with no candidate at all.
    """
    full = (1 << 256) - 1
    valid = [sum(1 << b for b in range(256) if (v ^ b) in ZKSET) for v in ct]
    n = len(ct)
    for L in range(1, min(limit, n // 4) + 1):
        for k in range(L):
            acc = full
            for i in range(k, n, L):
                acc &= valid[i]
                if not acc:
                    break
            if not acc:
                break
        else:
            yield L


# --------------------------------------------------------------------------- #
# stage 2 : key-byte relations from cell repetition
# --------------------------------------------------------------------------- #

def vote_relations(ct: bytes, L: int):
    """delta[a] = most likely ks[a] XOR ks[(a + 10) % L], plus per-relation confidence."""
    n_cells = len(ct) // CELL
    votes = [Counter() for _ in range(L)]
    for c in range(n_cells - 1):
        for j in range(CELL):
            i = c * CELL + j
            votes[i % L][ct[i] ^ ct[i + CELL]] += 1

    delta, confidence = [0] * L, [0.0] * L
    for a in range(L):
        if not votes[a]:
            continue
        value, count = votes[a].most_common(1)[0]
        delta[a] = value
        confidence[a] = count / sum(votes[a].values())
    return delta, votes, confidence


def cycles_of(L: int):
    """Partition key indices into the orbits of a -> (a + 10) % L."""
    seen, out = set(), []
    for start in range(math.gcd(L, CELL)):
        cycle, a = [], start
        while a not in seen:
            seen.add(a)
            cycle.append(a)
            a = (a + CELL) % L
        out.append(cycle)
    return out


def relation_variants(cycle, delta, votes, max_variants=24):
    """Yield plausible relation sets for one cycle, most likely first.

    Walking a -> a+10 around a cycle returns to its start only if the relations
    XOR to zero, so a non-zero residue proves at least one is wrong. This happens
    far more often when the key length is a multiple of 10 : then every relation
    draws its votes from a single cell position instead of all ten, so positions
    whose value genuinely varies between neighbours (groundLevel, movement) vote
    badly. Rather than trusting one repair, we offer every relation that could
    absorb the residue, ordered by how much voting support the correction has, and
    let the ZKARRAY filter downstream decide which actually works.
    """
    residue = 0
    for a in cycle:
        residue ^= delta[a]
    if residue == 0:
        yield delta, None
        return

    repairs = []
    for a in cycle:
        wanted = delta[a] ^ residue
        support = votes[a].get(wanted, 0)
        if support:
            repairs.append((support, a, wanted))
    repairs.sort(reverse=True)

    for _, a, wanted in repairs[:max_variants]:
        patched = list(delta)
        patched[a] = wanted
        yield patched, a


# Characters that are nothing but sprite-id bits, so a ZKARRAY index of 0 there
# means "no sprite on this layer" -- by far the commonest state of a cell.
SPRITE_ID_POS = frozenset({3, 5, 6, 8, 9})


def cycle_candidates(ct: bytes, L: int, cycle, delta, pairs):
    """Byte values for the cycle's first index that keep every covered position legal.

    Fixing one byte fixes the whole cycle through the relations, and ZKARRAY
    validity is per-position, so each cycle can be filtered independently.

    Candidates come back best-first under two format-derived preferences :

      - sprite-id characters should be 0, because most cells carry no object
      - the flag fields this cycle owns should agree between neighbouring cells,
        because terrain height, slope, rotation and walkability are all smooth

    The ordering carries real weight when the key length is a multiple of 10. Each
    cycle then keeps dozens of candidates and the product is far too large to
    enumerate, so the search must walk the plausible region first. It is also the
    only thing that can speak for a cycle sitting on cell position 1, which feeds no
    sprite id whatsoever -- there, smoothness of groundLevel is the entire signal.
    """
    covered = set(cycle)
    positions = [i for i in range(len(ct)) if i % L in covered]
    n_cells = len(ct) // CELL
    owned = sorted({i % CELL for i in positions} & set(FIELD_MASKS))

    scored = []
    for guess in range(256):
        value, assignment = guess, {}
        for a in cycle:
            assignment[a] = value
            value ^= delta[a]
        chars = [ct[i] ^ assignment[i % L] for i in positions]
        if not all(ch in ZKSET for ch in chars):
            continue

        bare = 0
        columns = {pos: [0] * n_cells for pos in owned}
        for i, ch in zip(positions, chars):
            pos = i % CELL
            if pos in SPRITE_ID_POS:
                bare += ZKIDX[ch] == 0
            elif pos in columns:
                cell = i // CELL
                if cell < n_cells:
                    columns[pos][cell] = ZKIDX[ch]
        scored.append(
            (
                movement_pathology(columns.get(2, [])),
                -bare,
                -field_agreement(columns, pairs),
                -field_neutrality(columns),
                assignment,
            )
        )

    scored.sort(key=lambda s: s[:4])
    return [s[-1] for s in scored]


# --------------------------------------------------------------------------- #
# stage 3 : combine cycles, pruning with the sprite whitelists
# --------------------------------------------------------------------------- #

# Cell positions that feed at least one bit of a sprite id. Position 1 is the sole
# exception : it holds layerGroundRot and groundLevel and nothing else, so no
# predicate in this script can say anything about it.
CONSTRAINED_POS = {0, 2, 3, 4, 5, 6, 7, 8, 9}


def cycle_positions(g: int, c: int) -> set[int]:
    return {j for j in range(CELL) if j % g == c}


def blind_cycles(g: int):
    """Cycles no predicate can say anything about, so enumerating them is pointless.

    A cycle covering even one constrained position is worth searching : it spans
    L/g key indices with ~26 samples each, so a mere 3-bit contribution (say
    position 2 feeding groundNum's low bits) is plenty to pin it down. Only a
    cycle stuck entirely on position 1 is hopeless -- which happens exactly when
    the key length is a multiple of 10.
    """
    return [c for c in range(g) if not (cycle_positions(g, c) & CONSTRAINED_POS)]


def search(ct, L, cycles, candidates, ground_ids, object_ids, tolerance=0, budget=40_000_000):
    """Assign cycles one at a time, checking each sprite id as soon as it is determined.

    Cycles are ordered so that a sprite group completes as early as possible :
    ground needs cell positions 0, 2 and 3, so once those cycles are assigned every
    remaining branch can be rejected on ground ids alone. Ordering by domain size
    instead would postpone every check to the last cycle and enumerate blindly.
    """
    n_cells = len(ct) // CELL
    g = len(cycles)
    cycle_of_pos = {j: j % g for j in range(CELL)}  # position j is driven by cycle j % g

    # Pin unresolvable cycles to a single value so they cannot blow up the search.
    blind = set(blind_cycles(g))
    candidates = [c[:1] if i in blind and len(c) > 1 else c for i, c in enumerate(candidates)]

    # A cycle made only of sprite-id characters gets its own strong signal: those
    # characters are 0 whenever the layer is empty, which is the common case. The
    # object checks prune almost nothing on their own (98.9% of ids below 4096
    # exist), so without this the search cannot get through a 10-cycle key at all.
    # cycle_candidates already sorted by that count, so keeping the leaders is enough.
    for i in range(g):
        if cycle_positions(g, i) <= SPRITE_ID_POS and len(candidates[i]) > 1:
            candidates[i] = candidates[i][:2]

    groups = (("ground", GROUND_POS, ground_ids), ("obj1", OBJ1_POS, object_ids),
              ("obj2", OBJ2_POS, object_ids))

    order, seen = [], set()
    for _, positions, _ in groups:
        for c in sorted({cycle_of_pos[j] for j in positions}, key=lambda x: len(candidates[x])):
            if c not in seen:
                seen.add(c)
                order.append(c)
    order.extend(sorted(set(range(g)) - seen, key=lambda x: len(candidates[x])))

    # A group can be tested at the first step by which all its cycles are assigned.
    checks, assigned = [], set()
    for step, c in enumerate(order):
        assigned.add(c)
        for name, positions, pool in groups:
            if {cycle_of_pos[j] for j in positions} <= assigned and not any(
                n == name for _, n, _, _ in checks
            ):
                checks.append((step, name, positions, pool))

    solutions = []
    spent = [0]

    def group_ok(ks, name, positions, pool):
        """Sprite ids must exist -- checked on every cell, active or not.

        Map.js only draws an active cell, so in principle an inactive cell's sprite id
        is meaningless. Gating this on `active` would be the semantically pure choice
        but a worse filter: measured over the trusted corpus, inactive cells carry a
        sprite only 0.3% of the time and *no* map's real key is rejected because of
        one, while a wrong key happily scatters impossible ids across them. So the
        strictness is free pruning. The soft scores do gate on `active`, because there
        the junk is noise rather than evidence.
        """
        spent[0] += n_cells
        unknown = 0
        for cell in range(n_cells):
            full = [0] * CELL
            for j in positions:
                i = cell * CELL + j
                idx = ZKIDX.get(ct[i] ^ ks[i % L])
                if idx is None:
                    return False
                full[j] = idx
            gid, o1, o2 = cell_sprite_ids(full)
            num = gid if name == "ground" else (o1 if name == "obj1" else o2)
            if num and num not in pool:
                unknown += 1
                if unknown > tolerance:
                    return False
        return True

    def recurse(step, ks):
        if len(solutions) >= MAX_SOLUTIONS or spent[0] >= budget:
            return
        if step == len(order):
            solutions.append(bytes(ks[k] for k in range(L)))
            return
        for assignment in candidates[order[step]]:
            nxt = {**ks, **assignment}
            if all(
                group_ok(nxt, name, positions, pool)
                for at, name, positions, pool in checks
                if at == step
            ):
                recurse(step + 1, nxt)

    recurse(0, {})
    return solutions, spent[0] >= budget


# The "soleil" that moves you to the next map. Cell position 7 carries the object
# transforms: layerObject1Rot = (d & 48) >> 4, layerObject1Flip = d & 8,
# layerObject2Flip = d & 4. Object 2 has no rotation, only a flip.
SOLEIL_SPRITES = frozenset({1029, 1030})


def transformed_soleils(plain: str) -> int:
    """Count drawn map-transition sprites that are rotated or mirrored.

    A soleil is essentially always placed upright: over the trusted corpus, 21879 of
    21936 such cells carry no transform (99.74%), and 87.3% of maps contain one. For
    contrast, objects in general are rotated 12.5% of the time and flipped 3.8-7.1%, so
    "these ids are never transformed" is a claim about the soleil specifically rather
    than about objects at large.

    Callers keep the candidates with the fewest rather than insisting on zero. Measured
    effect: it removes 20-70% of surviving candidates on multi-candidate maps, and it
    repairs cell position 7 -- the character holding layerObject1Rot and the flips --
    which fixed map 9690 outright.

    Known cost, deliberately accepted. 34 maps really do transform a soleil, and on 5 of
    them (39, 41, 32, 53, 251) a *wrong* key renders every soleil upright, so this
    discards their true key. The other 29 are unaffected, mostly because a key length
    coprime with 10 leaves only one candidate for the filter to choose between.

    The obvious repair -- demanding a soleil be present before judging it -- is worse:
    12.7% of maps genuinely have none, so requiring presence trades 5 broken maps for
    roughly a thousand. Hence the loophole stays: a candidate containing no soleil
    scores 0 for free, and 48-92% of candidates do exactly that.
    """
    count = 0
    for c in range(len(plain) // CELL):
        d = [ZKIDX[ord(ch)] for ch in plain[c * CELL : c * CELL + CELL]]
        if not d[0] & 32:  # inactive cells are never drawn
            continue
        _, obj1, obj2 = cell_sprite_ids(d)
        if obj1 in SOLEIL_SPRITES and d[7] & (48 | 8):
            count += 1
        if obj2 in SOLEIL_SPRITES and d[7] & 4:
            count += 1
    return count


def cell_geometry(width: int, n_cells: int):
    """(row, x) per cell for the isometric grid, mirroring Map.js forEachCell.

    Rows alternate between `width` and `width - 1` cells, and odd rows are shifted
    half a cell right. Doubling the horizontal step (x = 2*col + row%2) turns that
    into integers, so a cell's four diagonal neighbours are simply (row +- 1, x +- 1).
    """
    coords, row, col, per_row = [], 0, 0, width
    for _ in range(n_cells):
        coords.append((row, 2 * col + (row % 2)))
        col += 1
        if col >= per_row:
            col, row = 0, row + 1
            per_row = width if row % 2 == 0 else width - 1
    return coords


def border_flags(width: int, n_cells: int) -> list[bool]:
    """Which cells sit on the outermost row or column.

    Those are drawn as half cells in-game. They are usually decorated but rarely
    reachable: measured over the trusted corpus, 15.9% of border cells are clickable
    against 61.1% of interior ones.
    """
    layout, row, col, per = [], 0, 0, width
    for _ in range(n_cells):
        layout.append((row, col, per))
        col += 1
        if col >= per:
            col, row = 0, row + 1
            per = width if row % 2 == 0 else width - 1
    last = layout[-1][0]
    return [r == 0 or r == last or c == 0 or c == p - 1 for r, c, p in layout]


def score_border_clickable(plain: str, is_border: list[bool]) -> float:
    """Fraction of border cells that are clickable, smaller being better.

    Clickable is Map.js renderInteraction : `cell.active && cell.movement > 0`. Not a
    filter -- 70.7% of real maps have at least one clickable border cell, and a few
    have a fully reachable rim -- but a sharp discriminator, and the only score here
    that couples cell position 0 (active) to position 2 (movement). That coupling is
    what lets it catch an `active` layer the other scores cannot see: on map 9448 the
    true key puts 12.0% of the border in reach where a wrong one claims 88.0%.
    """
    hits = total = 0
    for c, border in enumerate(is_border):
        if not border:
            continue
        base = c * CELL
        total += 1
        active = ZKIDX[ord(plain[base])] & 32
        movement = (ZKIDX[ord(plain[base + 2])] & 56) >> 3
        hits += bool(active) and movement > 0
    return hits / max(total, 1)


def neighbour_pairs(coords):
    """Adjacent cell index pairs, from the doubled coordinates above."""
    index = {rc: i for i, rc in enumerate(coords)}
    pairs = []
    for i, (row, x) in enumerate(coords):
        for dx in (1, -1):
            j = index.get((row + 1, x + dx))
            if j is not None:
                pairs.append((i, j))
    return pairs


# The non-sprite fields, by the cell position that carries them and the mask that
# extracts them from a ZKARRAY index. These are precisely the bits no sprite id
# constrains, and every one of them is spatially smooth in a real map -- measured
# neighbour agreement on trusted maps: groundLevel 98.9-100%, layerGroundRot
# 97-100%, groundSlope 99-100%, lineOfSight 93-100%, movement 76-92%.
FIELD_MASKS = {
    0: (32, 1),          # active, lineOfSight
    1: (48, 15),         # layerGroundRot, groundLevel
    2: (56,),            # movement
    4: (60, 2),          # groundSlope, layerGroundFlip
    7: (48, 14),         # layerObject1Rot, the three flips
}

# Smoothness alone cannot fix a field that is *uniform* across the map: every
# constant value is equally smooth, so it picks the shape but not the offset. That
# is the normal case for groundLevel, which is flat on most maps. These are the
# neutral values to fall back on, taken from what the fields mean rather than from
# how often they occur -- groundLevel 7 is DEFAULT_GROUND_LEVEL in src/Map.js,
# groundSlope 1 is flat, rotations and flips are identity, lineOfSight is visible.
# Given as (mask, masked value when neutral).
FIELD_NEUTRAL = {
    0: ((1, 1),),                    # lineOfSight set
    1: ((48, 0), (15, 7)),           # no rotation, DEFAULT_GROUND_LEVEL
    4: ((60, 1 << 2), (2, 0)),       # groundSlope 1 (flat), not flipped
    7: ((48, 0), (14, 0)),           # no rotation, no flips
}


def field_agreement(
    chars_by_pos: dict[int, list[int]], pairs, active: list[bool] | None = None
) -> int:
    """How often neighbouring cells agree on the flag fields, summed over fields.

    Only meaningful because the fields are read off the ZKARRAY *index*, which is not
    a linear function of the ciphertext byte. Plain character equality would be
    invariant under a constant XOR and could not separate anything -- field equality
    can, which is what makes this usable at all.

    Pass `active` to compare only cells the client actually reads. It matters: nothing
    in Map.js looks at a field of an inactive cell, so those characters decode to
    junk -- 95.1% of inactive cells claim movement > 0 -- and 11.3% of all cells are
    inactive. Left in, they dilute every field with noise both keys share.
    """
    if active is not None:
        pairs = [(i, j) for i, j in pairs if active[i] and active[j]]
    total = 0
    for pos, masks in FIELD_MASKS.items():
        col = chars_by_pos.get(pos)
        if col is None:
            continue
        for mask in masks:
            total += sum((col[i] & mask) == (col[j] & mask) for i, j in pairs)
    return total


# movement is 3 bits but real maps only ever use two of the eight values in bulk:
# 0 (blocked) covers 37.1% of cells and 4 (walkable) 60.9%, everything else 2.0%.
# A candidate that uses *neither* has mistranslated the field rather than merely
# guessed a rare map, so this is applied as a floor, not as a preference. Maximising
# the rate would be wrong: on map 7 the true key scores 78.9% against 80.6% for a
# wrong one, whereas on map 1503 it is 99.8% against 0.0%.
MOVEMENT_MAIN = (0, 4)
MOVEMENT_FLOOR = 0.5


def movement_pathology(movement_column: list[int], active: list[bool] | None = None) -> int:
    """1 when almost no cell is plainly walkable or plainly blocked."""
    if active is not None:
        movement_column = [v for v, on in zip(movement_column, active) if on]
    if not movement_column:
        return 0
    main = sum(((v & 56) >> 3) in MOVEMENT_MAIN for v in movement_column)
    return int(main / len(movement_column) < MOVEMENT_FLOOR)


def field_neutrality(
    chars_by_pos: dict[int, list[int]], active: list[bool] | None = None
) -> int:
    """How many cells hold the neutral value of each flag field."""
    total = 0
    for pos, checks in FIELD_NEUTRAL.items():
        col = chars_by_pos.get(pos)
        if col is None:
            continue
        for mask, neutral in checks:
            total += sum(
                (v & mask) == neutral
                for i, v in enumerate(col)
                if active is None or active[i]
            )
    return total


def active_mask(plain: str) -> list[bool]:
    """Which cells the client renders at all -- bit 5 of the first character."""
    return [
        bool(ZKIDX[ord(plain[c * CELL])] & 32) for c in range(len(plain) // CELL)
    ]


def score_coherence(plain: str, pairs) -> tuple[int, float, int]:
    """(movement pathology, disagreement rate, -neutral count), smaller better.

    Every term looks at active cells only, because that is all the client reads.
    """
    n = len(plain) // CELL
    chars_by_pos = {
        pos: [ZKIDX[ord(plain[c * CELL + pos])] for c in range(n)] for pos in FIELD_MASKS
    }
    active = active_mask(plain)
    live_pairs = sum(1 for i, j in pairs if active[i] and active[j])
    checks = live_pairs * sum(len(v) for v in FIELD_MASKS.values())
    ragged = 1.0 - field_agreement(chars_by_pos, pairs, active) / max(checks, 1)
    return (
        movement_pathology(chars_by_pos.get(2, []), active),
        ragged,
        -field_neutrality(chars_by_pos, active),
    )


def score_plausibility(plain: str):
    """A sort key preferring the simplest map, smallest first.

    Within one cycle, candidates differ by a single constant XOR, so the
    plaintext's *difference* structure -- and hence the distinct-cell count -- is
    identical for all of them. Only scores that read absolute values separate
    them, and the three below all bottom out on the true key :

      - most cells with no object at all (real maps are mostly bare ground)
      - fewest distinct cells
      - fewest distinct sprite ids referenced

    These are generic statements about what a map looks like, not a per-position
    character frequency table trained on a corpus. Each alone leaves ties, which
    is why score_coherence is appended to this key at the call site.

    Sprite counts consider active cells only, matching Map.js -- an inactive cell's
    layerGroundNum / layerObject*Num are never drawn. The distinct-cell count stays
    over every cell, since it measures the plaintext's own redundancy rather than
    anything the client renders.
    """
    n = len(plain) // CELL
    bare = 0
    cells = set()
    ids = set()
    for c in range(n):
        chunk = plain[c * CELL : c * CELL + CELL]
        cells.add(chunk)
        d = [ZKIDX[ord(ch)] for ch in chunk]
        if not d[0] & 32:
            continue
        g, o1, o2 = cell_sprite_ids(d)
        ids.update(x for x in (g, o1, o2) if x)
        bare += not (o1 or o2)
    return -bare, len(cells), len(ids)


def ambiguity_note(L: int, candidates) -> str:
    """Explain why more than one key survived, in terms of the cycle structure."""
    g = math.gcd(L, CELL)
    if g == 1:
        return "gcd(keylen, 10) = 1 : one cycle covers every cell position"

    loose = [c for c in range(g) if len(candidates[c]) > 1]
    lines = [
        (
            f"gcd(keylen, 10) = {g} : the key splits into {g} cycles, cycle c being locked "
            f"to cell positions {{j : j % {g} == c}}"
        )
    ]
    if loose:
        lines.append(f"cycles still ambiguous after sprite pruning : {loose}")
    blind = [c for c in blind_cycles(g) if len(candidates[c]) > 1]
    if blind:
        lines.append(
            f"cycles {blind} sit only on cell position 1 (layerGroundRot + groundLevel), "
            "which feeds no sprite id, so one value was picked arbitrarily"
        )
    if g == CELL:
        lines.append(
            "with a key length that is a multiple of 10, expect cell positions 0, 1, 2, 4 "
            "and 7 to be wrong (they mix in flags no predicate sees) while 3, 5, 6, 8 and 9 "
            "-- the sprite ids -- are exact"
        )
    return "\n    ".join(lines)


# --- END COPIED FROM find_map_key.py ---


# How many keys the app is willing to show. Deliberately overridden *here*, outside the
# markers, rather than edited in the copied block above: anything inside those markers
# is rewritten by sync_cracker_app.py the next time the reference changes.
# One row of components is built per key, so this is not free -- each row costs four
# components whether or not it ends up visible.
MAX_REPORTED = 10


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

def crack(ct: bytes, width: int) -> tuple[list[str], int]:
    """Recover the key(s) for one ciphertext. Mirrors find_map_key's pipeline.

    Returns (keys, total found). The list is capped at MAX_REPORTED but the count is
    everything that passed, so the UI can say how many were found rather than how many
    it happens to be showing. Both are empty/zero when nothing satisfies the checks.
    """
    n_cells = len(ct) // CELL
    pairs = neighbour_pairs(cell_geometry(width, n_cells))
    is_border = border_flags(width, n_cells)
    ground_ids = load_sprite_ids("g")
    object_ids = load_sprite_ids("o")

    for L in candidate_keylengths(ct, MAX_KEYLEN):
        cycles = cycles_of(L)
        delta, votes, _ = vote_relations(ct, L)

        candidates, dead = [], False
        for cycle in cycles:
            cands = []
            for patched, _repair in relation_variants(cycle, delta, votes):
                cands = cycle_candidates(ct, L, cycle, patched, pairs)
                if cands:
                    break
            if not cands:
                dead = True
                break
            candidates.append(cands)
        if dead:
            continue

        # The sprite whitelist is only as complete as the extracted assets, so try
        # strict first and then allow a couple of unknown ids before giving up.
        solutions = []
        for tolerance in SPRITE_TOLERANCES:
            solutions, _exhausted = search(
                ct, L, cycles, candidates, ground_ids, object_ids, tolerance=tolerance
            )
            if solutions:
                break
        if not solutions:
            continue

        ranked = []
        for keystream in solutions:
            plain = decrypt(ct, keystream)
            sick, ragged, neg_neutral = score_coherence(plain, pairs)
            neg_bare, distinct, n_ids = score_plausibility(plain)
            ranked.append(
                (
                    (
                        transformed_soleils(plain),
                        sick,
                        neg_bare,
                        score_border_clickable(plain, is_border),
                        distinct,
                        n_ids,
                        ragged,
                        neg_neutral,
                    ),
                    keystream,
                    plain,
                )
            )
        ranked.sort(key=lambda r: r[0])

        # A map-transition sprite is never rotated or mirrored, so discard any candidate
        # that transforms more of them than the best one does. Keeping the minimum rather
        # than demanding zero spares the 0.39% of maps that really do rotate one, and
        # guarantees this can never empty the list.
        fewest = ranked[0][0][0]
        ranked = [r for r in ranked if r[0][0] == fewest]

        out = []
        for _score, keystream, plain in ranked[:MAX_REPORTED]:
            cs = map_checksum(keystream)
            key = bytes(keystream[(j - 2 * cs) % L] for j in range(L))
            key_hex = to_key_hex(key)

            # Round-trip through the client's own routine before trusting anything.
            pk = prepare_key(key_hex)
            assert map_checksum(pk) == cs, "checksum is not rotation invariant"
            assert decrypt(ct, pk, 2 * cs) == plain, "key hex does not reproduce the plaintext"

            out.append(key_hex)
        return out, len(ranked)

    return [], 0


# --------------------------------------------------------------------------- #
# gradio app
# --------------------------------------------------------------------------- #

def fetch_map(map_id: str) -> dict:
    """Pull one map json from the public bucket. Raises ValueError with a readable message.

    The User-Agent is not decoration: Cloudflare answers urllib's default
    "Python-urllib/3.x" with a 403, so the request has to look like a browser.
    """
    url = MAP_JSON_URL.format(map_id=map_id)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ValueError(f"No map {map_id} in the bucket (404 from {url})") from exc
        raise ValueError(f"Fetching map {map_id} failed: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise ValueError(f"Could not reach the bucket: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Map {map_id} did not return valid json") from exc


def parse_hex(encrypted: str) -> bytes:
    if len(encrypted) % 2:
        raise ValueError("Encrypted data must have an even number of hex characters")
    try:
        return bytes.fromhex(encrypted)
    except ValueError as exc:
        raise ValueError(f"Encrypted data is not valid hex: {exc}") from exc


def resolve_input(map_id: str, encrypted: str):
    """Turn the two UI fields into (ciphertext, width, viewer id, hex to show).

    A map id that fetches wins over whatever is in the box, so that populating the box
    from a fetch cannot leave stale data behind: change the id, crack again, and you
    get the new map rather than the previous one's bytes.

    Pasted data is the fallback, for maps the bucket does not serve. If an id is given
    and the fetch fails but the box has data, that data is used and the id is kept for
    the view links. With no map json there is no width either, so the standard 15 is
    assumed -- it only feeds the border-reachability score, and a wrong guess weakens
    that score rather than breaking the recovery.

    The fourth value is the hex to write back into the box, or None to leave it as is.
    """
    map_id = (map_id or "").strip()
    encrypted = "".join((encrypted or "").split())

    if map_id:
        try:
            m = fetch_map(map_id)
        except ValueError:
            if not encrypted:
                raise
            return parse_hex(encrypted), DEFAULT_MAP_WIDTH, map_id, None

        width = m.get("width") or DEFAULT_MAP_WIDTH
        hexdata = m.get("EncryptedMapData")
        if hexdata:
            return bytes.fromhex(hexdata), width, map_id, hexdata
        if encrypted:
            return parse_hex(encrypted), width, map_id, None
        raise ValueError(f"Map {map_id} has no EncryptedMapData")

    if not encrypted:
        raise ValueError("Give a map id or paste the encrypted map data")
    return parse_hex(encrypted), DEFAULT_MAP_WIDTH, None, None


def run(map_id: str, encrypted: str):
    """Gradio callback, a generator so the fetched data appears before the search.

    Yields a status line, the data box, and one row per key. It yields twice on a real
    run: once as soon as the ciphertext is in hand, so the hex shows up immediately,
    and again when the search finishes -- which on a key length that is a multiple of
    10 can be a minute or two later.

    The rows are built up front, since Gradio needs a fixed set of components, so every
    yield carries all MAX_REPORTED rows with the unused ones hidden.
    """
    def render(status, keys=(), viewer_id=None, fetched=None):
        # `gr.update()` with no arguments leaves the data box untouched, so a failed
        # run never wipes what the user pasted.
        updates = [status, gr.update(value=fetched) if fetched else gr.update()]
        for slot in range(MAX_REPORTED):
            if slot < len(keys):
                key = keys[slot]
                url = MAP_VIEWER_URL.format(map_id=viewer_id, key=key) if viewer_id else None
                updates += [
                    gr.update(value=key, visible=True),
                    gr.update(visible=bool(url), link=url or None),
                ]
            else:
                updates += [gr.update(value="", visible=False), gr.update(visible=False)]
        return updates

    try:
        ct, width, resolved_id, fetched = resolve_input(map_id, encrypted)
    except ValueError as exc:
        yield render(f"**{exc}**")
        return

    if len(ct) < 4 * CELL:
        yield render(
            f"**Only {len(ct)} bytes of data, far too little to work with.**",
            fetched=fetched,
        )
        return

    # First paint: show the data now, and clear any keys left over from a previous run
    # so nothing stale sits next to a fresh search.
    n_cells = len(ct) // CELL
    yield render(
        f"Got {len(ct)} bytes ({n_cells} cells). Searching for the key, "
        "which can take a minute or two...",
        fetched=fetched,
    )

    try:
        keys, total = crack(ct, width)
    except Exception as exc:  # noqa: BLE001 - surface anything unexpected in the UI
        yield render(f"**{type(exc).__name__}: {exc}**", fetched=fetched)
        return

    if not keys:
        yield render(
            "**No key found.** Nothing satisfied the structural checks.", fetched=fetched
        )
        return

    if total == 1:
        status = "Found 1 key."
    else:
        # `total` counts everything that passed, `keys` only what fits on screen. The
        # search itself stops collecting at MAX_SOLUTIONS, so at that ceiling the real
        # figure is a lower bound rather than an exact count.
        counted = f"at least {total}" if total >= MAX_SOLUTIONS else str(total)
        status = f"Found {counted} possible keys. "
        if total > len(keys):
            status += (
                f"They are ordered best first; showing the first {len(keys)}. "
                "Visualize them to pick."
            )
        else:
            status += "They are ordered best first; visualize them to pick."
    yield render(status, keys, resolved_id, fetched)


def lock_crack_button():
    return gr.update(value="Cracking...", interactive=False)


def unlock_crack_button():
    return gr.update(value="Crack", interactive=True)


def build_app():
    with gr.Blocks(title="Dofus Retro map key cracker", css=CSS) as app:
        gr.Markdown(
            "# Dofus Retro Maps Key Cracker\n"
            "Give a **map ID** (encrypted data is fetched for that map) OR "
            "paste the **encrypted map data** directly, it will crack the decryption key.\n\n"
            "_For difficult maps, it may take some time, but it will always "
            "finish and provide a list of possible keys._\n\n"
            "If you find this useful, star the [Github repository](https://github.com/astariul/dofus-retro-maps)"
        )
        with gr.Row():
            map_id = gr.Textbox(label="Map ID", placeholder="e.g. 4", scale=1)
            encrypted = gr.Textbox(
                label="Encrypted map data (hex)",
                placeholder="2c222900232c4931...",
                lines=3,
                scale=3,
            )
        crack_button = gr.Button("Crack", variant="primary")
        status = gr.Markdown()

        rows = []
        for slot in range(MAX_REPORTED):
            with gr.Row():
                key_box = gr.Textbox(
                    label=f"Key {slot + 1}",
                    lines=2,
                    interactive=False,
                    visible=False,
                    scale=4,
                )
                view = gr.Button(
                    "View it in Dofus Retro Maps",
                    link=None,
                    link_target="_blank",
                    visible=False,
                    scale=1,
                )
            rows += [key_box, view]

        # `encrypted` is both an input and an output: a fetched map writes its data back
        # into the box so you can see, copy or tweak what was actually cracked.
        outputs = [status, encrypted, *rows]

        # The button is locked by its own tiny event rather than inside run(), so it
        # greys out the instant you click instead of waiting on the map fetch. The
        # unlock is chained with .then(), which runs whether or not the search
        # succeeded, so a failure cannot leave the button stuck on "Cracking...".
        for trigger in (crack_button.click, encrypted.submit, map_id.submit):
            trigger(lock_crack_button, outputs=[crack_button]).then(
                run, inputs=[map_id, encrypted], outputs=outputs
            ).then(unlock_crack_button, outputs=[crack_button])
    return app


# Only for running on HF spaces
try:
    import spaces

    @spaces.GPU
    def fake_gpu_trigger():
        # This dummy function satisfies the Hugging Face startup validation check
        pass
except ModuleNotFoundError:
    pass


if __name__ == "__main__":
    build_app().launch()
