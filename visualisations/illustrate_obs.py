"""
Illustrate the pachinko-pybind 0.4.7 observation space.

Two parts to the obs space:
  1. env.map_info()  -> static terrain grid + geometry (call once after reset)
  2. env.get_state(p) -> per-tick, FOW-filtered snapshot for player p

This renders the terrain grid as ASCII and overlays the live entities from
get_state() so you can eyeball how the two line up. No matplotlib needed.
"""
import sys
import pachinko_pybind as p

TERRAIN_GLYPH = {0: ".", 1: "^", 2: "#", 3: "/"}  # Ground Hill Mountain Slope
TERRAIN_NAME = {0: "Ground", 1: "Hill", 2: "Mountain", 3: "Slope"}


def render(mi, st, cols=72):
    """ASCII map: terrain underlay + entity overlay, downsampled to `cols` wide."""
    gw, gh = mi["grid_width"], mi["grid_height"]
    cs = mi["cell_size"]
    terrain = mi["terrain"]

    # output canvas in character cells; pick row count to keep aspect ~square
    rows = max(1, int(cols * gh / gw / 2))  # /2: chars taller than wide
    canvas = [[" "] * cols for _ in range(rows)]

    def to_char(gx, gy):
        cx = min(cols - 1, gx * cols // gw)
        cy = min(rows - 1, gy * rows // gh)
        return cy, cx

    # terrain underlay (sample the grid cell at each char center)
    for cy in range(rows):
        for cx in range(cols):
            gx = cx * gw // cols
            gy = cy * gh // rows
            canvas[cy][cx] = TERRAIN_GLYPH.get(terrain[gy * gw + gx], "?")

    def world_to_char(x, y):
        gx = int(x / cs)
        gy = int(y / cs)
        return to_char(min(gx, gw - 1), min(gy, gh - 1))

    # overlay entities (later writes win, so order = z-order priority)
    def stamp(items, glyph):
        for it in items:
            cy, cx = world_to_char(it.x, it.y)
            canvas[cy][cx] = glyph

    stamp(st["resource_nodes"], "o")          # resource nodes
    stamp(st["visible_items"], "*")           # dropped items
    stamp(st["visible_stars"], "S")           # neutral stars
    stamp(st["enemy_buildings"], "E")
    stamp(st["enemy_units"], "e")
    stamp(st["my_buildings"], "B")            # my buildings
    stamp(st["my_units"], "u")                # my units

    return "\n".join("".join(r) for r in canvas), rows, cols


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    env = p.PachinkoEnv(num_games=1)
    env.reset(seed=seed, return_obs=False)
    mi = env.map_info()

    for _ in range(ticks):
        env.step_direct([], [])  # no commands; just advance the sim

    st = env.get_state(0)

    print(f"=== map_info() — static geometry (seed={seed}) ===")
    print(f"  world: {mi['world_width']}x{mi['world_height']}  "
          f"cell_size={mi['cell_size']}  grid={mi['grid_width']}x{mi['grid_height']}  "
          f"terrain cells={len(mi['terrain'])}")
    from collections import Counter
    c = Counter(mi["terrain"])
    tot = len(mi["terrain"])
    hist = "  ".join(f"{TERRAIN_NAME[k]}={v}({100*v/tot:.0f}%)" for k, v in sorted(c.items()))
    print(f"  terrain mix: {hist}")

    # 0.5.0 replaced the integer `result` key with game_over + winner_slot.
    outcome = "in progress" if not st.get("game_over") else f"winner=slot {st.get('winner_slot')}"
    print(f"\n=== get_state(0) — tick {st['tick']}, "
          f"resources={st['resources']}, {outcome} ===")
    for k in ["my_units", "my_buildings", "enemy_units", "enemy_buildings",
              "visible_stars", "resource_nodes", "visible_items"]:
        print(f"  {k:18} {len(st[k])}")

    art, rows, cols = render(mi, st)
    print(f"\n=== ASCII overlay  ({cols}x{rows} chars) ===")
    print("legend: . ground  ^ hill  # mountain  / slope   "
          "B/u my bldg/unit  E/e enemy  o node  S star  * item")
    print(art)


if __name__ == "__main__":
    main()
