"""
paired_report.py — pair two eval arms BY SEED and report whether they differ.

FFA is chaotic (8 seats, ~20k ticks): raw win% over a few dozen games is mostly
noise, and every past false conclusion in this project came from reading it
anyway. The honest statistic is the PAIRED per-seed delta in rank-reward — same
seeds, same policy, one treatment changed — which is what this prints, alongside
a sign test and McNemar on outright wins.

Feed it the shard logs written by diagnostics/rl_ffa_eval.py (or anything that
prints a `JSON:` line carrying a per-game `games` list); shards of one arm are
concatenated, and only seeds present in BOTH arms are compared.

    venv\\Scripts\\python diagnostics\\paired_report.py \\
        A=logs/stars_ab/visible_*.log B=logs/stars_ab/gods_*.log
"""
import glob
import json
import math
import sys


def load_arm(patterns):
    """Shard logs -> {seed: game_row}, plus the arm's label from the JSON."""
    games, label = {}, None
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.startswith("JSON:"):
                        continue
                    d = json.loads(line[5:])
                    label = label or d.get("stars_mode") or d.get("ckpt")
                    for g in d.get("games", []):
                        games[int(g["seed"])] = g
    return games, label


def binom_two_sided(k, n):
    """Exact two-sided binomial p for k successes in n at p=0.5 (no scipy)."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def report(a_games, b_games, a_name, b_name):
    seeds = sorted(set(a_games) & set(b_games))
    if not seeds:
        sys.exit("no seeds present in BOTH arms — nothing to pair")
    n = len(seeds)
    da = [b_games[s]["reward"] - a_games[s]["reward"] for s in seeds]
    mean_d = sum(da) / n
    var = sum((d - mean_d) ** 2 for d in da) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n)

    def arm(games, key):
        return sum(games[s][key] for s in seeds) / n

    print(f"paired seeds: {n}  ({min(seeds)}..{max(seeds)})")
    for name, g in ((a_name, a_games), (b_name, b_games)):
        wins = sum(1 for s in seeds if g[s]["won"])
        top3 = sum(1 for s in seeds if g[s]["placement"] <= 3)
        print(f"  {name:>10}: wins {wins:2}/{n}  top3 {top3:2}  "
              f"avg place {arm(g, 'placement'):.2f}  "
              f"mean rank-reward {arm(g, 'reward'):+.1f}  "
              f"median cmds {sorted(g[s]['cmds'] for s in seeds)[n // 2]}")

    better = sum(1 for d in da if d > 1e-9)
    worse = sum(1 for d in da if d < -1e-9)
    same = n - better - worse
    print(f"\n  PAIRED DELTA ({b_name} - {a_name}): {mean_d:+.1f} +/- {se:.1f} "
          f"(1 SE) = {abs(mean_d)/se if se else float('inf'):.1f} SE")
    print(f"  sign test: better {better} / worse {worse} / same {same}  "
          f"p={binom_two_sided(better, better + worse):.3f}")

    # McNemar on outright 1sts (the headline number, and the noisiest)
    a_only = sum(1 for s in seeds if a_games[s]["won"] and not b_games[s]["won"])
    b_only = sum(1 for s in seeds if b_games[s]["won"] and not a_games[s]["won"])
    print(f"  McNemar on wins: {b_name}-only {b_only}, {a_name}-only {a_only}, "
          f"p={binom_two_sided(b_only, a_only + b_only):.3f}")
    caps = [s for s in seeds if a_games[s].get("capped") or b_games[s].get("capped")]
    if caps:
        print(f"  NOTE {len(caps)} seed(s) hit the tick cap without placing "
              f"(placement imputed by army size): {caps[:8]}")


def main():
    arms = {}
    for a in sys.argv[1:]:
        if "=" not in a:
            sys.exit(__doc__)
        k, v = a.split("=", 1)
        arms.setdefault(k, []).append(v)
    if len(arms) != 2:
        sys.exit("need exactly two arms, e.g. A=logs/x_*.log B=logs/y_*.log")
    (ka, pa), (kb, pb) = arms.items()
    ga, la = load_arm(pa)
    gb, lb = load_arm(pb)
    report(ga, gb, la or ka, lb or kb)


if __name__ == "__main__":
    main()
