"""
analyze_items.py — build a value model of starting items from logged games.

Reads logs/item_outcomes.jsonl (written by run_online_diag.py) and reports, per
item rarity / kind / kind+rarity, how the games we HELD that item turned out:
count, win-rate (rank 1), top-3 rate, avg rank, avg net chips. More games = the
estimates sharpen (item effects are small vs spawn/skill variance, so this needs
a few hundred games to separate the weaker item kinds).

    ./venv/bin/python diagnostics/analyze_items.py
"""
import json
import pathlib
import collections

DATA = pathlib.Path(__file__).resolve().parent.parent / "logs" / "item_outcomes.jsonl"


def main():
    games = []
    if DATA.exists():
        for line in DATA.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    games.append(json.loads(line))
                except Exception:
                    pass
    if not games:
        print(f"no data yet at {DATA}\n"
              "run the bot (diagnostics/run_online_diag.py) to collect games first")
        return

    n = len(games)
    ranked = [g for g in games if g.get("rank")]
    wins = sum(1 for g in ranked if g["rank"] == 1)
    avg_net = sum((g.get("net") or 0) for g in games) / n
    print(f"=== {n} games logged | win-rate {100*wins/max(1,len(ranked)):.0f}% | "
          f"avg net {avg_net:+.0f} ===\n")

    def report(title, keyfn):
        d = collections.defaultdict(list)  # key -> list[(rank, net)]
        for g in games:
            r, net = g.get("rank"), g.get("net") or 0
            for it in (g.get("items") or []):
                k = keyfn(it)
                if k is not None:
                    d[k].append((r, net))
        rows = []
        for k, outs in d.items():
            ranks = [r for r, _ in outs if r]
            nets = [nt for _, nt in outs]
            cnt = len(outs)
            winr = 100 * sum(1 for r in ranks if r == 1) / len(ranks) if ranks else 0
            top3 = 100 * sum(1 for r in ranks if r <= 3) / len(ranks) if ranks else 0
            avgrank = sum(ranks) / len(ranks) if ranks else 0
            avgnet = sum(nets) / len(nets) if nets else 0
            rows.append((avgnet, k, cnt, winr, top3, avgrank))
        rows.sort(reverse=True)  # best avg-net first
        print(f"--- by {title} (best net first) ---")
        print(f"  {'item':30} {'n':>4} {'win%':>5} {'top3%':>6} {'avgRank':>7} {'avgNet':>7}")
        for avgnet, k, cnt, winr, top3, avgrank in rows:
            print(f"  {str(k):30} {cnt:>4} {winr:>5.0f} {top3:>6.0f} {avgrank:>7.2f} {avgnet:>+7.0f}")
        print()

    report("RARITY", lambda it: it.get("rarity"))
    report("KIND", lambda it: it.get("kind"))
    report("KIND / RARITY", lambda it: f"{it.get('kind')}/{it.get('rarity')}"
           if it.get("kind") else None)


if __name__ == "__main__":
    main()
