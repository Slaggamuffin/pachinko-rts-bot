"""Summarize an online session log: matches, bets, settlements, warnings.
    ./venv/bin/python diagnostics/online_log_summary.py data/online_session1.log
"""
import re
import sys

raw = open(sys.argv[1], "rb").read()
text = raw.decode("utf-16", errors="ignore") if raw[:2] == b"\xff\xfe" \
    else raw.decode("utf-8", errors="ignore")
# PowerShell wrapped lines at console width; rejoin: a real record starts with
# a timestamp, '[simple_ai]', 'python.exe' noise, or PS error decoration.
text = re.sub(r"[ \t]*\r?\n(?!(?:\d{4}-\d{2}-\d{2}|\[simple_ai\]|python\.exe|At line|\+ |    \+ ))", "", text)

keep = re.compile(
    r"matched into|joined match|game started|game over|match settled|"
    r"bet action|BetDecision|pre-game fold|mulligan|bankroll|WARNING|ERROR|"
    r"disconnect|rate.?limit|placement|rank", re.I)
skip = re.compile(r"NativeCommandError|CategoryInfo|FullyQualifiedErrorId|At line|^\+")
for line in text.splitlines():
    line = line.strip()
    if not line or skip.search(line):
        continue
    if keep.search(line):
        # drop the giant map_info dump if present on the line
        if "map_info" in line and len(line) > 300:
            line = line[:200] + " ...[map_info truncated]"
        print(line[:500])
