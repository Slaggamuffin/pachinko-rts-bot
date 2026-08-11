"""Deploy the RL champion online with self-throttle DISABLED, to test live
whether the policy ever bursts past the server's command budget.

rl_online.main() forces bot self-throttle ON, which pre-drops commands before
they reach the SDK — making the SDK's burst detector never fire. This launcher
sets bot.driver.rate_limit = False so the RAW policy command volume hits the SDK,
whose warnings (online.py: "... SILENTLY DROPS the excess ...") are the only
signal of bursting (the server never reports drops). Expected per the offline
probe (max 17 cmds/frame, ~0.4/window): ZERO burst warnings.

    PACHINKO_BOT_TOKEN=... venv/Scripts/python -m agents.rl_online_bursttest
"""
import os
import sys
import logging
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in (str(_ROOT), str(_ROOT / "agents")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("burst_test")

from rl_online import RLBot                       # noqa: E402
from pachinko_sdk import run_online               # noqa: E402

ORCH = os.environ.get("PACHINKO_ORCHESTRATOR",
                      "https://pachinko-rts.com/orchestrator")


def main() -> None:
    token = os.environ.get("PACHINKO_BOT_TOKEN")
    if not token:
        sys.exit("set PACHINKO_BOT_TOKEN")
    ckpt = os.environ.get("PACHINKO_RL_CKPT", "runs/ffa-ppo1/peak.pt")
    temp = float(os.environ.get("PACHINKO_RL_TEMP", "0.5"))
    device = os.environ.get("PACHINKO_RL_DEVICE", "cpu")

    bot = RLBot(ckpt, temp=temp, device=device)
    # THE POINT: expose raw command volume to the SDK burst detector.
    bot.driver.rate_limit = False
    log.warning("SELF-THROTTLE DISABLED (driver.rate_limit=False) -- raw policy "
                "commands go straight to the SDK; watching for burst warnings")
    log.info("deploying champion %s online at %s (T=%.2f, device=%s)",
             ckpt, ORCH, temp, device)
    run_online(bot, orchestrator_url=ORCH, bot_token=token)


if __name__ == "__main__":
    main()
