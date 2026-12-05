"""Print the best checkpoint and two rollout seeds for the report videos."""

import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
best = json.loads((run_dir / "best_checkpoint.json").read_text())
rollouts = json.loads(Path(best["metrics"]).read_text())["rollouts"]
by_reward = sorted(rollouts, key=lambda row: row["max_reward"])

# lowest reward seed, taken from the failures when any exist
failures = [row for row in by_reward if not row["is_success"]]
worst = failures[0] if failures else by_reward[0]

# highest reward successful seed, or the best attempt when nothing succeeded
others = [row for row in reversed(by_reward) if row["seed"] != worst["seed"]]
wins = [row for row in others if row["is_success"]]
good = wins[0] if wins else others[0]

print(best["checkpoint"], f"{good['seed']},{worst['seed']}")
