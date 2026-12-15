"""Fixed privileged teacher and closed-loop qualification."""

from collections import Counter
from pathlib import Path
import argparse
import sys

from model_a.__main__ import save_json
from model_a.environment import Start
from model_a.evaluation import evaluate, fixed_starts, gate
from model_a.recovery import teacher_action

from .sim import open_sim


def recovery_starts(catalog, split):
    routes = list(fixed_starts(catalog, split, "straights"))[::3]
    for start in routes:
        for offset, yaw in ((-.75, -8.), (.75, 8.), (-.75, 8.), (.75, -8.)):
            yield Start(start.route, offset, yaw)


class Teacher:
    def __init__(self, env):
        self.env = env

    def predict(self, obs, deterministic=True):
        return teacher_action(self.env), None


def verify(env, output):
    teacher = Teacher(env)
    reports = {
        "legacy_development": evaluate(env, teacher, fixed_starts(env.catalog, "dev", "straights"),
                                       output / "trace_teacher_dev.jsonl"),
        "stress_training_roads": evaluate(env, teacher, recovery_starts(env.catalog, "train"),
                                          output / "trace_teacher_stress.jsonl"),
    }
    stress = reports["stress_training_roads"]["rows"]
    sides = {side: dict(Counter(row["outcome"] for row in stress if row["offset_m"] * side > 0))
             for side in (-1, 1)}
    # Require success in every stress start before using this teacher for labels.
    qualified = (gate(reports["legacy_development"]["summary"], "straights")
                 and len(stress) == 32 and all(row["outcome"] == "goal" for row in stress))
    report = {"qualified": qualified, "stress_by_side": sides, **reports}
    save_json(output / "qualification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=28300)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with open_sim(args.output, port=args.port) as (env, _):
        result = verify(env, args.output)
    print({key: value["summary"] for key, value in result.items()
           if isinstance(value, dict) and "summary" in value}, flush=True)
    return 0 if result["qualified"] else 1


if __name__ == "__main__":
    sys.exit(main())
