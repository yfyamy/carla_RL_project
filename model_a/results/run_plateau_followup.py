"""Finish the interrupted seed and score all three development winners."""

from pathlib import Path
import subprocess
import sys


RUNS = Path("model_a/runs")
COMMON = ["--quality", "Low", "--camera-period", "0", "--goal-m", "44"]


def run(mode, name, options):
    output = RUNS / name
    if (output / "summary.json").exists():
        return
    if output.exists():
        raise FileExistsError(f"Incomplete run already exists at {output}")
    print(f"Starting {name}", flush=True)
    subprocess.run([sys.executable, "-B", "-u", "-m", "model_a", mode,
                    str(output), *COMMON, *options], check=True)
    print(f"Finished {name}", flush=True)


def main():
    retry = "plateau_resume_s45_retry"
    run("train", retry, [
        "--resume", str(RUNS / "frozen_rgb_s45/best.zip"), "--seed", "45",
        "--port", "28340", "--steps", "253952", "--min-steps", "32768",
        "--eval-every", "8192", "--patience", "4", "--workers", "2",
        "--threads", "4", "--device", "cpu", "--train-goal-m", "8",
        "--train-centering-scale", "1",
    ])
    for seed in (43, 44, 45):
        training = retry if seed == 45 else f"plateau_resume_s{seed}"
        options = ["--resume", str(RUNS / training / "best.zip"), "--seed", str(seed),
                   "--split", "test", "--port", "28300"]
        run("evaluate", f"plateau_rgb_s{seed}", options)
        run("evaluate", f"plateau_fixed_s{seed}", [*options, "--fixed-image"])
    print("PLATEAU FOLLOWUP COMPLETE", flush=True)


if __name__ == "__main__":
    main()
