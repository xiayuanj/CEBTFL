

import argparse
import datetime as _dt
import hashlib as _hash
import json as _json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from configs_CEBTFL import CONFIGS

RESULT_DIR = Path("configs_CEBTFL")
RESULT_DIR.mkdir(exist_ok=True)




def _hash_config(cfg: Dict[str, Any]) -> str:
    return _hash.md5(_json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]


def _build_cmd(cfg: Dict[str, Any]) -> List[str]:
    cmd = [sys.executable, "CEBTFL.py"]
    for k, v in cfg.items():
        if isinstance(v, bool):
            if v:
                cmd.append(f"--{k}")
        else:
            cmd.extend([f"--{k}", str(v)])
    # cmd.extend(["--evaluate", "--save_results", "--verbose"])
    return cmd


def _safe(name: str) -> str:
    return name.replace(" ", "_").replace("/", "-")

def run_single(name: str, cfg_dict: Dict[str, Any]):
    tag = _hash_config(cfg_dict)
    stem = _safe(name)
    json_path = RESULT_DIR / f"{stem}_{tag}.json"
    log_path = RESULT_DIR / f"{stem}_{tag}.log"

    if args.resume and json_path.exists():
        print(f"⏩  {json_path.name} exists — skipping")
        return

    cmd = _build_cmd(cfg_dict)
    print(f"🚀  {name}: {' '.join(shlex.quote(c) for c in cmd)}")

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace'
        )
    except UnicodeDecodeError:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors='replace'
        )

    with log_path.open("w", encoding="utf-8") as f:
        if proc.stdout is not None:
            f.write(proc.stdout)
        else:
            f.write("No stdout output\n")
        f.write("\n===== STDERR =====\n")
        if proc.stderr is not None:
            f.write(proc.stderr)
        else:
            f.write("No stderr output\n")

    if proc.returncode != 0:
        print(f"❌  {name} failed (exit {proc.returncode}); see {log_path.name}")
        return

    stdout_lines = proc.stdout.splitlines() if proc.stdout else []
    stderr_lines = proc.stderr.splitlines() if proc.stderr else []

    payload = {
        "config": cfg_dict,
        "stdout": stdout_lines,
        "stderr": stderr_lines,
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    json_path.write_text(_json.dumps(payload, indent=2), encoding="utf-8")
    print(f"✅  Saved → {json_path}\n")


def run_privacy_sweep(base_name: str, base_cfg: Dict[str, Any]):
    eps_list = base_cfg.pop("epsilon")
    for eps in eps_list:
        cfg = base_cfg.copy()
        cfg["epsilon"] = eps
        run_single(f"{base_name}_eps_{eps}", cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CEBTFL Batch Runner")
    parser.add_argument("experiment", nargs="?", help="name of a single experiment to run")
    parser.add_argument("--resume", action="store_true", help="skip finished runs")
    args = parser.parse_args()

    if args.experiment:
        if args.experiment not in CONFIGS:
            print(f"❌  Unknown experiment '{args.experiment}'. Available: {list(CONFIGS)}")
            sys.exit(1)
        cfg = CONFIGS[args.experiment].copy()
        if args.experiment == "privacy_comparison" and isinstance(cfg.get("epsilon"), list):
            run_privacy_sweep(args.experiment, cfg)
        else:
            run_single(args.experiment, cfg)
    else:
        for name, cfg in CONFIGS.items():
            cfg = cfg.copy()
            if name == "privacy_comparison" and isinstance(cfg.get("epsilon"), list):
                run_privacy_sweep(name, cfg)
            else:
                run_single(name, cfg)