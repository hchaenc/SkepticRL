"""Sample whole-device memory on the GPU host during a 3D.2.5 smoke study."""

import argparse
import json
import subprocess
from pathlib import Path
from time import sleep, time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="0", help="Physical nvidia-smi device index or UUID")
    args = parser.parse_args()
    sha = json.loads(args.launch.read_bytes())["sha256"]
    command = [
        "nvidia-smi",
        "--id=" + args.device,
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        with args.out.open("x") as log:
            while True:
                used = int(subprocess.check_output(command, text=True).strip())
                row = {"unix_seconds": time(), "memory_mib": used, "launch_sha256": sha}
                print(json.dumps(row), file=log, flush=True)
                sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
