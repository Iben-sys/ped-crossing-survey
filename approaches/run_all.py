"""Run the 29 illustrative models on random inputs and report which ones run.

Usage:  python run_all.py
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
folders = sorted(f for f in os.listdir(HERE)
                 if f[:2].isdigit() and os.path.isdir(os.path.join(HERE, f)))

failed = []
for f in folders:
    r = subprocess.run([sys.executable, "-W", "ignore",
                        os.path.join(HERE, f, "model.py")],
                       capture_output=True, text=True)
    if r.returncode == 0:
        print(r.stdout.strip().splitlines()[0])
    else:
        failed.append(f)
        print(f"{f} : FAILED\n{r.stderr.strip().splitlines()[-1]}")

print(f"\n{len(folders) - len(failed)} / {len(folders)} models run.")
sys.exit(1 if failed else 0)
