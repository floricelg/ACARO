"""Generate all ACARO experimental figures and tables."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    for script in ("generate_figures.py", "generate_tables.py"):
        print(f"Running {script}...", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / script)],
            cwd=ROOT,
            check=True
        )

    print("All figures and tables generated successfully.")

if __name__ == "__main__":
    main()
