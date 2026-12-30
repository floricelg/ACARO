from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

for script in (
    "generate_primary_figures.py",
    "generate_figures.py",
    "generate_tables.py",
):
    print(f"Running {script}...", flush=True)
    subprocess.run(
        [sys.executable, str(ROOT / script)],
        cwd=ROOT,
        check=True,
    )

print("All figures and tables generated successfully.")
