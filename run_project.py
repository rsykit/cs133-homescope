"""Run the HomeScope data preparation, statistical analysis and figures from the repo root."""

import subprocess
import sys

steps = [
    ("Cleaning the housing data", [sys.executable, "src/clean_data.py"]),
    ("Running the statistical analysis", [sys.executable, "src/statistical_analysis.py"]),
    ("Building the static visualizations", [sys.executable, "src/static_visualizations.py"]),
    ("Checking the estimator for bias", [sys.executable, "src/bias_ethics_analysis.py"]),
    ("Running data checks", [sys.executable, "-m", "pytest", "-q"]),
]

for label, command in steps:
    print(f"\n=== {label} ===")
    subprocess.run(command, check=True)

print("\nEverything finished successfully.")
print("To open the dashboard, run: streamlit run dashboard/app.py")
