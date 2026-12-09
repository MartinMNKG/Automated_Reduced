"""Step 4 - all figures and tables of the article, written to article/output/.

    python article/make_figures.py
"""
import glob
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
for script in sorted(glob.glob(os.path.join(here, "figures", "fig_*.py"))):
    print(f"--- {os.path.basename(script)}")
    subprocess.run([sys.executable, script], check=True)
