"""Entry point of the simulator process. Started by run.py with Isaac Sim's Python: bin/simulator.py RUN_DIR"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokedrive.sim.loop import main

main(sys.argv[1])
