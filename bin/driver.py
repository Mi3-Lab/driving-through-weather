"""Entry point of the driver process. Started by run.py with the driver's Python: bin/driver.py RUN_DIR"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokedrive.drivers.server import main

main(sys.argv[1])
