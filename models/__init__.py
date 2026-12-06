"""Make the bundled Open-CD source importable under its original package name."""
from pathlib import Path
import sys

implementation = str(Path(__file__).resolve().parent / '_implementation')
if implementation not in sys.path:
    sys.path.insert(0, implementation)
