"""Local spot detection on MAR2300 detector images."""

import sys

DEVICES = ("cpu", "mps") if sys.platform == "darwin" else ("cpu",)
