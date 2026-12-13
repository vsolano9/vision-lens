"""Tests never read or write the real session ledgers."""
import os

os.environ["VISION_LENS_STATE"] = "off"
