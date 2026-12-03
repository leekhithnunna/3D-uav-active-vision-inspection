"""Put uav_inspection/ (Part I package `env`) and the project root on sys.path."""
import os
import sys

PKG = os.path.dirname(os.path.abspath(__file__))           # .../endsem
ROOT = os.path.dirname(PKG)                                 # project root
UAV = os.path.join(ROOT, "uav_inspection")
for p in (UAV, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
