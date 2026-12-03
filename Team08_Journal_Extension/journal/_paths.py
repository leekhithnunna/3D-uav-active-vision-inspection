"""Put the Part I package (uav_inspection/), the end-sem package (endsem/) and the project root on sys.path."""
import os
import sys

PKG = os.path.dirname(os.path.abspath(__file__))           # .../journal
ROOT = os.path.dirname(PKG)
for p in (os.path.join(ROOT, "uav_inspection"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
