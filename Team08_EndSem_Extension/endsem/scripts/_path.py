"""Lets every end-sem script `import endsem` and `import env` when run as `python endsem/scripts/<x>.py`."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import endsem  # noqa: E402,F401  (adds uav_inspection/ too)

# Small MLPs train fastest single-threaded (Colab has 2 vCPUs; several threads per process only add overhead).
try:
    import torch  # noqa: E402
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
except ImportError:
    pass
