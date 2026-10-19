# src/preprocessing.py
# thin re-export so the notebook can do:
#   from src.preprocessing import preprocess_lifestyle
# keeps one copy of the pipeline (in app/utils.py) rather than two that can drift

import os
import sys

# add app/ to path so we can pull the shared pipeline from utils
_APP = os.path.join(os.path.dirname(__file__), "..", "app")
if _APP not in sys.path:
    sys.path.insert(0, _APP)

from utils import preprocess_lifestyle  # noqa: F401, E402
