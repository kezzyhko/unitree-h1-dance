from ReferenceMotion import ReferenceMotion
from pathlib import Path
import numpy as np



REPO_ROOT_PATH = Path(__file__).parent.parent
REFERENCE_PATH = REPO_ROOT_PATH / "reference_motion" / "h1_dance.npy"

reference = np.load(REFERENCE_PATH, allow_pickle=True).item()
print(reference)
