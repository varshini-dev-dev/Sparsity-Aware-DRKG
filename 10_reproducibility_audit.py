# ============================================================
# DRKG SPARSITY RESEARCH
# REPRODUCIBILITY AND EVALUATION FREEZE AUDIT
# ============================================================

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

SPLIT_CHECKPOINT = (
    CHECKPOINT_DIR / "splits_and_mappings.pt"
)

OUTPUT_FILE = (
    RESULTS_DIR / "reproducibility_audit.txt"
)


# ============================================================
# REPRODUCIBILITY SETTINGS
# ============================================================

SEED = 42


def set_seed(seed=SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# HASH FUNCTION
# ============================================================

def calculate_sha256(data):

    """
    Calculate SHA-256 hash for reproducibility.
    """

    if isinstance(data, torch.Tensor):

        data = data.detach().cpu().numpy()

    if isinstance(data, np.ndarray):

        data = data.tobytes()

    elif isinstance(data, (list, tuple)):

        data = repr(data).encode("utf-8")

    elif isinstance(data, dict):

        data = json.dumps(
            data,
            sort_keys=True,
            default=str,
        ).encode("utf-8")

    elif isinstance(data, str):

        data = data.encode("utf-8")

    else:

        data = repr(data).encode("utf-8")

    return hashlib.sha256(data).hexdigest()


# ============================================================
# LOAD SPLIT CHECKPOINT
# ============================================================

def load_split_checkpoint():

    print("=" * 70)
    print("LOADING FROZEN SPLIT CHECKPOINT")
    print("=" * 70)

    if not SPLIT_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Split checkpoint not found:\n"
            f"{SPLIT_CHECKPOINT}"
        )

    checkpoint = torch.load(
        SPLIT_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):

        raise ValueError(
            "Expected checkpoint to contain a dictionary."
        )

    print()
    print("Checkpoint:")
    print(SPLIT_CHECKPOINT)

    print()
    print("Checkpoint keys:")

    for key in checkpoint.keys():

        print(" -", key)

    return checkpoint


# ============================================================
# INSPECT CHECKPOINT CONTENTS
# ============================================================

def inspect_checkpoint(checkpoint):

    print()
    print("=" * 70)
    print("CHECKPOINT CONTENT INSPECTION")
    print("=" * 70)

    for key, value in checkpoint.items():

        print()
        print("KEY:", key)
        print("TYPE:", type(value))

        if isinstance(value, torch.Tensor):

            print("SHAPE:", tuple(value.shape))
            print("DTYPE:", value.dtype)

        elif isinstance(value, np.ndarray):

            print("SHAPE:", value.shape)
            print("DTYPE:", value.dtype)

        elif isinstance(value, (list, tuple)):

            print("LENGTH:", len(value))

            if len(value) > 0:

                print(
                    "FIRST ITEM:",
                    value[0]
                )

        elif isinstance(value, dict):

            print(
                "NUMBER OF ENTRIES:",
                len(value)
            )

        else:

            print("VALUE:", value)


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("DRKG SPARSITY RESEARCH")
    print("REPRODUCIBILITY AUDIT")
    print("=" * 70)

    set_seed()

    print()
    print("Random seed:", SEED)

    checkpoint = load_split_checkpoint()

    inspect_checkpoint(checkpoint)

    print()
    print("=" * 70)
    print("REPRODUCIBILITY AUDIT COMPLETED")
    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()