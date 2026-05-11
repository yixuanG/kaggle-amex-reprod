"""Global configuration for the Amex Default Prediction pipeline."""

import os, random, argparse
import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=str, default="./input/")
parser.add_argument("--raw", type=str, default="./raw/")
parser.add_argument("--output", type=str, default="./output/")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--sample_rate", type=float, default=0.30, help="Fraction of customers to use")
parser.add_argument("--n_cpu", type=int, default=8)
args, unknown = parser.parse_known_args()

ID_NAME = "customer_ID"
LABEL_NAME = "target"

# MPS device for Apple Silicon
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("Using Apple Silicon MPS device")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"Using CUDA device: {torch.cuda.get_device_name()}")
else:
    DEVICE = torch.device("cpu")
    print("WARNING: No GPU available, using CPU (NN training will be very slow)")

os.makedirs(args.root, exist_ok=True)
os.makedirs(args.output, exist_ok=True)


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


seed_everything(args.seed)

CAT_FEATURES = [
    "B_30", "B_38", "D_114", "D_116", "D_117",
    "D_120", "D_126", "D_63", "D_64", "D_66", "D_68",
]
