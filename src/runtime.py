"""Shared runtime objects and environment configuration."""

import os
import warnings
from pathlib import Path

import torch
from rich.console import Console

os.environ["TOKENIZERS_PARALLELISM"] = "false"

console = Console()
warnings.filterwarnings("ignore")
USE_GPU = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_GPU else "cpu")
PROJECT_ROOT = Path(__file__).resolve().parents[2]

__all__ = ["DEVICE", "PROJECT_ROOT", "USE_GPU", "console"]
