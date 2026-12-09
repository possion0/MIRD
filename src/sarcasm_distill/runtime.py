import logging
import os
import random

import numpy as np
import torch

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
TRACKING_PROJECT = "sarcasm-distill"


def configure_logging(name):
    logging.basicConfig(format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT, level=logging.INFO)
    return logging.getLogger(name)


def fix_seed(seed):
    """Make python, numpy and torch (CPU and every GPU) reproducible."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def pick_device(gpu_ids):
    """Expose only ``gpu_ids`` ("0" or "0,1,2,3") to torch and return the primary device.

    After this call the first listed GPU is known to torch as ``cuda:0``.
    """
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def is_lead_rank():
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


def start_run_tracking(run_name, config):
    os.environ["WANDB_MODE"] = "offline"
    import wandb

    wandb.init(project=TRACKING_PROJECT, name=run_name, config=config)


def stop_run_tracking():
    import wandb

    wandb.finish()


def count_trainable(module):
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
