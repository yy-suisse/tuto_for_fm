"""Save and reload training state. Model-agnostic: works for BERT, JEPA, any nn.Module.

Checkpoint = dict saved with torch.save:
    "model"     : model.state_dict()        name -> weight tensor
    "optimizer" : optimizer.state_dict()    AdamW running averages (to resume training)
    "epoch"     : last finished epoch
    "config"    : constructor arguments     to rebuild the same architecture

Reload order:
    1. rebuild the model from config, move it to the device
    2. create the optimizer (after .to(device))
    3. load_checkpoint -> copies weights (and optimizer state) in place
"""
import os

import torch


def save_checkpoint(path, model, optimizer=None, epoch=None, config=None):
    """
    Args:
        path:      file path, e.g. "checkpoints/bert.pt"
        model:     any nn.Module
        optimizer: optional optimizer (saved to resume training)
        epoch:     optional int, last finished epoch
        config:    optional dict of plain values (ints, floats, strings) to rebuild the model
    """
    folder = os.path.dirname(path)
    if folder:                                     # "bert.pt" alone has no folder
        os.makedirs(folder, exist_ok=True)
    torch.save({
        "model": model.state_dict(),               # tensors only, not the object
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "config": config,
    }, path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    """Load weights (and optimizer state) in place.

    Args:
        path:         checkpoint file
        model:        model already built with the same config
        optimizer:    optional optimizer to restore (created after model.to(device))
        map_location: where tensors are loaded first; "cpu" works on any machine

    Returns:
        the checkpoint dict (read "epoch" and "config" from it)
    """
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])           # in place; returns a key report, not the model
    if optimizer is not None and ckpt["optimizer"] is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def read_config(path):
    """Read only the config, to rebuild the model before loading the weights."""
    return torch.load(path, map_location="cpu")["config"]
