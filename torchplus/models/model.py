import os
import pathlib
from typing import BinaryIO, Union
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torchplus.distributed import (
    is_distributed,
    is_main_process,
    get_local_rank,
)


def build_model(model: nn.Module, train: bool, device: torch.device) -> nn.Module:
    model = model.train(train).to(device)
    if train and is_distributed():
        model = DDP(
            model, device_ids=[get_local_rank()], output_device=get_local_rank()
        )
    return model


def save_model(model: torch.nn.Module, fp: Union[str, pathlib.Path, BinaryIO]):
    if is_main_process():
        model = model.module if is_distributed() else model
        with open(
            fp,
            "wb",
        ) as f:
            torch.save(model.state_dict(), f)


def load_model(
    model: nn.Module, fp: Union[str, pathlib.Path, BinaryIO], device: torch.device
) -> nn.Module:
    assert os.path.exists(fp)
    model.load_state_dict(torch.load(open(fp, "rb"), map_location=device))
    return model


def model_size(model: nn.Module):
    # calculate model size. Reference: https://discuss.pytorch.org/t/finding-model-size/130275/2
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb
