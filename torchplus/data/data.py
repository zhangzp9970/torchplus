from typing import Optional, Union, Any, BinaryIO
import platform
import os
import pathlib
import torch
from ..distributed import is_main_process, is_distributed, get_world_size, get_rank
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

FILE_EXTENSIONS = ".dataz"


class DataZ(object):

    def __init__(
        self,
        data: torch.Tensor = None,
        label: Optional[Union[torch.Tensor, int]] = None,
    ) -> None:
        self.data = data
        self.label = label
        self.properties = dict()

    def set_data(self, data) -> None:
        self.data = data

    def get_data(self) -> torch.Tensor:
        return self.data

    def set_label(self, label: Optional[Union[torch.Tensor, int]]) -> None:
        self.label = label

    def get_label(self):
        return self.label

    def set_properties(self, prop_name: str, prop_value: Any) -> None:
        self.properties[prop_name] = prop_value

    def get_properties(self, prop_name: str) -> Any:
        return self.properties[prop_name]

    def save(self, fp: Union[str, pathlib.Path, BinaryIO] = None) -> None:
        if is_main_process():
            dir = os.path.dirname(fp)
            os.makedirs(dir, exist_ok=True)
            file_extension = os.path.splitext(fp)[-1]
            if file_extension != FILE_EXTENSIONS:
                fp = fp + FILE_EXTENSIONS
            with open(fp, "wb") as f:
                torch.save(self, f)

    def load(self, fp: Union[str, pathlib.Path, BinaryIO] = None) -> None:
        dataz = torch.load(fp, weights_only=False)
        self.data = dataz.data
        self.label = dataz.label
        self.properties = dataz.properties


def make_data_loader(
    dataset: Dataset,
    batch_size: int = 1,
    train: bool = False,
    num_workers: int = 4,
    batch_sampler=None,
):
    if batch_sampler is not None:
        if is_distributed():
            world_size = get_world_size()
            rank = get_rank()

            # 保证每个进程训练的批次数量相同
            batch_sampler = list(batch_sampler)
            if train:
                total = len(batch_sampler) // world_size * world_size
                batch_sampler = batch_sampler[:total]

            batch_sampler = batch_sampler[rank::world_size]

        dl = DataLoader(
            dataset=dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            pin_memory=(not platform.system() == "Darwin"),
        )

    else:
        sampler = None
        if is_distributed():
            sampler = DistributedSampler(
                dataset,
                num_replicas=get_world_size(),
                rank=get_rank(),
                shuffle=train,
            )

        dl = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(sampler is None and train),
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            drop_last=train,
            pin_memory=(not platform.system() == "Darwin"),
        )

    return dl
