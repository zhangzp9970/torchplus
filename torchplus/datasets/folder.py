import os
from typing import Any, Callable, Optional
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import VisionDataset, ImageFolder, DatasetFolder
from torchplus.utils import progress_bar
from ..data import DataZ, FILE_EXTENSIONS


class FlatFolder(VisionDataset):
    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(root, transform=transform, target_transform=target_transform)
        self.filename = os.listdir(root)

    def __getitem__(self, index: int) -> Any:
        X = Image.open(os.path.join(self.root, self.filename[index])).convert("RGB")
        if self.transform is not None:
            X = self.transform(X)
        return X

    def __len__(self) -> int:
        return len(self.filename)


def PreProcessFolder(
    root: str,
    transform: Optional[Callable] = None,
    target_transform: Optional[Callable] = None,
    loader: Callable[[str], Any] = ImageFolder,
    batch_size=128,
    num_workers=2,
):
    ds = loader(root=root, transform=transform, target_transform=target_transform)
    train_dl = DataLoader(
        dataset=ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    if loader == ImageFolder:
        imlist = []
        labellist = []
        with progress_bar("Pre-process dataset", len(train_dl)) as (
            progress,
            task,
        ):
            for i, (im, label) in enumerate(train_dl):
                imlist.append(im)
                labellist.append(label)
                if progress is not None:
                    progress.update(task, advance=1)
        imlist = torch.cat(imlist)
        labellist = torch.cat(labellist)
        ds = TensorDataset(imlist, labellist)
    elif loader == FlatFolder:
        imlist = []
        with progress_bar("Pre-process dataset", len(train_dl)) as (
            progress,
            task,
        ):
            for i, im in enumerate(train_dl):
                imlist.append(im)
                if progress is not None:
                    progress.update(task, advance=1)
        imlist = torch.cat(imlist)
        ds = TensorDataset(imlist)
    else:
        raise ValueError("loader not found! Use ImageFolder or FlatFolder.")

    return ds


def dataz_loader(path: str) -> Any:
    dataz = DataZ()
    dataz.load(path)
    return (dataz.data, dataz.label, dataz.properties)


class DataZFolder(DatasetFolder):
    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        loader: Callable[[str], Any] = dataz_loader,
        is_valid_file: Optional[Callable[[str], bool]] = None,
        allow_empty: bool = False,
    ):
        super().__init__(
            root,
            loader,
            FILE_EXTENSIONS if is_valid_file is None else None,
            transform=transform,
            target_transform=target_transform,
            is_valid_file=is_valid_file,
            allow_empty=allow_empty,
        )
        self.imgs = self.samples
