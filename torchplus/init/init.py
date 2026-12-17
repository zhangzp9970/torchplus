from socket import gethostname
import datetime
import os
import random
from typing import List, Optional, TypeVar
import warnings
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
from ..distributed import get_rank, get_world_size, get_local_rank

D_torchplus = TypeVar("D_torchplus", str, List[str])


class Init(object):
    def __init__(
        self,
        seed: int,
        log_root_dir: Optional[str] = None,
        sep: Optional[bool] = False,
        backup_filename: Optional[str] = None,
        tensorboard: Optional[bool] = False,
        comment: Optional[str] = "",
        deterministic: Optional[bool] = False,
    ) -> None:
        self.seed = seed
        self.log_root_dir = log_root_dir
        self.sep = sep
        self.backup_filename = backup_filename
        self.tensorboard = tensorboard
        self.comment = comment
        self.deterministic = deterministic
        self.distributed = False
        self.log_dir = None
        self.model_dir = None
        self.writer = None
        self.__init_ddp()
        self.__print_comment()
        self.__set_seed()
        self.__set_dir()
        self.__set_tensorboard()
        self.__set_backup_file()

    def __init_ddp(self):
        self.distributed = "RANK" in os.environ
        if self.distributed:
            dist.init_process_group(backend="nccl")
            self.rank = get_rank()
            self.world_size = get_world_size()
            self.local_rank = get_local_rank()
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f"cuda:{self.local_rank}")
        else:
            self.rank = get_rank()
            self.world_size = get_world_size()
            self.local_rank = get_local_rank()
            self.device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available() else "cpu"
            )

    def __print_comment(self):
        if self.comment != "" and self.__is_main_process():
            print(self.comment)

    def __set_seed(self) -> None:
        os.environ["PYTHONHASHSEED"] = str(self.seed)
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if self.deterministic:
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
                torch.use_deterministic_algorithms(True)
            else:
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.deterministic = False
                torch.use_deterministic_algorithms(False)

    def __set_dir(self) -> None:
        if self.log_root_dir is not None:
            if self.__is_main_process():
                current_time = datetime.datetime.now().strftime("%Y%b%d_%H-%M-%S")
                suffix = current_time + "_" + gethostname() + "_" + self.comment
                if self.sep:
                    self.model_dir = os.path.join(self.log_root_dir, "Model_" + suffix)
                    self.log_dir = os.path.join(self.log_root_dir, "Log_" + suffix)
                    os.makedirs(self.model_dir, exist_ok=True)
                    os.makedirs(self.log_dir, exist_ok=True)
                else:
                    self.log_dir = os.path.join(self.log_root_dir, suffix)
                    os.makedirs(self.log_dir, exist_ok=True)
            if self.distributed:
                obj = [self.log_dir, self.model_dir]
                dist.broadcast_object_list(obj, src=0)
                self.log_dir = obj[0]
                self.model_dir = obj[1]

    def __set_tensorboard(self) -> None:
        if self.tensorboard is True and self.__is_main_process():
            if os.path.exists(self.log_dir):
                self.writer = SummaryWriter(log_dir=self.log_dir, comment=self.comment)
            else:
                self.writer = SummaryWriter(comment=self.comment)
                self.log_dir = self.writer.get_logdir()

    def __set_backup_file(self) -> None:
        if self.backup_filename is not None and self.__is_main_process():
            try:
                os.path.exists(self.log_dir)
                with open(
                    os.path.join(self.log_dir, os.path.basename(self.backup_filename)),
                    "w",
                    encoding="utf-8",
                ) as fout:
                    with open(
                        os.path.abspath(self.backup_filename), "r", encoding="utf-8"
                    ) as fin:
                        file = fin.read()
                        fout.write(file)
            except Exception as e:
                warnings.warn(f"File backup failed: {e}")

    def get_log_dir(self) -> D_torchplus:
        try:
            return [self.log_dir, self.model_dir] if self.sep else self.log_dir
        except AttributeError:
            raise RuntimeError("log directory not set!")

    def get_writer(self) -> SummaryWriter:
        try:
            return self.writer
        except AttributeError:
            raise RuntimeError("tensorboard summary writer not set!")

    # def get_rank(self) -> int:
    #     return self.rank

    # def get_world_size(self) -> int:
    #     return self.world_size

    # def get_local_rank(self) -> int:
    #     return self.local_rank

    def get_device(self) -> torch.device:
        return self.device

    def __is_main_process(self) -> bool:
        return self.rank == 0

    def is_distributed(self) -> bool:
        return self.distributed

    def cleanup(self):
        if self.__is_main_process() and self.writer is not None:
            self.writer.close()
        if self.distributed:
            dist.destroy_process_group()
