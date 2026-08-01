from torchplus import datasets
from torchplus import nn
from torchplus import init
from torchplus import utils
from torchplus import transforms
from torchplus import distributed
from torchplus import models
from torchplus import data


try:
    from torch import __version__ as torch_version
except ImportError:
    raise RuntimeError("Pytorch not found !")
try:
    from torchvision import __version__ as torchvision_version
except ImportError:
    raise RuntimeError("torchvision not found !")