import warnings

warnings.warn(
    "torchplus.utils.Init has been moved to torchplus.init.Init",
    DeprecationWarning,
    stacklevel=2,
)

from ..init.init import Init
