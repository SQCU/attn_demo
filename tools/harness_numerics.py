"""Single authority for measurement-harness numeric configuration.

Every harness that produces a ledgered row calls ``apply_numeric_config()``
at startup and stamps the returned dict into each row, so a row can never
be compared against a row measured under silently different numerics
(review finding: configuration authority scattered across harness files).
"""

import torch


def apply_numeric_config() -> dict:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return {
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
