# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Load an isolated operator workload shared by NPU profiling and simulation."""

import os
import random
import sys
from collections.abc import Callable
from pathlib import Path


def initialize_runtime(seed: int = 2026, device: int = 0, visible_devices: str | None = None):
    """Apply visibility before importing the NPU runtime and before workload input preparation."""
    if device < 0:
        raise ValueError("device must be >= 0")
    if visible_devices is not None:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = visible_devices
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    random.seed(seed)
    torch.manual_seed(seed)
    return torch


def load_workload(exec_file: str | Path | None, exec_src: str | None, op_name: str | None = None) -> Callable:
    if (exec_file is None) == (exec_src is None):
        raise ValueError("Provide exactly one of --exec or --exec-file")
    namespace = {"__name__": "__npu_workload__"}
    if exec_file is not None:
        path = Path(exec_file).resolve()
        namespace["__file__"] = str(path)
        sys.path.insert(1, str(path.parent))
        source = path.read_text(encoding="utf-8")
        filename = str(path)
    else:
        source = exec_src
        filename = "<--exec>"
    exec(compile(source, filename, "exec"), namespace, namespace)
    if op_name is None:
        workload = namespace.get("workload")
    elif callable(namespace.get("prepare_workload")):
        # construct only the selected operator's inputs before collection starts
        workload = namespace["prepare_workload"](op_name)
    else:
        workloads = namespace.get("workloads")
        if not isinstance(workloads, dict) or op_name not in workloads:
            raise ValueError(f"No isolated workload for {op_name!r}; define workloads[op_name] or prepare_workload(op_name)")
        workload = workloads[op_name]
    if not callable(workload):
        raise ValueError("Selected workload must be a zero-argument callable")
    return workload
