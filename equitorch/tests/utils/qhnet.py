"""导入固定提交、未经改写的 QHNet 官方参考包。"""

import importlib
import importlib.util
from pathlib import Path
import sys
import torch


def reference_module():
    """从项目参考目录导入原始 clean 模块。"""
    name = "eqt_reference_qhnet"
    if name not in sys.modules:
        directory = (
            Path(__file__).resolve().parents[3] / "references/QHNet/upstream/models"
        )
        spec = importlib.util.spec_from_file_location(
            name, directory / "__init__.py", submodule_search_locations=[str(directory)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(name + ".QHNet")


def stable_reference(**kwargs):
    """在有限幅度的随机参数域构造实际官方模型，不改写数学执行。"""
    model = reference_module().QHNet(**kwargs)
    model.set("cpu")
    with torch.no_grad():
        for module in model.modules():
            if type(module).__name__ == "NormGate":
                module.fc[2].weight.mul_(0.2)
                module.fc[2].bias.mul_(0.2)
    return model
