import importlib
import sys

import pytest
from baskerville.scripts.hound_snp_folds import build_snp_cmd


@pytest.mark.parametrize(
    "module_name",
    [
        "westminster.scripts.westminster_eqtl_folds",
        "westminster.scripts.westminster_sqtl_folds",
        "westminster.scripts.westminster_paqtl_folds",
        "westminster.scripts.westminster_gnomad_folds",
    ],
)
def test_folds_wrappers_forward_delta_and_precision_flags(monkeypatch, module_name):
    mod = importlib.import_module(module_name)
    captured = {}

    def fake_snp_folds(args):
        captured["args"] = args
        raise SystemExit(0)

    monkeypatch.setattr(mod, "snp_folds", fake_snp_folds)
    monkeypatch.setattr(mod.utils, "detect_model_folds", lambda _: 1)
    monkeypatch.setattr(mod.os.path, "exists", lambda _: True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            module_name,
            "-t",
            "targets.txt",
            "--delta_hydra",
            "--delta_batch_size",
            "8",
            "params.json",
            "models_dir",
        ],
    )
    with pytest.raises(SystemExit):
        mod.main()

    args = captured["args"]
    assert args.delta_hydra is True
    assert args.delta_batch_size == 8
    assert args.allow_tf32 is False
    cmd = build_snp_cmd(args, "model.pth", 0, 10, "out", "f0c0")
    assert "--delta_hydra" in cmd
    assert "--delta_batch_size 8" in cmd
    assert "--allow_tf32" not in cmd

    captured.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            module_name,
            "-t",
            "targets.txt",
            "--allow_tf32",
            "params.json",
            "models_dir",
        ],
    )
    with pytest.raises(SystemExit):
        mod.main()

    args = captured["args"]
    assert args.allow_tf32 is True
    cmd = build_snp_cmd(args, "model.pth", 0, 10, "out", "f0c0")
    assert "--allow_tf32" in cmd
