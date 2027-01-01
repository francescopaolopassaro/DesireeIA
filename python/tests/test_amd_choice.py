# DesireeIA
# Copyright (c) 2026 Passaro Francesco Paolo
# Licensed under the MIT License - see LICENSE.

"""The ROCm engine is chosen only with the hardware for it."""

import pytest

from desireeia._native import _amd_gpu


def _node(root, version):
    node = root / "sys/class/kfd/kfd/topology/nodes/1"
    node.mkdir(parents=True, exist_ok=True)
    (node / "properties").write_text(f"simd_count 8\ngfx_target_version {version}\n", encoding="ascii")


@pytest.mark.parametrize("version, wanted", [(0, False), (90012, False), (100302, True), (110502, True), (120001, True)])
def test_only_supported_gpus(tmp_path, monkeypatch, version, wanted):
    monkeypatch.delenv("DESIREEIA_AMD", raising=False)
    _node(tmp_path, version)
    assert _amd_gpu(str(tmp_path)) is wanted


def test_no_gpu_nvidia_first_and_switch(tmp_path, monkeypatch):
    monkeypatch.delenv("DESIREEIA_AMD", raising=False)
    assert not _amd_gpu(str(tmp_path))
    _node(tmp_path, 110502)
    assert _amd_gpu(str(tmp_path))
    monkeypatch.setenv("DESIREEIA_AMD", "0")
    assert not _amd_gpu(str(tmp_path))
    monkeypatch.delenv("DESIREEIA_AMD")
    (tmp_path / "proc/driver/nvidia").mkdir(parents=True)
    (tmp_path / "proc/driver/nvidia/version").write_text("x", encoding="ascii")
    assert not _amd_gpu(str(tmp_path))
