"""scripts/check_env.py: reports installed and missing packages without crashing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_env  # noqa: E402


def test_installed_module_is_reported_ok():
    ok, info = check_env.check_module("json")
    assert ok and info


def test_missing_module_is_reported_not_crashed():
    ok, info = check_env.check_module("surely_not_a_real_module_xyz")
    assert not ok and info == "not installed"


def test_gpu_and_login_checks_never_crash():
    assert isinstance(check_env.gpu_status(), str)
    assert isinstance(check_env.hf_status(), str)


def test_main_runs(capsys):
    check_env.main()
    out = capsys.readouterr().out
    assert "Python" in out and "pytest" in out and "GPU:" in out
