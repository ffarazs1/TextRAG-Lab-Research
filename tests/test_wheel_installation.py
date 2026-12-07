"""Package-resource regression; full clean dependency installation is a CI gate."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path


def test_built_wheel_executes_real_runner_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    build = subprocess.run([sys.executable, "-m", "build", "--no-isolation", "--wheel", "--outdir", str(tmp_path / "dist")], cwd=root, capture_output=True, text=True)
    assert build.returncode == 0, build.stdout + build.stderr
    target = tmp_path / "installed"
    with zipfile.ZipFile(next((tmp_path / "dist").glob("*.whl"))) as wheel:
        wheel.extractall(target)
    code = "\n".join([
        "import sys, runpy",
        f"sys.path.insert(0, {str(target)!r})",
        f"sys.argv = ['validate_installed_release.py', '--workspace', {str(tmp_path / 'workspace')!r}]",
        f"runpy.run_path({str(root / 'scripts/validate_installed_release.py')!r}, run_name='__main__')",
    ])
    smoke = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert smoke.returncode == 0, smoke.stdout + smoke.stderr
    result = json.loads(smoke.stdout.splitlines()[-1])
    assert result["status"] == "PASS"
    assert str(target) in result["package_path"]
    assert str(target / "textrag_lab/_registry") == result["registry_path"]
