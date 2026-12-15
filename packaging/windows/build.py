"""Stage an isolated CPython 3.12 installation on the Windows build host."""

from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

from PIL import Image


root = Path(__file__).resolve().parents[2]
assets = root / "packaging/windows"
stage = root / "build/windows"
runtime = stage / "runtime"
python = Path(sys.base_prefix)
assert sys.platform == "win32" and sys.version_info[:2] == (3, 12)
ignore = shutil.ignore_patterns("__pycache__", "site-packages", "test", "idlelib", "ensurepip")
for folder in ("Lib", "DLLs", "tcl"):
    shutil.copytree(python / folder, runtime / folder, ignore=ignore)
for name in ("python.exe", "pythonw.exe", "python312.dll", "python3.dll", "LICENSE.txt"):
    shutil.copy2(python / name, runtime)
# Ship the Visual C++ runtime alongside python.exe for machines without VS.
vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
vs = subprocess.check_output([vswhere, "-latest", "-property", "installationPath"], text=True).strip()
crt = max((Path(vs) / "VC/Redist/MSVC").glob("*/x64/Microsoft.VC*.CRT"))
for dll in crt.glob("*.dll"):
    shutil.copy2(dll, runtime)
assert (runtime / "msvcp140.dll").exists()

pip = [sys.executable, "-m", "pip", "install", "--no-compile", "--only-binary=:all:", "--target"]
site = runtime / "Lib/site-packages"
subprocess.run([*pip, site, "-r", assets / "requirements.txt"], check=True)
subprocess.run([*pip, site, "--no-deps", root], check=True)
subprocess.run([*pip, stage / "cpu", "--no-deps",
                "https://download-r2.pytorch.org/whl/cpu/torch-2.11.0%2Bcpu-cp312-cp312-win_amd64.whl"
                "#sha256=1abeaa46fa7532ed35ed79146f4de5d7a9d4b30462c98052ea4ddfe781ea3eca"], check=True)
(stage / "cpu.pth").write_text("../../cpu\n", encoding="ascii")
with Image.open(site / "mar_spots/app-icon.png") as icon:
    icon.save(stage / "mar2300.ico", sizes=[(n, n) for n in (16, 32, 48, 64, 128, 256)])
version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
subprocess.run([r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe", "/Qp",
                f"/DVersion={version}", assets / "setup.iss"], check=True)
