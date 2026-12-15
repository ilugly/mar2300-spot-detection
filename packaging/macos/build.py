"""Build the Apple Silicon disk image with Xcode, uv and its managed Python 3.12."""
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
import tomllib


def run(*args):
    subprocess.run(args, check=True)


def build(stage):
    assets = Path(__file__).resolve().parent
    root = assets.parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    runtime = Path(sys.base_prefix).resolve()
    app = stage / "MAR2300.app"
    contents = app / "Contents"
    resources = contents / "Resources"
    launcher = contents / "MacOS/MAR2300"
    launcher.parent.mkdir(parents=True)
    lib = resources / "lib"
    shutil.copytree(runtime / "lib", lib, ignore=shutil.ignore_patterns(
        "site-packages", "__pycache__", "pkgconfig", "config-3.12-darwin", "ensurepip"))
    stdlib = lib / "python3.12"
    config = stdlib / "_sysconfigdata__darwin_darwin.py"
    config.write_text(config.read_text().replace(str(runtime), "/usr/local"))
    dylib = lib / "libpython3.12.dylib"
    run("install_name_tool", "-id", "@rpath/" + dylib.name, dylib)
    run("codesign", "--force", "--sign", "-", dylib)
    site = stdlib / "site-packages"
    run("uv", "pip", "install", "--python", sys.executable, "--target", site, "--link-mode", "copy",
        "--only-binary=:all:", "-r", assets / "requirements.txt")
    shutil.rmtree(site / "bin")
    shutil.copytree(root / "src/mar_spots", site / "mar_spots",
                    ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    shutil.copyfile(root / "packaging/linux/check.py", site / "mar_spots/_check.py")
    run("xcrun", "clang", "-mmacosx-version-min=14.0", "-I", runtime / "include/python3.12",
        assets / "main.c", "-L", lib, "-lpython3.12", "-Wl,-rpath,@executable_path/../Resources/lib",
        "-o", launcher)
    partial = contents / "icon.plist"
    run("xcrun", "actool", "--compile", resources, "--platform", "macosx", "--target-device", "mac",
        "--minimum-deployment-target", "14.0", "--app-icon", "AppIcon",
        "--output-partial-info-plist", partial, assets / "AppIcon.icon")
    info = plistlib.loads(partial.read_bytes())
    partial.unlink()
    info.update(CFBundleName="MAR2300", CFBundleExecutable="MAR2300", CFBundlePackageType="APPL",
                CFBundleIdentifier="io.github.ilugly.mar2300", CFBundleShortVersionString=version,
                CFBundleVersion=version, LSMinimumSystemVersion="14.0", NSHighResolutionCapable=True)
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    run("codesign", "--force", "--sign", "-", app)
    run("codesign", "--verify", "--deep", "--strict", app)
    run(launcher, "--self-test")
    (stage / "Applications").symlink_to("/Applications")
    dest = root / "dist" / f"v{version}"
    dest.mkdir(parents=True, exist_ok=True)
    run("hdiutil", "create", "-volname", "MAR2300", "-srcfolder", stage, "-fs", "HFS+",
        "-format", "UDZO", dest / "mar2300-macos-arm64.dmg")


if __name__ == "__main__":
    if sys.platform != "darwin" or platform.machine() != "arm64" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use uv run --no-project --managed-python --python 3.12 on Apple Silicon")
    with tempfile.TemporaryDirectory() as folder:
        build(Path(folder))
