"""Compile and install the native icon into an existing local MAR2300 bundle."""

import argparse
from pathlib import Path
import plistlib
from stat import S_IMODE
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory


def replace_file(path, data, mode=0o644):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        staged = Path(file.name)
        try:
            file.write(data)
            file.flush()
            staged.chmod(mode)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to the existing MAR2300.app")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("The native bundle icon must be compiled on macOS with Xcode.")

    bundle = args.bundle.resolve()
    plist = bundle / "Contents/Info.plist"
    if not plist.is_file():
        parser.error(f"No Info.plist in {bundle}")
    info = plistlib.loads(plist.read_bytes())
    if info.get("CFBundleName") != "MAR2300":
        parser.error(f"Expected a MAR2300 bundle at {bundle}")
    launcher = bundle / "Contents/MacOS" / info["CFBundleExecutable"]
    shebang, _, body = launcher.read_bytes().partition(b"\n")
    if shebang != b"#!/bin/sh":
        parser.error(f"Expected the local shell launcher at {launcher}")
    use_native_icon = b"export MAR_SPOTS_NATIVE_ICON=1\n"

    source = Path(__file__).with_name("AppIcon.icon").resolve()
    resources = bundle / "Contents/Resources"
    with TemporaryDirectory(prefix="mar2300-icon-") as temporary:
        output = Path(temporary)
        icon_info = output / "IconInfo.plist"
        subprocess.run([
            "xcrun", "actool", "--compile", output, "--platform", "macosx", "--target-device", "mac",
            "--minimum-deployment-target", "10.15",
            "--app-icon", source.stem, "--output-partial-info-plist", icon_info, source,
        ], check=True)
        info.update(plistlib.loads(icon_info.read_bytes()))
        resources.mkdir(exist_ok=True)
        for name in ("AppIcon.icns", "Assets.car"):
            replace_file(resources / name, (output / name).read_bytes())
        replace_file(plist, plistlib.dumps(info, sort_keys=False))
        if not body.startswith(use_native_icon):
            replace_file(launcher, shebang + b"\n" + use_native_icon + body, S_IMODE(launcher.stat().st_mode))

    bundle.touch()
    lsregister = ("/System/Library/Frameworks/CoreServices.framework/Frameworks/"
                  "LaunchServices.framework/Support/lsregister")
    subprocess.run([lsregister, "-f", bundle], check=True)


if __name__ == "__main__":
    main()
