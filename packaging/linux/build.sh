#!/bin/sh
# Run inside the Linux build container.
set -eu
app=/stage/opt/mar2300
site="$app/lib/python3.12/site-packages"
assets=packaging/linux
version=$(python -c 'import tomllib; print(tomllib.load(open("pyproject.toml","rb"))["project"]["version"])')
mkdir -p "$app/bin" /stage/DEBIAN /out
cp /usr/local/bin/python3.12 "$app/bin/"
cp -a /usr/local/lib/libpython*.so* "$app/lib/"
tar -C /usr/local/lib --exclude=site-packages --exclude=__pycache__ -cf /tmp/python.tar python3.12
tar -C "$app/lib" -xf /tmp/python.tar
python -m pip install --no-compile --no-deps --target "$site" --upgrade .
install -m 755 "$assets/mar2300" "$app/mar2300"
mkdir -p /stage/usr/bin
ln -sf /opt/mar2300/mar2300 /stage/usr/bin/mar2300
desktop-file-validate "$assets/mar2300.desktop"
install -Dm644 "$assets/mar2300.desktop" /stage/usr/share/applications/mar2300.desktop
"$app/bin/python3.12" -I -B - <<'PY'
from pathlib import Path
from PIL import Image
with Image.open("src/mar_spots/app-icon.png") as icon:
    for size in (48, 128, 256, 512):
        folder = Path(f"/stage/usr/share/icons/hicolor/{size}x{size}/apps")
        folder.mkdir(parents=True, exist_ok=True)
        icon.resize((size, size), Image.Resampling.LANCZOS).save(folder / "mar2300.png")
PY
export OMP_NUM_THREADS=2
"$app/bin/python3.12" -I -B -m unittest discover -s tests
xvfb-run -a -s '-screen 0 1440x960x24' "$app/bin/python3.12" -I -B "$assets/check.py" /out/mar2300.png
cat > /stage/DEBIAN/control <<CONTROL
Package: mar2300
Version: $version
Section: science
Priority: optional
Architecture: amd64
Maintainer: MAR2300 <ilugly@users.noreply.github.com>
Homepage: https://github.com/ilugly/mar2300-spot-detection
Installed-Size: $(du -sk /stage | cut -f1)
Depends: libc6 (>= 2.36), libstdc++6, libgcc-s1, libgomp1, libtk8.6, libtcl8.6, libffi8, libssl3, libsqlite3-0, libbz2-1.0, liblzma5, zlib1g, libexpat1, libuuid1, libreadline8, libncursesw6, libtinfo6, xdg-utils
Description: MAR2300 diffraction spot detection
 Inspect detector frames, find candidates locally and export DRX files.
CONTROL
dpkg-deb --root-owner-group -Zgzip -z5 --build /stage /out/mar2300-amd64.deb

# The per-user installer also carries Tcl/Tk for desktops without Tk 8.6.
mkdir -p "$app/tcltk"
cp -r /usr/share/tcltk/tcl8.6 /usr/share/tcltk/tk8.6 "$app/tcltk/"
for item in libtcl8.6:libtcl8.6.so libtk8.6:libtk8.6.so libxss1:libXss.so.1 libxft2:libXft.so.2; do
    cp -L "/usr/lib/x86_64-linux-gnu/${item#*:}" "$app/tcltk/"
    cp "/usr/share/doc/${item%:*}/copyright" "$app/tcltk/${item%:*}.copyright"
done
cp "$assets/mar2300.desktop" "$assets/uninstall.sh" "$app/"
cp /stage/usr/share/icons/hicolor/256x256/apps/mar2300.png "$app/"
tar -C "$app" -czf /tmp/runtime.tar.gz .
cat "$assets/install.sh" /tmp/runtime.tar.gz > /out/mar2300-linux-x86_64.run
cd /out
sha256sum *.deb *.run > SHA256SUMS
