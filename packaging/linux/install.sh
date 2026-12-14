#!/bin/sh
set -eu
[ "$(uname -sm)" = "Linux x86_64" ] || { echo "Требуется Linux x86_64." >&2; exit 1; }
[ "$(id -u)" != 0 ] || { echo "Запустите установку от своего имени без sudo." >&2; exit 1; }
data=${XDG_DATA_HOME:-"$HOME/.local/share"}
dest="$data/mar2300"
entry="$data/applications/mar2300.desktop"
if [ -L "$dest" ] || { [ -e "$dest" ] && [ ! -f "$dest/.mar2300-install" ]; }; then
    echo "Папка $dest уже занята." >&2
    exit 1
fi
mkdir -p "$data/applications"
temp=$(mktemp -d "$data/.mar2300.XXXXXXXX")
trap 'rm -rf "$temp"' EXIT
echo "Установка MAR2300 в $dest…"
line=$(awk '/^__PAYLOAD__$/ {print NR + 1; exit}' "$0")
tail -n +"$line" "$0" | tar -xzf - -C "$temp"
LD_LIBRARY_PATH="$temp/tcltk" "$temp/bin/python3.12" -I -B - "$temp" "$dest" <<'PY'
from pathlib import Path
import sys
import mar_spots.gui
import mar_spots.learning
src, dest = map(Path, sys.argv[1:])
exe = str(dest / "mar2300").replace("%", "%%")
for char in '\\"$' + chr(96):
    exe = exe.replace(char, "\\" + char)
entry = src / "mar2300.desktop"
text = entry.read_text().replace("/opt/mar2300/mar2300", '"' + exe.replace("\\", "\\\\") + '"')
entry.write_text(text.replace("Icon=mar2300", f"Icon={dest}/mar2300.png"))
PY
touch "$temp/.mar2300-install"
if [ -d "$dest" ]; then
    mv "$dest" "$temp/previous"
    trap 'echo "Прежняя установка сохранена в $temp/previous" >&2' EXIT
fi
if ! mv "$temp" "$dest"; then
    if [ -d "$temp/previous" ]; then mv "$temp/previous" "$dest"; fi
    exit 1
fi
trap - EXIT
install -m 644 "$dest/mar2300.desktop" "$entry"
rm -rf "$dest/previous"
echo "Готово. Выберите MAR2300 в меню приложений."
exit 0
__PAYLOAD__
