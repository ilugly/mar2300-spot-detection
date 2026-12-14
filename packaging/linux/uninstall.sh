#!/bin/sh
set -eu
data=${XDG_DATA_HOME:-"$HOME/.local/share"}
dest="$data/mar2300"
[ -f "$dest/.mar2300-install" ] && [ ! -L "$dest" ] || exit 1
rm -f "$data/applications/mar2300.desktop"
rm -rf "$dest"
echo "MAR2300 удалено."
