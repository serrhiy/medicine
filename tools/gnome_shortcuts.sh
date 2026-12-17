#!/bin/bash
# Add GNOME (Wayland) keyboard shortcuts for Atlas, keeping the user's existing custom shortcuts.
#   bash tools/gnome_shortcuts.sh            # Ctrl+Shift+P = select area, Ctrl+Shift+O = whole screen
#   bash tools/gnome_shortcuts.sh --remove   # remove the Atlas shortcuts again
set -euo pipefail
trigger="$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/atlas-trigger"
schema=org.gnome.settings-daemon.plugins.media-keys
base=/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings
current=$(gsettings get $schema custom-keybindings)
[ "$current" = "@as []" ] && current="[]"

list_without_atlas() {
  python3 -c "import ast,sys; l=ast.literal_eval(sys.argv[1]); print([p for p in l if '/atlas-' not in p])" "$current"
}

if [ "${1:-}" = "--remove" ]; then
  gsettings set $schema custom-keybindings "$(list_without_atlas)"
  echo "Atlas shortcuts removed"
  exit 0
fi

add() {  # id name command binding
  local path="$base/$1/"
  local key="$schema.custom-keybinding:$path"
  gsettings set "$key" name "$2"
  gsettings set "$key" command "$3"
  gsettings set "$key" binding "$4"
}
add atlas-select "Atlas: виділити область" "$trigger select" "<Control><Shift>p"
add atlas-full "Atlas: весь екран" "$trigger fullscreen" "<Control><Shift>o"
new=$(python3 -c "import ast,sys; l=[p for p in ast.literal_eval(sys.argv[1]) if '/atlas-' not in p]; print(l+['$base/atlas-select/','$base/atlas-full/'])" "$current")
gsettings set $schema custom-keybindings "$new"
echo "Done: Ctrl+Shift+P -> $trigger select ; Ctrl+Shift+O -> fullscreen"
