#!/usr/bin/env bash
# Build the zip players download and extract into their GTA Vice City folder: the aiVC engine,
# reVC's game files, and ai_config.txt for their Living Pixels API key.
#
#   tools/package_aivc.sh https://ai.example.com/aivc
#       Linux build (build/src/reVC)                       -> dist/aiVC-linux.zip
#   tools/package_aivc.sh https://ai.example.com/aivc path/to/reVC.exe path/to/*.dll
#       Windows build (the .exe and the DLLs it needs)     -> dist/aiVC-windows.zip
set -eu
cd "$(dirname "$0")/.."
SERVER="${1:?usage: tools/package_aivc.sh <server URL, e.g. https://ai.example.com/aivc> [game binary and DLLs...]}"
shift
FILES=("$@"); [ ${#FILES[@]} -eq 0 ] && FILES=(build/src/reVC)
case "${FILES[0]}" in *.exe) OS=windows ;; *) OS=linux ;; esac
OUT="dist/aiVC-$OS.zip"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/pkg" dist

cp -r gamefiles/. "$TMP/pkg/"
cp "${FILES[@]}" "$TMP/pkg/"

cat > "$TMP/pkg/ai_config.txt" <<EOT
# aiVC: Living Pixels AI settings
#
# On Windows, "Play aiVC" asks for your key and saves it here. You can also paste it after
# "api_key =" below and save this file.
# Don't share your key: requests made with it count toward your daily limit.

api_key =

# The Living Pixels AI server (leave this as it is)
server = $SERVER
EOT

if [ "$OS" = windows ]; then
  cp "tools/windows/Play aiVC.bat" "tools/windows/Change API key.bat" "$TMP/pkg/"
  sed -i "s/\r*$/\r/" "$TMP/pkg/"*.bat
  KEYSTEP='Double-click "Play aiVC". The first time, it asks for your API key: paste it
   and press Enter (right-click pastes). It checks the key and saves it.
   ("Change API key" lets you enter a different one later.)'
  RUN='Turn on your microphone for desktop apps: Windows Settings > Privacy & security >
   Microphone > "Let desktop apps access your microphone".'
else
  KEYSTEP='Open ai_config.txt in a text editor, paste your API key after "api_key =" and save.'
  RUN='Open a terminal in your Vice City folder and run:  ./reVC
   It needs these packages (Ubuntu 24.04):
     sudo apt install libssl3t64 libopenal1 libglfw3 libmpg123-0t64'
fi
cat > "$TMP/pkg/AIVC_HOW_TO_INSTALL.txt" <<EOT
aiVC: talk to anyone in GTA Vice City
=====================================

You need your own copy of GTA Vice City (PC). aiVC does not include Rockstar's game files.

1. Make a COPY of your GTA Vice City folder (the folder with the "data", "models" and
   "audio" folders), for example D:\\ViceCity-AI. aiVC replaces some of the game's files,
   so keep your original install untouched.
2. Extract everything in this zip into that copy. Allow it to replace files if asked.
3. $RUN
4. $KEYSTEP
5. Load a game, walk up to anyone, HOLD T, say something into your microphone, and let go.
   They answer out loud, and may give you money, call the cops, run away or join your crew.

If nothing happens, check the log (aivc_log.txt on Windows, the terminal on Linux): it says
when the API key is wrong or when the microphone is silent (muted in your sound settings).
EOT

python3 - "$TMP/pkg" "$OUT" <<'PY'
import os, stat, sys, zipfile
src, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(src):
        for f in sorted(files):
            path = os.path.join(root, f)
            info = zipfile.ZipInfo.from_file(path, os.path.relpath(path, src))
            info.compress_type = zipfile.ZIP_DEFLATED
            with open(path, "rb") as fh:
                z.writestr(info, fh.read())   # keeps the executable bit for Linux
    names = z.namelist()
print(f"{len(names)} files, {os.path.getsize(out) // 1024} KB")
PY
echo "Built $OUT for $SERVER"
