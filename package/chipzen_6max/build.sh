#!/bin/bash
# Stage the multiway package + scouted profiles next to bot.py, then build and export the upload tarball.
# Needs Docker. Usage: package/chipzen_6max/build.sh [tag]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd); TAG=${1:-v1}
mkdir -p "$HERE/multiway"
cp "$ROOT/bot/multiway/__init__.py" "$ROOT/bot/multiway/strategy.py" "$ROOT/bot/multiway/hands.py" \
   "$ROOT/bot/multiway/hand_rank.json" "$ROOT/bot/multiway/evaluator.py" "$HERE/multiway/"
sed -i.bak "s/from bot.multiway/from multiway/" "$HERE/multiway/strategy.py" "$HERE/multiway/hands.py" && rm "$HERE/multiway/"*.bak
python3 -c "import json,sys;d=json.load(open(sys.argv[1]));json.dump({k:v['rates'] for k,v in d.items()},open(sys.argv[2],'w'))" \
   "$ROOT/output/chipzen4/scouting/6max/field_fit.json" "$HERE/profiles.json"
cd "$HERE" && docker build --platform linux/amd64 -t "sixmax:$TAG" . && docker save "sixmax:$TAG" | gzip > "sixmax-$TAG.tar.gz"
ls -la "sixmax-$TAG.tar.gz"
