#!/bin/sh
# Run a focused browser check on a disposable copy of a bundled fixture.
set -eu
fixture=$1
port=$2
script=$3
shift 3

work=$(mktemp -d)
cleanup() {
    if [ -n "${server:-}" ]; then
        kill "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
    rm -rf "$work"
}
trap cleanup EXIT

name=$(basename "$fixture")
model="$work/$name"
cp -a "$fixture" "$model"
config="$model/$name.joints.yaml"
if [ -f "$config" ]; then
    python -m sw2robot.exporter.build "$model" --config "$config"
fi

url="http://localhost:$port"
log="$work/editor.log"
python -u -m sw2robot.editor.webserver "$model" --port "$port" --no-browser > "$log" 2>&1 &
server=$!
for attempt in $(seq 1 60); do
    kill -0 "$server" 2>/dev/null || break
    if grep -Fq "[sw2robot.web] open " "$log" &&
        curl -fsS --max-time 2 "$url/api/info" >/dev/null 2>&1; then
        echo "Running $script against $name"
        SHOT_DIR="$work" node "tests/e2e/$script" "$url" "$@" || { cat "$log"; exit 1; }
        exit 0
    fi
    sleep 1
done
cat "$log"
exit 1
