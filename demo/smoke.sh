#!/usr/bin/env bash
# End-to-end smoke test of the demo, no hardware and no DCASE data needed:
#
#   synthetic wav clips -> acoustic-edge container (C++ log-mel + TFLM int8)
#   -> MQTT edge/acoustic-fan/anomaly -> modbus-mqtt-gateway's Mosquitto,
#   Telegraf and InfluxDB (pinned commit) -> query InfluxDB for the rows.
#
# Passes when InfluxDB holds scores of at least 3 clips from device
# acoustic-fan, with both "none" and "anomaly" ground-truth tags. The scores
# of synthetic clips mean nothing; this checks the plumbing and the contract.
#
#   demo/smoke.sh            (from the repository root; needs docker, python3 with numpy+scipy)
set -euo pipefail

GATEWAY_SHA=31317a3c348f20cb36a5338084d3215df3b0dee9  # modbus-mqtt-gateway main, 2026-12-06
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
gw=$work/modbus-mqtt-gateway
# Own compose project, so a gateway you run yourself (project "cloud") and
# its volumes are never touched; the containers keep their gw-* names.
project=aae-smoke
export GATEWAY_NETWORK=${project}_default

cleanup() {
  docker compose -f "$root/demo/compose.yml" down -v >/dev/null 2>&1 || true
  [ -d "$gw/cloud" ] && docker compose -p "$project" -f "$gw/cloud/docker-compose.yml" down -v >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT

echo "== synthetic clips"
python3 - "$work/data/fan/test" <<'EOF'
import sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
out = Path(sys.argv[1]); out.mkdir(parents=True)
sr, t = 16000, np.arange(16000 * 10) / 16000
rng = np.random.default_rng(0)
for i in range(3):
    y = 0.2 * np.sin(2 * np.pi * 120 * t) + 0.02 * rng.standard_normal(len(t))
    wavfile.write(out / f"normal_id_00_{i:08d}.wav", sr, (y * 32767).astype(np.int16))
    y = 0.2 * np.sin(2 * np.pi * 1500 * t) + 0.2 * rng.standard_normal(len(t))
    wavfile.write(out / f"anomaly_id_00_{i:08d}.wav", sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))
print(f"6 clips in {out}")
EOF

if docker ps --format '{{.Names}}' | grep -qx gw-mosquitto; then
  echo "a gateway stack (gw-mosquitto) is already running; stop it first" >&2
  exit 1
fi

echo "== gateway stack (Mosquitto, InfluxDB, Telegraf) at $GATEWAY_SHA"
git init -q "$gw"
git -C "$gw" fetch -q --depth 1 https://github.com/MehmetCil04/modbus-mqtt-gateway.git "$GATEWAY_SHA"
git -C "$gw" checkout -q FETCH_HEAD
# The gateway's Telegraf also reads the public broker test.mosquitto.org (its
# Wokwi device); when that broker is unreachable Telegraf stops altogether.
# This throwaway copy drops that one input so the test depends on no
# outside service; everything else in telegraf.conf stays as it is.
python3 - "$gw/cloud/telegraf.conf" <<'EOF'
import re, sys
path = sys.argv[1]
text = open(path).read()
blocks = re.split(r"(?m)^(?=\[\[)", text)
keep, skip = [], False
for b in blocks:
    if b.startswith("[[inputs.mqtt_consumer]]"):
        skip = "test.mosquitto.org" in b
    elif not b.startswith("[[inputs.mqtt_consumer.topic_parsing]]"):
        skip = False
    if not skip:
        keep.append(b)
out = "".join(keep)
assert "test.mosquitto.org" not in out and "edge/+/anomaly" in out
open(path, "w").write(out)
print("telegraf.conf: public-broker input removed for the test")
EOF
docker compose -p "$project" -f "$gw/cloud/docker-compose.yml" up -d mosquitto influxdb telegraf

echo "== acoustic edge device"
export DCASE_DIR=$work/data MACHINE=fan CLIP_EVERY_S=1
# The real threshold comes from demo/thresholds.json; any value will do for
# synthetic clips if that file does not exist yet.
if [ -z "${THRESHOLD:-}" ] && [ ! -f "$root/demo/thresholds.json" ]; then export THRESHOLD=10; fi
docker compose -f "$root/demo/compose.yml" up -d --build

query='from(bucket:"telemetry") |> range(start: -15m)
  |> filter(fn: (r) => r._measurement == "edge_ai" and r.device == "acoustic-fan" and r._field == "score")
  |> group() |> keep(columns: ["_value", "fault"])'
echo "== waiting for scores in InfluxDB (Telegraf flushes every 10 s)"
for i in $(seq 1 30); do
  rows=$(docker exec gw-influxdb influx query --org gateway --token gateway-dev-token --raw "$query" 2>/dev/null \
    | grep -E ',(none|anomaly)' || true)
  n=$(printf '%s' "$rows" | grep -c . || true)
  if [ "$n" -ge 3 ] && grep -q ',none' <<<"$rows" && grep -q ',anomaly' <<<"$rows"; then
    echo "$n score rows from acoustic-fan in InfluxDB, both ground-truth tags present"
    docker logs gw-acoustic-edge 2>&1 | tail -n 8
    echo "SMOKE OK"
    exit 0
  fi
  sleep 5
done
echo "no rows after 150 s; device log:"
docker logs gw-acoustic-edge 2>&1 | tail -n 30
docker logs gw-telegraf 2>&1 | tail -n 20
echo "SMOKE FAILED"
exit 1
