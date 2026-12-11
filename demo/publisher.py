"""Hardware-free edge device: scores machine sound clips and publishes to MQTT.

Every clip goes through `score` (firmware/host/score.cpp), the host build of
the firmware's own pipeline: wav -> C++ log-mel -> int8 autoencoder on
TensorFlow Lite Micro -> mean reconstruction error. This script only picks
the clips, keeps the pace and carries the result to MQTT.

One JSON message per clip, the same contract as the edge-AI device of
esp32-edge-ai-predictive-maintenance, so the modbus-mqtt-gateway stack
(Telegraf -> InfluxDB -> Grafana) picks it up without changes:

  topic   <TOPIC_PREFIX>/<DEVICE_ID>/anomaly
  payload {"score": .., "threshold": .., "anomaly": 0|1, "fault": "none"|"anomaly",
           "clip": "<file name>", "ts": <unix seconds>}

"fault" is the ground truth from the DCASE file name (normal_* or anomaly_*),
so the dashboard shows what was played next to what the model decided.

Environment: MQTT_HOST, MQTT_PORT, DEVICE_ID, TOPIC_PREFIX, MACHINE (fan or
pump), CLIPS_DIR, CLIP_EVERY_S (10 = real time for 10 s clips), MAX_CLIPS
(0 = loop forever), SEED, THRESHOLD (default: thresholds.json).
"""

import json
import logging
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import paho.mqtt.client as mqtt

HERE = Path(__file__).resolve().parent
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("acoustic-edge")

MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MACHINE = os.environ.get("MACHINE", "fan")
DEVICE_ID = os.environ.get("DEVICE_ID", f"acoustic-{MACHINE}")
TOPIC_PREFIX = os.environ.get("TOPIC_PREFIX", "edge")
CLIPS_DIR = Path(os.environ.get("CLIPS_DIR", "/clips"))
CLIP_EVERY_S = float(os.environ.get("CLIP_EVERY_S", "10"))
MAX_CLIPS = int(os.environ.get("MAX_CLIPS", "0"))
SEED = int(os.environ.get("SEED", "0"))
SCORE_BIN = os.environ.get("SCORE_BIN", str(HERE / "score"))
MODEL = os.environ.get("MODEL", str(HERE / "models" / f"{MACHINE}_baseline_int8.tflite"))


def load_threshold():
    if os.environ.get("THRESHOLD"):
        return float(os.environ["THRESHOLD"])
    path = HERE / "thresholds.json"
    if not path.exists():
        raise SystemExit("no thresholds.json: set THRESHOLD, or run aae.cpp_eval and copy its thresholds")
    return float(json.loads(path.read_text())[MACHINE]["value"])


class Scorer:
    """The C++ pipeline as one long-running process: path in, score out."""

    def __init__(self):
        self.proc = subprocess.Popen([SCORE_BIN, MODEL], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)

    def __call__(self, path):
        self.proc.stdin.write(f"{path}\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"score exited with code {self.proc.poll()}")
        parts = line.rstrip("\n").split("\t")
        if parts[0] == "error":
            raise RuntimeError(line.strip())
        return float(parts[0])


def connect():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{DEVICE_ID}-{os.getpid()}")
    while True:
        try:
            client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
            client.loop_start()
            log.info("connected to %s:%d", MQTT_HOST, MQTT_PORT)
            return client
        except OSError as e:
            log.warning("MQTT %s:%d not reachable (%s), retrying in 3 s", MQTT_HOST, MQTT_PORT, e)
            time.sleep(3)


def main():
    clips = sorted(CLIPS_DIR.glob("*.wav"))
    if not clips:
        log.error("no wav files in %s", CLIPS_DIR)
        return 1
    threshold = load_threshold()
    topic = f"{TOPIC_PREFIX}/{DEVICE_ID}/anomaly"
    log.info("%d clips in %s, model %s, threshold %.4f, topic %s", len(clips), CLIPS_DIR, MODEL, threshold, topic)

    score = Scorer()
    client = connect()
    rng = random.Random(SEED)
    sent = 0
    while True:
        rng.shuffle(clips)
        for clip in clips:
            t0 = time.monotonic()
            s = score(clip)
            msg = {
                "score": round(s, 6),
                "threshold": round(threshold, 6),
                "anomaly": int(s > threshold),
                "fault": "anomaly" if clip.name.startswith("anomaly") else "none",
                "clip": clip.name,
                "ts": int(time.time()),
            }
            client.publish(topic, json.dumps(msg), qos=1).wait_for_publish(timeout=10)
            sent += 1
            log.info("%s score %.4f -> %s (truth %s)", clip.name, s,
                     "ANOMALY" if msg["anomaly"] else "normal", msg["fault"])
            if MAX_CLIPS and sent >= MAX_CLIPS:
                client.loop_stop()
                client.disconnect()
                return 0
            time.sleep(max(0.0, CLIP_EVERY_S - (time.monotonic() - t0)))


if __name__ == "__main__":
    sys.exit(main())
