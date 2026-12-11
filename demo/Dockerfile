# Hardware-free acoustic edge device: the firmware's pipeline built for Linux
# (firmware/host/score) plus a small MQTT publisher. Build from the repo root:
#
#   docker build -f demo/Dockerfile -t acoustic-edge .

# gcc:13 already has g++, make, git, curl, unzip and python3, which the
# TensorFlow Lite Micro build needs.
FROM gcc:13 AS build
COPY firmware/src /src/firmware/src
COPY firmware/host /src/firmware/host
RUN rm -rf /src/firmware/host/.tflm \
 && AAE_SCORE_ONLY=1 /src/firmware/host/build.sh /tflm

FROM python:3.12-slim
RUN pip install --no-cache-dir "paho-mqtt>=2,<3"
WORKDIR /app
COPY --from=build /src/firmware/host/score /app/score
COPY firmware/models/*.tflite /app/models/
# thresholds.json comes from aae.cpp_eval (CI eval workflow); without it set THRESHOLD.
COPY demo/publisher.py demo/thresholds.jso[n] /app/
CMD ["python", "-u", "/app/publisher.py"]
