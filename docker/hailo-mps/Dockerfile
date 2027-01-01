# syntax=docker/dockerfile:1
ARG BASE_IMAGE=ghcr.io/blakeblackshear/frigate:0.19.0-beta1

FROM ${BASE_IMAGE} AS mps-base
ENV PYTHONPATH=/opt/frigate
ENV HAILO_MPS_PACKAGED_RUNTIME=1
COPY docker/hailo-mps/install_bindings.py /tmp/install-hailo-bindings.py
RUN python3 /tmp/install-hailo-bindings.py && rm /tmp/install-hailo-bindings.py
ARG APT_SUITE=""
COPY docker/hailo-external/configure_apt.sh /tmp/configure-hailo-apt.sh
RUN sh /tmp/configure-hailo-apt.sh && rm /tmp/configure-hailo-apt.sh

FROM mps-base AS hailort-build
ARG HAILORT_REVISION=0df636dcb6be9b3943a458591ad5213674a9845d
ARG HAILORT_KEEPALIVE_STEADY_CLOCK=1
COPY docker/hailo-mps/keepalive-steady-clock.patch /tmp/keepalive-steady-clock.patch
COPY docker/hailo-mps/vendor_info.py /tmp/vendor_info.py
COPY docker/hailo-mps/clock_step.c /tmp/clock_step.c
COPY docs/hailo-ppocr-notices.md /opt/hailort-mps/share/licenses/hailort-service-app-NOTICE.md
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git pkg-config ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch v4.21.0 https://github.com/hailo-ai/hailort.git /src/hailort \
    && test "$(git -C /src/hailort rev-parse HEAD)" = "$HAILORT_REVISION" \
    && case "$HAILORT_KEEPALIVE_STEADY_CLOCK" in \
      1) git -C /src/hailort apply --check /tmp/keepalive-steady-clock.patch \
         && git -C /src/hailort apply /tmp/keepalive-steady-clock.patch ;; \
      0) : ;; *) echo "HAILORT_KEEPALIVE_STEADY_CLOCK must be 0 or 1" >&2; exit 1 ;; esac \
    && cmake -S /src/hailort -B /src/hailort/build \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/hailort-mps \
      -DCMAKE_INSTALL_LIBDIR=lib -DHAILO_BUILD_SERVICE=ON \
      -DHAILO_BUILD_EXAMPLES=OFF -DHAILO_BUILD_GSTREAMER=OFF \
    && cmake --build /src/hailort/build --parallel 2 \
    && cmake --install /src/hailort/build \
    && mkdir -p /opt/hailort-mps/share/licenses \
    && cp /src/hailort/hailort/LICENSE /opt/hailort-mps/share/licenses/HailoRT-LICENSE \
    && cp /src/hailort/hailort/LICENSE-3RD-PARTY.md /opt/hailort-mps/share/licenses/ \
    && python3 /tmp/vendor_info.py /opt/hailort-mps/share/build-info.json \
      "$HAILORT_REVISION" "$HAILORT_KEEPALIVE_STEADY_CLOCK" /tmp/keepalive-steady-clock.patch \
    && cc -Wall -Wextra -Werror -shared -fPIC -O2 /tmp/clock_step.c -o /tmp/clock_step.so

FROM node:22 AS web-build
ENV NODE_OPTIONS=--max-old-space-size=4096
WORKDIR /web
COPY web/package.json web/package-lock.json ./
COPY web/patches/ ./patches/
RUN npm ci --no-audit --no-fund
COPY web/ ./
# Locale URLs must change with the image, including when .git is not copied.
ARG SOURCE_REVISION=unknown
ENV VITE_GIT_COMMIT_HASH=${SOURCE_REVISION}
RUN npm run build \
    && mv dist/BASE_PATH/monacoeditorwork/* dist/assets/ \
    && rm -rf dist/BASE_PATH

FROM mps-base AS frigate-mps
ARG SOURCE_REVISION=unknown
ARG HAILORT_KEEPALIVE_STEADY_CLOCK=1
LABEL io.hailo.hailort.keepalive_steady_clock="${HAILORT_KEEPALIVE_STEADY_CLOCK}"
ARG BUILD_NOTES=""
ENV FRIGATE_MPS_REVISION=${SOURCE_REVISION} FRIGATE_MPS_BUILD_NOTES=${BUILD_NOTES}
LABEL org.opencontainers.image.title="Frigate Hailo MPS" \
      org.opencontainers.image.revision="${SOURCE_REVISION}" \
      org.opencontainers.image.description="Experimental native HailoRT service clients for object, face, and bird inference"
COPY --from=hailort-build /opt/hailort-mps /opt/hailort-mps
ENV LD_LIBRARY_PATH=/opt/hailort-mps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
WORKDIR /opt/frigate
COPY frigate/ /opt/frigate/frigate/
COPY tools/hailo/test_face_landmarks.py /opt/frigate/tools/hailo/test_face_landmarks.py
COPY --from=web-build /web/dist/ /opt/frigate/web/
COPY docker/hailo-mps/ /opt/frigate/docker/hailo-mps/
COPY docker/hailo-external/ /opt/frigate/docker/hailo-external/
COPY docker/hailo-mps/rootfs/ /
COPY generate_config_translations.py /opt/frigate/generate_config_translations.py
RUN cp /etc/s6-overlay/s6-rc.d/frigate/run /etc/s6-overlay/s6-rc.d/frigate/run.bundled
COPY docker/hailo-external/frigate.run /etc/s6-overlay/s6-rc.d/frigate/run
RUN chmod +x /etc/s6-overlay/s6-rc.d/frigate/run /etc/s6-overlay/s6-rc.d/hailort/run \
    && python3 -c "import importlib.metadata as m; assert m.version('hailort') == '4.21.0'" \
    && python3 /opt/frigate/docker/hailo-mps/check_runtime.py \
    && python3 /opt/frigate/docker/hailo-mps/write_build_info.py \
    && python3 -m compileall -q frigate \
    && python3 -m unittest frigate.test.test_hailo_mps frigate.test.test_hailo_recovery frigate.test.test_hailo_beta frigate.test.test_hailo_startup frigate.test.test_hailo_landmarks frigate.test.test_hailo_ppocr frigate.test.test_hailo_model_download frigate.test.test_hailo_experimental frigate.test.test_hailo_diagnostics frigate.test.test_hailo_service \
    && python3 generate_config_translations.py \
    && cp web/public/locales/en/config/*.json web/locales/en/config/
# One Frigate image: blank configured address runs bundled MPS; a TCP address
# disables its local daemon. /init remains PID 1 under the bootstrap.
ENTRYPOINT ["python3", "/opt/frigate/docker/hailo-external/launch_frigate.py"]

# Compatibility build-target alias; identical automatic mode selection.
FROM frigate-mps AS external-frigate
LABEL org.opencontainers.image.title="Frigate Hailo MPS (bundled or external)"

# Vendor daemon only. Reuse the same ABI-compatible base rather than guessing its distro.
FROM mps-base AS hailort-service
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && curl --version | grep -q HTTP2 \
    && rm -rf /var/lib/apt/lists/*
ARG SOURCE_REVISION=unknown
LABEL org.opencontainers.image.title="Native HailoRT MPS service" \
      org.opencontainers.image.revision="${SOURCE_REVISION}" \
      io.hailo.hailort.revision="0df636dcb6be9b3943a458591ad5213674a9845d"
ARG HAILORT_KEEPALIVE_STEADY_CLOCK=1
LABEL io.hailo.hailort.keepalive_steady_clock="${HAILORT_KEEPALIVE_STEADY_CLOCK}"
COPY --from=hailort-build /opt/hailort-mps /opt/hailort-mps
ENV LD_LIBRARY_PATH=/opt/hailort-mps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
WORKDIR /opt/frigate
COPY frigate/util/hailo_service.py /opt/frigate/frigate/util/hailo_service.py
COPY frigate/util/hailo_diagnostics.py frigate/util/hailo_telemetry.py /opt/frigate/frigate/util/
COPY docker/hailo-external/ /opt/frigate/docker/hailo-external/
ENV HAILORT_SERVICE_ADDRESS=0.0.0.0:50051 HAILO_SERVICE_SHARED_MEMORY_OFF=1
COPY docker/hailo-mps/check_runtime.py /opt/frigate/docker/hailo-external/check_runtime.py
RUN python3 /opt/frigate/docker/hailo-external/check_runtime.py
EXPOSE 50051
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=6 \
  CMD ["python3", "/opt/frigate/docker/hailo-external/healthcheck.py"]
ENTRYPOINT ["python3", "/opt/frigate/docker/hailo-external/run_service.py"]



FROM hailort-service AS hailort-clock-test
COPY --from=hailort-build /tmp/clock_step.so /opt/clock-test/clock_step.so
COPY docker/hailo-mps/test_keepalive_clock.py /opt/clock-test/test_keepalive_clock.py
ENTRYPOINT ["python3", "/opt/clock-test/test_keepalive_clock.py"]


# Whisper is an independent client container, never a plugin in the daemon.
FROM hailort-service AS whisper
ARG HAILO_APPS_REVISION=1df9b45c940c6d82f84716d9502176c192072089
LABEL org.opencontainers.image.title="Hailo Whisper MPS transcription API" \
      io.hailo.apps.revision="${HAILO_APPS_REVISION}"
RUN python3 -c 'import os,sys; print(os.path.realpath(sys.executable))' > /tmp/hailo-python \
    && apt-get update && apt-get install -y --no-install-recommends git ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && git clone https://github.com/hailo-ai/hailo-apps.git /tmp/hailo-apps \
    && git -C /tmp/hailo-apps checkout --detach "$HAILO_APPS_REVISION" \
    && mkdir -p /opt/whisper-reference \
    && cp -r /tmp/hailo-apps/hailo_apps/python/standalone_apps/speech_recognition/. /opt/whisper-reference/ \
    && cp /tmp/hailo-apps/LICENSE /opt/whisper-reference/LICENSE \
    && cp /tmp/hailo-apps/hailo_apps/config/resources_config.yaml /opt/whisper-reference/resources_config.yaml \
    && rm -rf /tmp/hailo-apps \
    && python3 /opt/frigate/docker/hailo-external/whisper/patch_reference.py \
    && HAILO_PYTHON=$(cat /tmp/hailo-python) \
    && "$HAILO_PYTHON" -m pip install --no-cache-dir --break-system-packages virtualenv==20.31.2 \
    && "$HAILO_PYTHON" -m virtualenv --system-site-packages /opt/whisper-venv \
    && /opt/whisper-venv/bin/pip install --no-cache-dir --force-reinstall torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
    && /opt/whisper-venv/bin/pip install --no-cache-dir transformers==4.48.3 scipy==1.15.3 fastapi==0.115.12 uvicorn==0.34.3 python-multipart==0.0.20 httpx==0.28.1 \
    && /opt/whisper-venv/bin/python -c "import hailo_platform; import torch; from transformers import AutoTokenizer; assert torch.version.cuda is None"
COPY frigate/test/test_hailo_whisper_api.py /opt/frigate/frigate/test/test_hailo_whisper_api.py
RUN /opt/whisper-venv/bin/python -m unittest frigate.test.test_hailo_whisper_api
ENV HAILORT_SERVICE_ADDRESS=hailort-service:50051 HF_HOME=/models/huggingface
HEALTHCHECK NONE
EXPOSE 8000
ENTRYPOINT ["/opt/whisper-venv/bin/python", "/opt/frigate/docker/hailo-external/whisper/entrypoint.py"]
CMD ["serve"]

# Preserve the original Dockerfile's default build output.
FROM frigate-mps AS default
