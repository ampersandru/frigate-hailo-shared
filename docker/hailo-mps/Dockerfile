# syntax=docker/dockerfile:1
ARG BASE_IMAGE=ghcr.io/blakeblackshear/frigate:0.18.3

FROM ${BASE_IMAGE} AS mps-base
ENV PYTHONPATH=/opt/frigate
ARG APT_SUITE=""
COPY docker/hailo-mps/configure_apt.sh /tmp/configure-hailo-apt.sh
RUN sh /tmp/configure-hailo-apt.sh && rm /tmp/configure-hailo-apt.sh

FROM mps-base AS hailort-build
ARG HAILORT_REVISION=0df636dcb6be9b3943a458591ad5213674a9845d
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git pkg-config ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch v4.21.0 https://github.com/hailo-ai/hailort.git /src/hailort \
    && test "$(git -C /src/hailort rev-parse HEAD)" = "$HAILORT_REVISION" \
    && cmake -S /src/hailort -B /src/hailort/build \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/hailort-mps \
      -DCMAKE_INSTALL_LIBDIR=lib -DHAILO_BUILD_SERVICE=ON \
      -DHAILO_BUILD_EXAMPLES=OFF -DHAILO_BUILD_GSTREAMER=OFF \
    && cmake --build /src/hailort/build --parallel 2 \
    && cmake --install /src/hailort/build \
    && mkdir -p /opt/hailort-mps/share/licenses \
    && cp /src/hailort/hailort/LICENSE /opt/hailort-mps/share/licenses/HailoRT-LICENSE \
    && cp /src/hailort/hailort/LICENSE-3RD-PARTY.md /opt/hailort-mps/share/licenses/

FROM node:20 AS web-build
ENV NODE_OPTIONS=--max-old-space-size=4096
WORKDIR /web
COPY web/package.json web/package-lock.json ./
COPY web/patches/ ./patches/
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build \
    && mv dist/BASE_PATH/monacoeditorwork/* dist/assets/ \
    && rm -rf dist/BASE_PATH

FROM mps-base
ARG SOURCE_REVISION=unknown
ARG BUILD_NOTES=""
ENV FRIGATE_MPS_REVISION=${SOURCE_REVISION} FRIGATE_MPS_BUILD_NOTES=${BUILD_NOTES}
LABEL org.opencontainers.image.title="Frigate Hailo MPS" \
      org.opencontainers.image.revision="${SOURCE_REVISION}" \
      org.opencontainers.image.description="Experimental native HailoRT service clients for object, face, bird and LPR inference"
COPY --from=hailort-build /opt/hailort-mps /opt/hailort-mps
ENV LD_LIBRARY_PATH=/opt/hailort-mps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
WORKDIR /opt/frigate
COPY frigate/ /opt/frigate/frigate/
COPY --from=web-build /web/dist/ /opt/frigate/web/
COPY docker/hailo-mps/ /opt/frigate/docker/hailo-mps/
COPY docker/hailo-mps/rootfs/ /
COPY generate_config_translations.py /opt/frigate/generate_config_translations.py
RUN chmod +x /etc/s6-overlay/s6-rc.d/hailort/run \
      /etc/s6-overlay/s6-rc.d/hailort/finish \
      /etc/s6-overlay/s6-rc.d/hailort-log/run \
    && python3 -c "import importlib.metadata as m; assert m.version('hailort') == '4.21.0'" \
    && python3 /opt/frigate/docker/hailo-mps/check_runtime.py \
    && python3 /opt/frigate/docker/hailo-mps/write_build_info.py \
    && python3 -m compileall -q frigate \
    && python3 -m unittest frigate.test.test_hailo_mps frigate.test.test_hailo_diagnostics frigate.test.test_hailo_lpr frigate.test.test_hailo_service_logging \
    && python3 generate_config_translations.py \
    && cp web/public/locales/en/config/*.json web/locales/en/config/
# /init remains PID 1. s6 supervises Hailo's daemon, not a Frigate inference server.
