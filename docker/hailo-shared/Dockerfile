ARG BASE_IMAGE=ghcr.io/blakeblackshear/frigate:0.18.3
FROM node:20 AS hailo-web-build
WORKDIR /web
COPY web/package.json web/package-lock.json ./
COPY web/patches/ ./patches/
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build \
    && mv dist/BASE_PATH/monacoeditorwork/* dist/assets/ \
    && rm -rf dist/BASE_PATH

FROM ${BASE_IMAGE}
LABEL org.opencontainers.image.title="frigate-hailo-shared" \
      org.opencontainers.image.description="Independent Frigate fork with shared Hailo object, face, and bird inference"
WORKDIR /opt/frigate
COPY frigate/ /opt/frigate/frigate/
COPY --from=hailo-web-build /web/dist/ /opt/frigate/web/
COPY generate_config_translations.py /opt/frigate/generate_config_translations.py
COPY generate_api_auth_spec.py /opt/frigate/generate_api_auth_spec.py
COPY docker/hailo-shared/smoke.py /opt/frigate/hailo_smoke.py
COPY docker/hailo-shared/replay_crops.py /opt/frigate/hailo_replay_crops.py
RUN python3 -m compileall -q frigate \
    && python3 -m unittest frigate.test.test_hailo_shared frigate.test.test_hailo_api frigate.test.test_hailo_plus frigate.test.test_hailo_enrichment \
    && python3 generate_config_translations.py \
    && cp web/public/locales/en/config/*.json web/locales/en/config/ \
    && mkdir -p docs/static \
    && python3 generate_api_auth_spec.py
# Keep the stock /init entrypoint for Frigate. The worker overrides it in Compose.
