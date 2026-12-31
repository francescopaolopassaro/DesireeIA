# DesireeIA server. Build from the repository root:
#   docker build -f server/Dockerfile -t desireeia-server .
#   docker run -p 8080:8080 -v desireeia:/data --gpus all desireeia-server
FROM rust:1-bookworm AS build
WORKDIR /src
COPY rust rust
COPY server server
RUN cd server && cargo build --release --locked

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git python3 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 desireeia && install -d -o desireeia -g desireeia /data
COPY --from=build /src/server/target/release/desireeia-server /usr/local/bin/
ENV DESIREEIA_DATA_DIR=/data
VOLUME ["/data"]
USER desireeia
EXPOSE 8080
ENTRYPOINT ["desireeia-server"]
CMD ["--host", "0.0.0.0", "--updates", "notify"]
