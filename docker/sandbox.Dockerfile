FROM python:3.12-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends fonts-wqy-zenhei && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir numpy pandas matplotlib scipy && \
    useradd -m -u 1000 sandbox

USER sandbox
WORKDIR /output
