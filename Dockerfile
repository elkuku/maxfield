FROM python:3.13-slim

WORKDIR /app

COPY . /app

# Patch OS packages to the latest in this Debian release (fewer known CVEs)
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends gifsicle \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir .

ENTRYPOINT ["maxfield-plan"]
