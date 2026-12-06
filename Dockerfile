FROM python:3.13-slim

WORKDIR /app

COPY . /app

RUN apt-get update && apt-get install -y gifsicle && apt-get clean

RUN pip install --no-cache-dir .

ENTRYPOINT ["maxfield-plan"]
