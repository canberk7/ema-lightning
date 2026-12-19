#!/bin/sh
# Start an image, wait until its healthcheck reports healthy, then ask for wav and mp3.
# Usage: docker/smoke-test.sh <image>
set -eu

image=$1
name=ema-smoke-$$
docker run -d --name "$name" -p 8000:8000 "$image" > /dev/null
trap 'docker logs "$name" 2>&1 | tail -n 50; docker rm -f "$name" > /dev/null' EXIT

status=starting
for _ in $(seq 1 120); do
  status=$(docker inspect -f '{{.State.Health.Status}}' "$name")
  [ "$status" = healthy ] && break
  [ "$status" = unhealthy ] && break
  sleep 5
done
if [ "$status" != healthy ]; then
  echo "The container is ${status}, not healthy"
  exit 1
fi

check() {
  result=$(curl -sS -o "/tmp/speech.$1" -w '%{http_code} %{content_type}' http://127.0.0.1:8000/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"ema-lightning\", \"voice\": \"alloy\", \"input\": \"Merhaba, bug\\u00fcn hava \\u00e7ok g\\u00fczel.\", \"response_format\": \"$1\"}")
  size=$(wc -c < "/tmp/speech.$1")
  rm -f "/tmp/speech.$1"
  echo "$1: ${result}, ${size} bytes"
  [ "${result}" = "200 $2" ] && [ "${size}" -gt 1000 ]
}
check wav audio/wav
check mp3 audio/mpeg
