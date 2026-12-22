#!/bin/sh
# Start an image, wait until its healthcheck reports healthy, then ask for wav and mp3.
# Usage: docker/smoke-test.sh <image>
set -eu

image=$1
name=ema-smoke-$$
out=$(mktemp)
trap 'docker logs "$name" 2>&1 | tail -n 50; docker rm -f "$name" > /dev/null 2>&1 || true; rm -f "$out"' EXIT

# A free port on the loopback interface, so a server already on 8000 does not get in the way.
docker run -d --name "$name" -p 127.0.0.1::8000 "$image" > /dev/null
port=$(docker port "$name" 8000/tcp | head -n 1 | sed 's/.*://')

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
  result=$(curl -sS --max-time 120 -o "$out" -w '%{http_code} %{content_type}' "http://127.0.0.1:${port}/v1/audio/speech" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"ema-lightning\", \"voice\": \"alloy\", \"input\": \"Merhaba, bug\\u00fcn hava \\u00e7ok g\\u00fczel.\", \"response_format\": \"$1\"}")
  size=$(wc -c < "$out")
  echo "$1: ${result}, ${size} bytes"
  [ "${result}" = "200 $2" ] && [ "${size}" -gt 1000 ]
}
check wav audio/wav
check mp3 audio/mpeg
