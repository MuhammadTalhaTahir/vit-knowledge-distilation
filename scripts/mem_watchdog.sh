#!/usr/bin/env bash
# Kill local vitkd training if available memory drops below a threshold (MB) to protect the session.
TH=${1:-400}
while pgrep -f "vitkd\.(grid|train|cache)" > /dev/null; do
  AV=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  if [ "$AV" -lt "$TH" ]; then
    echo "$(date) low memory ($AV MB): killing vitkd.train" >> logs/watchdog.log
    pkill -f "vitkd.train"
  fi
  sleep 5
done
