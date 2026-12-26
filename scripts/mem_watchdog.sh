#!/usr/bin/env bash
# Kill local vitkd training if available memory drops below a threshold (MB) to protect the session.
# Runs until logs/STOP_WATCHDOG exists.
TH=${1:-250}
while [ ! -f logs/STOP_WATCHDOG ]; do
  AV=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  if [ "$AV" -lt "$TH" ] && pgrep -f "vitkd\.train" > /dev/null; then
    echo "$(date) low memory ($AV MB): killing vitkd.train" >> logs/watchdog.log
    pkill -f "vitkd\.train"
  fi
  sleep 5
done
