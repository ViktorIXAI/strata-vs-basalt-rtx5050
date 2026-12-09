#!/bin/bash
# usage: run-arm.sh <arm-name> <base-url>
ARM=$1; BASE=${2:-http://localhost:8080}
D=~/bench/qwen4-rtx5050-20261209; cd ~/bench
until curl -s -m 5 $BASE/health | grep -qE "\"loaded\"[[:space:]]*:[[:space:]]*true|\"status\"[[:space:]]*:[[:space:]]*\"ok\""; do sleep 15; done
echo "$(date +%T) HEALTH_OK $ARM" >> $D/marker
curl -s $BASE/health > $D/health-$ARM.json; curl -s $BASE/v1/models > $D/models-$ARM.json
python3 telem101.py $D/telemetry-$ARM.jsonl & TELM=$!
sleep 5
T0=$(date +%s); python3 bench101en.py $BASE > $D/bench-$ARM.txt 2>&1; T1=$(date +%s)
python3 bench_long.py $BASE > $D/bench-$ARM-long.txt 2>&1; T2=$(date +%s)
sleep 3; kill $TELM 2>/dev/null
echo "$ARM short=$((T1-T0))s long=$((T2-T1))s" >> $D/timings.txt
echo "$(date +%T) ${ARM}_DONE" >> $D/marker
