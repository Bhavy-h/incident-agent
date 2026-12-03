#!/usr/bin/env bash
# Download the Loghub 2k-line sample logs (real production logs, public research dataset).
# Source: https://github.com/logpai/loghub  (Zhu et al., "Loghub: A Large Collection of System Log Datasets")
set -euo pipefail
DEST="${1:-data/loghub}"
mkdir -p "$DEST"
for s in HDFS Apache OpenSSH Linux Zookeeper Hadoop Spark HealthApp OpenStack BGL Thunderbird Mac Windows Android Proxifier HPC; do
  f="$DEST/${s}_2k.log"
  [ -s "$f" ] && continue
  curl -sfL --retry 3 -o "$f" "https://raw.githubusercontent.com/logpai/loghub/master/$s/${s}_2k.log"
  echo "downloaded $f"
done
echo "logs in $DEST: $(ls "$DEST" | wc -l | tr -d ' ') files"
