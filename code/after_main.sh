#!/bin/sh
while pgrep -f "rerun.py merge main" > /dev/null; do sleep 30; done
THREADS=1 python3 train_norm.py >> v2c.log 2>&1
echo NORMDONE >> v2c.log
