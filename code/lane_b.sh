#!/bin/sh
export THREADS=1
SKIP_NORM=1 python3 rerun.py train >> v2b.log 2>&1
python3 rerun.py merge lr >> v2b.log 2>&1
while [ ! -f results_v2/main_n1600_s2.json ]; do sleep 30; done
python3 selective_v2.py >> v2b.log 2>&1
echo LANE_B_DONE >> v2b.log
