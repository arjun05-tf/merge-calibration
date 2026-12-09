#!/bin/sh
export THREADS=1
ARCHS=ln python3 train_norm.py >> v2c.log 2>&1
python3 rerun.py merge ln >> v2c.log 2>&1
ARCHS=bn python3 train_norm.py >> v2c.log 2>&1
python3 rerun.py merge bn >> v2c.log 2>&1
echo LANE_A_DONE >> v2c.log
