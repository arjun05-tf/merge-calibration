#!/bin/sh
export THREADS=1
python3 rerun.py merge follow >> v2b.log 2>&1
python3 rerun.py train >> v2b.log 2>&1
python3 rerun.py merge lr >> v2b.log 2>&1
python3 rerun.py merge ln >> v2b.log 2>&1
python3 rerun.py merge bn >> v2b.log 2>&1
echo ALLDONE >> v2b.log
