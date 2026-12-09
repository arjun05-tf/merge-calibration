#!/bin/sh
# resumable: every step skips outputs that already exist
python3 rerun.py merge main >> v2.log 2>&1
python3 rerun.py merge follow >> v2.log 2>&1
python3 rerun.py train >> v2.log 2>&1
python3 rerun.py merge lr >> v2.log 2>&1
python3 rerun.py merge ln >> v2.log 2>&1
python3 rerun.py merge bn >> v2.log 2>&1
echo ALLDONE >> v2.log
