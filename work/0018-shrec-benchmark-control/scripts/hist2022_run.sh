#!/bin/bash
# one commit: score eco (three file versions) and fluid with the late-2022 env
c=$1
cd /root/.cache/mlpipe-scratch/bench
when=$(git -C /home/user/shrec log -1 --format=%ad --date=short $c)
if [[ ! -d hist/$c/shrec ]]; then echo "{\"commit\": \"$c\", \"date\": \"$when\", \"error\": \"no shrec/ package\"}"; exit; fi
line=$(PYTHONPATH=$PWD/hist/$c OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 timeout 1500 env2022/bin/python /home/user/mlpipe/work/0018-shrec-benchmark-control/scripts/hist2022_eval.py $c fluid=/home/user/shrec/benchmarks/data eco@374=/home/user/shrec/benchmarks/data eco@179=datahist/16c80f7 eco@3000=datahist/ccb2ca0 2>/dev/null | tail -1)
echo "${line:-{\"commit\": \"$c\", \"error\": \"timeout or crash\"}} $when"
