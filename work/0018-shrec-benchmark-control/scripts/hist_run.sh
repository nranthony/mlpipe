#!/bin/zsh
# For each of the original author's commits (newest first): extract that version's
# `shrec/` package into scratch (the repo itself is not touched) and score it.
cd /root/.cache/mlpipe-scratch/bench
mkdir -p hist
: > hist_results.jsonl
for c in $(git -C /workspace/shrec log --author=williamgilpin --format=%h); do
  d=hist/$c
  if [[ ! -d $d/shrec ]]; then
    mkdir -p $d
    git -C /workspace/shrec archive $c shrec 2>/dev/null | tar -x -C $d 2>/dev/null
  fi
  when=$(git -C /workspace/shrec log -1 --format=%ad --date=short $c)
  if [[ ! -d $d/shrec ]]; then
    echo "{\"commit\": \"$c\", \"date\": \"$when\", \"error\": \"no shrec/ package at this commit\"}" >> hist_results.jsonl
    continue
  fi
  line=$(PYTHONPATH=$d timeout 400 uv run --no-sync --project /workspace/mlpipe python hist_eval.py $c "$@" 2>/dev/null | tail -1)
  echo "${line:-{\"commit\": \"$c\", \"error\": \"timeout or crash\"}} $when" >> hist_results.jsonl
done
echo finished
