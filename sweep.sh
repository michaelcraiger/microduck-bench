#!/bin/zsh
# Every available older Opus, 3 replicates of 6 versions, 6 loops at a time.
P=../microduck_rl/.venv/bin/python
for r in 1 2 3; do for m in 4-5 4-6 4-7 4-8 5 5-5; do echo "$r 6 claude-opus-$m"; done; done |
  xargs -P 6 -L 1 zsh -c 'nice -n 5 '$P' claude_arm.py $1 $2 $3 > runs_$3_$1.out 2>&1 || echo "FAILED $3 $1"' _
