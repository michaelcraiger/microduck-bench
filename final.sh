P=../microduck_rl/.venv/bin/python
for s in 1 2 3; do for a in model twin; do nice -n 5 $P mbrl.py $s $a 1000 runs/rl_$a$s > runs/rl_$a$s.out 2>&1 || echo "FAILED $a $s" & done; done; wait
tail -qn1 runs/rl_*/log.jsonl
