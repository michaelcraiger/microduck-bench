P=../microduck_rl/.venv/bin/python
r(){ nice -n 5 $P fliprl.py $1 $2 $3 $4 runs/$5 "$6" > runs/$5.out 2>&1 || echo "FAILED $5"; }
for s in 1 2 3; do r model $s 1000 60 fr_model$s '{"utd":1}' & r twin $s 1000 60 fr_twin$s '{}' & r twin $s 1000 60 fr_twin1$s '{"utd":1}' & done; wait
for s in 1 2 3; do r ppo $s 30000 40 fr_ppo$s '{"ent":0.01,"plr":0.001}' & done; wait
$P fliprlscore.py runs/flip_all_scores.json 20000 90 runs/fr_*/*ep*.pt runs/flip080_*/v*.py
