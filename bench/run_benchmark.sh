#!/usr/bin/env bash
# Sweep N × strategy × element, write results to results/benchmark.csv
set -e
BIN=${1:-./build/mfpd}
mkdir -p results
OUT=results/benchmark.csv
echo "elem,strategy,N,pairs,cg_iters,L2err,maxNodalErr,total_ms,cg_ms,peakMB" > "$OUT"

for ELEM in quad tri; do
  for STRAT in PAMF FAMF TFA; do
    for N in 50 100 150 200; do
      # TFA host assembly is impractical beyond ~N=75; skip large TFA
      if [ "$STRAT" = "TFA" ] && [ "$N" -gt 75 ]; then continue; fi
      echo ">>> $ELEM $STRAT N=$N"
      "$BIN" --N "$N" --elem "$ELEM" --strategy "$STRAT" --quiet 2>/dev/null \
        | awk -v e="$ELEM" -v s="$STRAT" -v n="$N" '
            /strategy=/ {split($0,a," "); strat=a[1]}
            /CG iters/  {for(i=1;i<=NF;i++) if($i ~ /iters=/){split($i,b,"=");it=b[2]}}
            /L2 error/  {l2=$4; mne=$7}
            /timing/    {tot=$8}
            /peakMem/   {pk=$2}
            END{ gsub("strategy=","",strat);
                 printf "%s,%s,%d,%s,%s,%s,%s,%s,%s,%s\n",e,s,n,"?",it,l2,mne,tot,"?",pk }
          ' >> "$OUT" || echo "$ELEM,$STRAT,$N,FAILED,,,,," >> "$OUT"
    done
  done
done
echo "wrote $OUT"
column -t -s, "$OUT" || cat "$OUT"
