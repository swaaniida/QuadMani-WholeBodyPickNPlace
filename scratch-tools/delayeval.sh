# usage: delayeval.sh FILE.pt OUTDIR
S=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad; W=/data/team/users/suhwan/vbc-as2piper
(cd /tmp; WANDB_DIR=/tmp PYTHONPATH=$W/low-level-as2piper-head-orin-deploy/.wandb_deps timeout 40 python3 $S/getck.py $S/$2 $1 >/dev/null 2>&1); C=$(find $S/$2 -name $1 -not -path '*/s?/*'|head -1); [ -n "$C" ] || { echo "no checkpoint"; exit 1; }; sha256sum $C | cut -c1-16
cd $W/low-level-as2rebot; source /dev/stdin <<<"$(head -2 $S/sag.sh | sed 's/; date +%T//')"
for s in 1 2 3 4 5 6; do mkdir -p $S/$2/s$s; cp -L $C $S/$2/s$s/$1; timeout 85 python3 -m as2rebot.run --mode evaluate --device cpu --delay 1 --seed $s --checkpoint $S/$2/s$s/$1 > $S/$2/s$s.log 2>&1 & done; wait
E=${1%.pt}; python3 $S/delaysum.py $S/$2 $E
