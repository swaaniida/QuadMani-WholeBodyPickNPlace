# usage: fareval.sh ITER ; far-goal test policy at ITER: posture and J2 against distance (delay 0), then fixed conditions (delay 1, seeds 1-2)
S=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad; W=/data/team/users/suhwan/vbc-as2piper; N=V4far14_$1; O=$S/far14/$1; mkdir -p $O
(cd /tmp; WANDB_DIR=/tmp PYTHONPATH=$W/low-level-as2piper-head-orin-deploy/.wandb_deps timeout 40 python3 $S/getck.py $S/far14 $N.pt >/dev/null 2>&1); C=$(find $S/far14 -name $N.pt -not -path '*/s?/*' | head -1); [ -n "$C" ] || { echo none; exit 1; }; sha256sum $C | cut -c1-16; cp -L $C $S/ck1000/x/
ev() { ( cd $W/low-level-as2rebot; source /dev/stdin <<<"$(head -2 $S/sag.sh | sed 's/; date +%T//')"; mkdir -p $O/$2/s$3; cp -L $1 $O/$2/s$3/; timeout 85 python3 -m as2rebot.run --mode evaluate --device cpu --delay 1 --seed $3 --checkpoint $O/$2/s$3/$(basename $1) > $O/$2/s$3.log 2>&1 ); }
B=$(find $S/ck1000/x -name V4_$1.pt | head -1)
bash $S/reach7.sh $N 2>&1 | grep distance | grep 'side  0' > $O/reach.txt & for s in 1 2; do ev $C far $s & ev $B base $s & done; wait
cat $O/reach.txt; for k in far base; do n=$([ $k = far ] && echo $N || echo V4_$1); python3 $S/delaysum.py $O/$k $n; done
