#!/usr/bin/env bash
S="$(cd "$(dirname "$0")/.." && pwd)"; cd $S; N="--mode native --orn 0.08 --ep 10 --seconds 20"; date
{ for f in 0 0.5; do for c in HW2c_3600 HW2kd_3600 V4d6k_8000; do for m in "" "$N"; do echo "${c}_f$f$( [ -n "$m" ] && echo _native) --fric $f $m --ckpt $S/hw2/ck/$c.pt"; done; done; [ $f = 0 ] && for m in "" "$N"; do echo "HW2c_3600_d0$( [ -n "$m" ] && echo _native) --delay 0 $m --ckpt $S/hw2/ck/HW2c_3600.pt"; done; done
for c in HW2_2600 HW2_3600 HW2kd_3200 V4_6000 V4_6800 V4d6k_6800; do for m in "" "$N"; do echo "${c}_t$( [ -n "$m" ] && echo _native) --seeds 1 $m --ckpt $S/hw2/ck/$c.pt"; done; done; } > hw2/jobs
wc -l hw2/jobs
xargs -P 6 -L 1 bash -c 'n=$0; bin/go2.sh "$@" > hw2/log/$n 2>&1 || echo "FAIL $n"' < hw2/jobs
date; ls hw2/out | grep -v "_smoke\|_check" | wc -l; grep -h "^RUN" hw2/log/* | cut -c1-90
