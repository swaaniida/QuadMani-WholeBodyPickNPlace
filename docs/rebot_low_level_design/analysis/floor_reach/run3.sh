cd /tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/e87b0d41-9ab8-43f3-9ca7-b934bd9045a0/scratchpad/ree/code; . ../env.sh
while pgrep -u suhwan -f 'xargs -P 4 -L 1 sh -c env' >/dev/null; do sleep 3; done
xargs -P 4 -L 1 sh -c 'env $0 timeout 600 python3 /tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/e87b0d41-9ab8-43f3-9ca7-b934bd9045a0/scratchpad/frm/fr3.py $1 /tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/e87b0d41-9ab8-43f3-9ca7-b934bd9045a0/scratchpad/frm/ck/$2.pt $3 $4 $5 $6 > $1.log 2>&1' < /tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/e87b0d41-9ab8-43f3-9ca7-b934bd9045a0/scratchpad/frm/jobs3.txt
echo ALLDONE3
