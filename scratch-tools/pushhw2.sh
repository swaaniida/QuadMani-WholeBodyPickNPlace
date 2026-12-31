set -eu; umask 0002; cd /data/team/users/suhwan/vbc-as2piper/github-export-tools/publish-20261229; export GIT_CEILING_DIRECTORIES=/data/team/users/suhwan/vbc-as2piper/github-export-tools GIT_TERMINAL_PROMPT=0 GIT_INDEX_FILE=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad/idx_hw2
B=refs/heads/feat/as2rebot-heightfield; H=$(timeout 30 git ls-remote origin $B | cut -f1); case $H in 65d6a05b*) ;; *) echo "unexpected remote head $H"; exit 1;; esac
rm -f $GIT_INDEX_FILE; git read-tree $H; X=low-level/vbc-as2piper/workspace-current/low-level-as2rebot; R=/data/team/users/suhwan/vbc-as2piper/low-level-as2rebot
for f in as2rebot/configs.py tests/test_hardware.py; do b=$(git hash-object -w $R/$f); git update-index --add --cacheinfo 100644,$b,$X/$f; done
T=$(git write-tree); C=$(git commit-tree $T -p $H -m "Use documented arm gains for these motors: 120/5 and 30/2, stiffness .35 to 2 times" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>")
git diff --stat $H $C; timeout 60 git push origin $C:$B 2>&1 | tail -2; echo "commit $C"; timeout 30 git ls-remote origin $B
