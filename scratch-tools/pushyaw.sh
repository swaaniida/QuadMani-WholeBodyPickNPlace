set -eu; umask 0002; S=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad
cd /data/team/users/suhwan/vbc-as2piper/github-export-tools/publish-20261229; export GIT_CEILING_DIRECTORIES=/data/team/users/suhwan/vbc-as2piper/github-export-tools GIT_TERMINAL_PROMPT=0 GIT_INDEX_FILE=$S/yawpush.index
B=refs/heads/feat/as2rebot-heightfield; H=$(timeout 30 git ls-remote origin $B | cut -f1); case $H in e3f47021*) ;; *) echo "unexpected remote head $H"; exit 1;; esac
rm -f $GIT_INDEX_FILE; git read-tree $H; X=low-level/vbc-as2piper/workspace-current/low-level-as2rebot; R=$S/yawpush/$X
for f in as2rebot/configs.py as2rebot/run.py legged_gym/envs/manip_loco/as2_rebot_config.py legged_gym/envs/manip_loco/manip_loco.py legged_gym/envs/rewards/maniploco_rewards.py tests/test_yaw_avg.py; do
m=$(git ls-files -s $X/$f | cut -d' ' -f1); b=$(git hash-object -w $R/$f); git update-index --add --cacheinfo ${m:-100644},$b,$X/$f; done
T=$(git write-tree); C=$(git commit-tree $T -p $H -m "Add option yaw-avg: cost on the mean yaw rate error over .5 s, off by default" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>")
git diff --stat $H $C; git diff $H $C | grep -iE '^\+.*(token|password|secret|@gmail)' && exit 1; timeout 60 git push origin $C:$B 2>&1 | tail -2; echo "commit $C"; timeout 30 git ls-remote origin $B
