set -eu; umask 0002; cd /data/team/users/suhwan/vbc-as2piper/github-export-tools/publish-20261229; export GIT_CEILING_DIRECTORIES=/data/team/users/suhwan/vbc-as2piper/github-export-tools GIT_TERMINAL_PROMPT=0 GIT_INDEX_FILE=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad/idx_delay
case "558e2d7083c8fa5a29d2242107f4a05d2750652c" in 558e2d70*) ;; *) echo "unexpected remote head"; exit 1;; esac
rm -f $GIT_INDEX_FILE; git read-tree 558e2d7083c8fa5a29d2242107f4a05d2750652c; X=low-level/vbc-as2piper/workspace-current/low-level-as2rebot
for f in as2rebot/configs.py as2rebot/run.py tests/test_delay_from.py; do b=$(git hash-object -w /data/team/users/suhwan/vbc-as2piper/low-level-as2rebot/$f); git update-index --add --cacheinfo 100644,$b,$X/$f; done
T=$(git write-tree); C=$(git commit-tree $T -p 558e2d7083c8fa5a29d2242107f4a05d2750652c -m "Add an option for when the action delay starts" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>")
git diff --stat 558e2d7083c8fa5a29d2242107f4a05d2750652c $C; timeout 60 git push origin $C:refs/heads/feat/as2rebot-heightfield 2>&1 | tail -2; echo "commit $C"
timeout 30 git ls-remote origin refs/heads/feat/as2rebot-heightfield
