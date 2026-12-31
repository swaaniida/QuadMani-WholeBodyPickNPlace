umask 0002; set -e; export GIT_CEILING_DIRECTORIES=/data/team/users/suhwan/vbc-as2piper/github-export-tools GIT_TERMINAL_PROMPT=0
cd /data/team/users/suhwan/vbc-as2piper/github-export-tools/publish-20261229; test -z "$(git status --short)"; git checkout -q feat/as2rebot-heightfield; T=low-level/vbc-as2piper/workspace-current/low-level-as2rebot
cp /data/team/users/suhwan/vbc-as2piper/low-level-as2rebot/as2rebot/evaluate.py $T/as2rebot/evaluate.py
git add $T; git diff --cached --stat; git commit -q -m "Evaluate checkpoints trained with --critic-state" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
timeout 50 git push -q origin feat/as2rebot-heightfield 2>&1 | tail -2; git rev-parse HEAD; timeout 30 git ls-remote https://github.com/swaaniida/QuadMani-WholeBodyPickNPlace.git refs/heads/feat/as2rebot-heightfield; git checkout -q feat/as2rebot-low-level
