"""Read the comparison runs from W&B (read-only) and print 20-iteration averages and warnings.
Runs named mideval_* hold the noise-free evaluations made by tools/mid_eval.sh; they are printed as one table at the end.
Usage: PYTHONPATH=<folder with wandb> python3 tools/wandb_watch.py [--at 45000,45100] [--rewards]"""
import argparse, math, time, numpy as np, wandb
p = argparse.ArgumentParser(); p.add_argument('--project', default='quadruped_capstone/as2rebot-low'); p.add_argument('--at'); p.add_argument('--rewards', action='store_true'); a = p.parse_args()
KEYS = [('support', 'Force/support_ratio'), ('ep_len', 'Train/mean_episode_length'), ('fail/1k', 'Reset/failures_per_1000_env_steps'), ('vx_rmse', 'Tracking/vx_rmse_m_s'), ('vx_mean', 'Tracking/vx_mean_m_s'),
        ('yaw_rmse', 'Tracking/yaw_rmse_rad_s'), ('EE_mm', 'EE/position_mean_m'), ('EE95_mm', 'EE/position_p95_m'), ('leg', 'RewardTotal/leg_before_div100'), ('arm', 'RewardTotal/arm_before_div100')]
RUNS = sorted(wandb.Api(timeout=60).runs(a.project), key=lambda r: r.created_at)
for run in [r for r in RUNS if not r.name.startswith('mideval_')]:
    rows = list(run.scan_history(page_size=2000)); x = np.array([r.get('iteration', r['_step']) for r in rows], float)
    if len(x) < 2: print(run.name, run.state, 'no data yet'); continue
    get = lambda k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in rows])
    first = int(x[0]); n = int(x[-1]) - first + 1; age = time.time() - (rows[-1].get('_timestamp') or time.time())
    print('\n== %s [%s] iteration %d (%d done), last record %.0f min ago' % (run.name, run.state, x[-1], n, age / 60))
    marks = [int(v) for v in a.at.split(',')] if a.at else sorted({first + d for d in (0, 30, 60, 100, 200, 400, 600, 1000, 1500, 2000, 3000, 4000) if d < n} | {int(x[-1])})
    print('%7s' % 'iter' + ''.join('%9s' % s for s, _ in KEYS)); data = {k: get(k) for _, k in KEYS}
    def mean(v, m):
        i = int(np.argmin(abs(x - m))); w = v[max(0, i - 20):i + 21]; return np.nanmean(w) if np.isfinite(w).any() else np.nan
    for m in marks: print('%7d' % m + ''.join('%9.4g' % (mean(data[k], m) * (1000 if s.endswith('_mm') else 1)) for s, k in KEYS))
    s, warn = data['Force/support_ratio'], []
    if np.nanmin(s) < .8: warn.append('support ratio below 0.8 at iteration %d' % x[np.nanargmin(s)])
    if n > 600 and mean(data['Reset/failures_per_1000_env_steps'], x[-1]) > 1: warn.append('failures above 1')
    if n > 300 and mean(data['Train/mean_episode_length'], x[-1]) < 100: warn.append('episode length has not recovered')
    if not all(np.isfinite(v[-1]) for v in data.values()): warn.append('missing or NaN value')
    if run.state == 'running' and age > 900: warn.append('no new record for %.0f min' % (age / 60))
    if len(set(np.diff(x))) != 1: warn.append('gaps or repeats in iterations: %s' % sorted(set(np.diff(x)))[:4])
    k = x >= first + 60                              # the first iterations contain the start-up of all robots
    if k.sum() >= 200:
        b = k.sum() // 20; t = np.arange(b) * .02
        for name, key in (('vx_rmse', 'Tracking/vx_rmse_m_s'), ('yaw_rmse', 'Tracking/yaw_rmse_rad_s'), ('EE_mean', 'EE/position_mean_m'), ('leg reward', 'RewardTotal/leg_before_div100')):
            y = data[key][k][:b * 20].reshape(b, 20).mean(1); c, cov = np.polyfit(t, y, 1, cov=True)
            print('   trend %-10s %+.1f%% +- %.1f%% per 1000 iterations' % (name, 100 * c[0] / y[0], 100 * cov[0, 0] ** .5 / abs(y[0])))
    ts = get('_timestamp'); print('seconds per iteration %.2f' % ((ts[-1] - ts[0]) / (len(ts) - 1)))
    print('min support %.3f, warnings: %s' % (np.nanmin(s), '; '.join(warn) or 'none'))
    if a.rewards:
        early, late = x[0] + 80, x[-1]
        items = [(k, mean(get(k), early), mean(get(k), late)) for k in sorted(rows[-1]) if k.startswith('RewardWeighted/')]
        for k, u, v in sorted(items, key=lambda t: -abs(t[2] - t[1])): 
            if max(abs(u), abs(v)) > 1e-3: print('   %-36s %8.4f -> %8.4f' % (k[15:], u, v))
MID = [('fwd0.4', 'forward_0.4/air/vx'), ('back0.4', 'backward_0.4/air/vx'), ('turn0.6', 'turn_0.6/air/yaw'), ('EEair', 'forward_0.4/air/ee_mm'), ('EEfloor', 'forward_0.4/floor/ee_mm'), ('EEstand', 'stand/floor/ee_mm'),
       ('pitch', 'forward_0.4/floor/pitch_deg'), ('h_floor', 'forward_0.4/floor/height_m'), ('stFL', 'stand/air/contact_FL'), ('stRR', 'stand/air/contact_RR'), ('flFL', 'stand/floor/contact_FL'), ('flRR', 'stand/floor/contact_RR')]
mid = [r for r in RUNS if r.name.startswith('mideval_')]
if mid:
    print('\n== noise-free evaluation of saved checkpoints (speed for 0.4 m/s and 0.6 rad/s commands, EE error mm, standing foot contact %; fall = worst case %)')
    print('%-24s %6s %5s' % ('run', 'iter', 'fall') + ''.join('%8s' % s for s, k in MID if k))
    for run in mid:
        for r in sorted(run.scan_history(), key=lambda r: r.get('iteration', 0)):
            if r.get('iteration') is None: continue
            fall = max([v for k, v in r.items() if k.endswith('/fall_pct') and v is not None] or [float('nan')])
            print('%-24s %6d %5.0f' % (run.name[8:], r['iteration'], fall) + ''.join('%8.3g' % (float('nan') if r.get(k) is None else r[k]) for s, k in MID if k))
