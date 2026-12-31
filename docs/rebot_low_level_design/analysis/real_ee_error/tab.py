import sys, torch, numpy as np
print('%-26s %-6s %-5s %4s %6s %6s %6s %6s | %5s %5s %5s | %6s %5s %5s %5s' % ('case', 'cmd', 'goal', 'fall', 'mean', 'se', 'p95', 'bias', 'x', 'y', 'z', 'belief', 'wob', 'vx', 'cont'))
rows = {}
for f in sys.argv[1:]:
    d = torch.load(f); x = d['log'].numpy(); fell = d['fell'].numpy()
    for i, (n, c, g, r) in enumerate(d['cases']): rows.setdefault((n, c, 'air' if g < 4 else 'floor'), []).append((fell[i], x[:, i], g))
for k, v in rows.items():
    ok = [a for f, a, g in v if not f]
    if not ok: print('%-26s %-6s %-5s 100%%' % k); continue
    n = len(ok); e = [1e3 * a[a[:, 3] > 0, :3] for a in ok]; m = np.array([np.linalg.norm(a, axis=1).mean() for a in e]); b = np.array([a.mean(0) for a in e])
    print('%-26s %-6s %-5s %3.0f%% %6.1f %6.1f %6.1f %6.1f | %5.1f %5.1f %5.1f | %6.1f %5.1f %5.2f %5.2f' % (*k, 100 * np.mean([f for f, _, _ in v]), m.mean(), m.std() / len(m) ** .5, np.quantile(np.concatenate([np.linalg.norm(a, axis=1) for a in e]), .95), np.linalg.norm(b, axis=1).mean(), *b.mean(0),
          1e3 * np.mean([a[:, 4].mean() for a in ok]), np.mean([np.sqrt(((a - a.mean(0)) ** 2).sum(1).mean()) for a in e]), np.mean([a[:, 5].mean() for a in ok]), np.mean([a[:, 6].mean() for a in ok])))
