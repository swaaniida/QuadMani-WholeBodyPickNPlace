Fixed before the main runs (2026-12-31 22:2x KST). Smoke run of 144 robots seen (air goals only).
J = leg reward + mix * arm reward per step, ground goals (<0.2 m), own command mix. Slope = dJ/d(real pitch) from a fit over robots, +-4 deg around the unshifted policy. SE by bootstrap over robots, 2 seeds.
1. Past the optimum (pushed there by learning): HW2 slope at its own pose < 0 by 2.5 SE, in both shift methods.
2. Optimum moved by hardware: same policy on both hardwares, slope(HW2 hw) - slope(V4 hw) > 0 by 2.5 SE for both policies. Size in deg = difference / curvature of the pitch cost (.0209 per deg^2).
3. Weight weak: non-pitch terms push forward at HW2's pose by 2.5 SE and the balance error = push / .0209 is >= 1.5 deg.
Otherwise: not separable.
Thu Dec 31 22:34:00 KST 2026 later runs use 50 robots per group, 1000 steps (time only, no result seen)
Thu Dec 31 22:41:11 KST 2026 seen: HH_obs_s1, VV_obs_s1
Added 22:51 after seeing HH_obs_s1, VV_obs_s1 (before any act run or swapped-hardware run):
- The obs fit has its top at the policy's own pose in both policies (nonpitch curvature 3x the pitch cost); act (leg-target shift) is the primary method, obs is reported with its limit.
- Terms split: pose terms = pitch_excess, arm_limit, base_height, arm tracking; the rest = gait terms.
- Balance pose = own pitch + (sum of pushes)/(pitch-cost curvature), for all terms and for pose terms only. If HW2 is at or past it and V4 is short of it, neither "weight weak by hardware" nor "optimum moved": a fourth outcome, V4 below the common optimum.
- Forward and backward one-sided differences are reported next to the fit.
Thu Dec 31 23:00:37 KST 2026 by mistake 4 runs at once 22:53-23:00; the 2 duplicates were stopped
Thu Dec 31 23:04:49 KST 2026 seen: HV/VH_obs_s1, HH/VV_act_s1
Thu Dec 31 23:10:01 KST 2026 one-sided: HW2 reward nearly flat from ~8 to 12 deg, falls steeply beyond; V4 the reverse. Seen before act s2, HV/VH act, H22/H16.
Thu Dec 31 23:37:51 KST 2026 seen all but H22/H16 act
Thu Dec 31 23:51:47 KST 2026 seen all
2026-12-31 23:59 Near goal (25 cm high, 35 cm ahead), fixed before the runs; smoke run of 30 robots seen (pitch 12 and body height .238 at the own pose).
Primary: act shift, flat nominal robot, sampled actions, mean of 0 / 0.4 / 0.8 m/s. Compare own pose with the pose nearest the reference 6.4 deg.
"No reward asks for the lean" = J rises by more than 2.5 SE when leaning back and terms that fall sum to less than the pitch gain. Falling terms are listed when below -2.5 SE.
Check with the obs shift and with training conditions (terrain, randomisation, pushes).
Fri Jan  1 00:13:32 KST 2027 seen nHH_act, nVV_act
