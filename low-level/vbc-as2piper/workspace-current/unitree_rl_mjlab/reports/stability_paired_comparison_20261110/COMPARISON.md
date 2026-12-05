# Paired AS2 stability comparison

Each robot is evaluated with its own final policy checkpoint. Paired groups require matching seed, commands, repeat count, duration, terrain, initialization randomization, and measurement timing.

This comparison contains one training seed/run per robot. Since each robot uses its own policy, observed differences combine hardware/model and learned-policy effects; they do not isolate a causal hardware effect and should not be used to rank hardware intrinsically.

Survival and command execution are separate: survival counts official termination-free trials; translation achievement is the mean velocity projection along the commanded XY vector divided by commanded speed squared (1.0 means matching average commanded translation). This does not certify full trajectory tracking.

The push protocol applies the same instantaneous Δv in world coordinates to both robots. It is the same kinematic disturbance, not the same force or impulse; the heavier loaded robot therefore receives a larger equivalent translational impulse. Raw peak foot force (N) and force divided by body weight are both reported. Larger raw force alone is not interpreted as poorer stability.

The loaded branch models PiPER+UMI as a fixed payload with arm joints held at 0 rad; its visual arm geometry is evaluation-only and has no arm collision geometry. Moving-arm interaction, object contact, and payload flexibility are outside this comparison.

Flat stand load distribution uses raw saved foot force after the 4 s measurement start. Front/rear fractions are mean per-sample sums of absolute vertical foot forces divided by the total absolute vertical force. CoM is the saved mass-weighted CoM minus root position: both world-relative and quaternion-rotated body-relative mean offsets are shown. These describe static load shift and are not a formal stability margin.

Groups with any `opt.ccd_iterations` warning are marked diagnostic and excluded from definitive comparisons. For the supplied prior loaded results, rough (4386 warnings) and slope (121) are diagnostic only; stairs and flat groups remain eligible if the paired AS2 run is warning-free.

| Group | Case | Robot | Survival | XY RMSE | Yaw RMSE | XY projection ratio | Yaw achievement ratio | Actual vx/vy/yaw | Worst tilt° | Slip m/s | Torque sat. | Peak foot N / BW | CCD warnings |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| flat | stand | loaded | 8/8 | 0.000 | 0.000 | — | — | 0.000/0.000/0.000 | 0.30 | 0.000 | 0.0000 | 69.4 / 0.303 | 0 |
| flat | stand | as2 | 8/8 | 0.000 | 0.000 | — | — | -0.000/0.000/-0.000 | 0.34 | 0.000 | 0.0000 | 49.4 / 0.286 | 0 |
| flat | forward_0p3 | loaded | 8/8 | 0.039 | 0.027 | 0.931 | — | 0.279/-0.002/0.010 | 1.56 | 0.026 | 0.0000 | 168.3 / 0.735 | 0 |
| flat | forward_0p3 | as2 | 8/8 | 0.044 | 0.058 | 0.922 | — | 0.277/-0.012/0.001 | 1.31 | 0.024 | 0.0000 | 122.2 / 0.706 | 0 |
| flat | forward_0p8 | loaded | 8/8 | 0.104 | 0.045 | 0.891 | — | 0.713/-0.005/0.020 | 1.79 | 0.062 | 0.0000 | 244.4 / 1.068 | 0 |
| flat | forward_0p8 | as2 | 8/8 | 0.097 | 0.048 | 0.905 | — | 0.724/-0.003/0.016 | 0.94 | 0.071 | 0.0000 | 241.1 / 1.393 | 0 |
| flat | forward_1p5 | loaded | 8/8 | 0.171 | 0.048 | 0.900 | — | 1.351/-0.025/0.023 | 2.24 | 0.127 | 0.0000 | 393.2 / 1.718 | 0 |
| flat | forward_1p5 | as2 | 8/8 | 0.201 | 0.060 | 0.885 | — | 1.327/0.015/-0.006 | 1.86 | 0.126 | 0.0000 | 281.9 / 1.629 | 0 |
| flat | backward_0p5 | loaded | 8/8 | 0.095 | 0.033 | 0.819 | — | -0.409/0.012/-0.009 | 1.75 | 0.047 | 0.0000 | 160.8 / 0.703 | 0 |
| flat | backward_0p5 | as2 | 8/8 | 0.111 | 0.060 | 0.801 | — | -0.401/-0.024/-0.002 | 1.92 | 0.047 | 0.0000 | 177.6 / 1.027 | 0 |
| flat | lateral_0p5 | loaded | 8/8 | 0.149 | 0.028 | 0.726 | — | 0.044/0.363/-0.015 | 3.01 | 0.047 | 0.0000 | 176.1 / 0.770 | 0 |
| flat | lateral_0p5 | as2 | 8/8 | 0.182 | 0.042 | 0.655 | — | 0.042/0.327/0.004 | 2.35 | 0.037 | 0.0000 | 156.6 / 0.905 | 0 |
| flat | yaw_0p6 | loaded | 8/8 | 0.029 | 0.107 | — | 0.826 | 0.023/-0.002/0.496 | 2.21 | 0.022 | 0.0000 | 160.4 / 0.701 | 0 |
| flat | yaw_0p6 | as2 | 8/8 | 0.060 | 0.082 | — | 0.876 | 0.016/-0.041/0.526 | 1.63 | 0.017 | 0.0000 | 117.3 / 0.678 | 0 |
| flat | diagonal | loaded | 8/8 | 0.106 | 0.088 | 0.863 | 0.721 | 0.461/0.210/0.216 | 2.42 | 0.042 | 0.0000 | 177.6 / 0.776 | 0 |
| flat | diagonal | as2 | 8/8 | 0.131 | 0.099 | 0.855 | 0.702 | 0.473/0.182/0.211 | 1.73 | 0.050 | 0.0000 | 182.5 / 1.054 | 0 |
| flat | friction_0p3 | loaded | 8/8 | 0.061 | 0.037 | 0.903 | — | 0.452/-0.006/0.016 | 1.75 | 0.041 | 0.0000 | 199.5 / 0.872 | 0 |
| flat | friction_0p3 | as2 | 8/8 | 0.066 | 0.055 | 0.903 | — | 0.452/-0.011/0.008 | 1.22 | 0.049 | 0.0000 | 171.9 / 0.993 | 0 |
| flat | friction_1p6 | loaded | 8/8 | 0.074 | 0.033 | 0.876 | — | 0.438/-0.004/0.011 | 1.33 | 0.052 | 0.0000 | 157.3 / 0.687 | 0 |
| flat | friction_1p6 | as2 | 8/8 | 0.095 | 0.053 | 0.836 | — | 0.418/-0.005/-0.001 | 1.66 | 0.044 | 0.0000 | 105.4 / 0.609 | 0 |
| flat | push_lateral_0p5 | loaded | 8/8 | 0.082 | 0.040 | 0.896 | — | 0.448/0.000/0.013 | 4.31 | 0.039 | 0.0000 | 242.2 / 1.059 | 0 |
| flat | push_lateral_0p5 | as2 | 8/8 | 0.090 | 0.054 | 0.891 | — | 0.445/-0.005/0.009 | 3.95 | 0.042 | 0.0000 | 204.4 / 1.181 | 0 |
| flat | push_pitch_0p52 | loaded | 8/8 | 0.066 | 0.037 | 0.897 | — | 0.449/-0.007/0.011 | 1.68 | 0.038 | 0.0000 | 200.8 / 0.878 | 0 |
| flat | push_pitch_0p52 | as2 | 8/8 | 0.073 | 0.054 | 0.886 | — | 0.443/-0.011/0.007 | 1.42 | 0.039 | 0.0000 | 170.2 / 0.984 | 0 |
| flat | stress_friction_0p15 | loaded | 8/8 | 0.041 | 0.040 | 0.961 | — | 0.481/0.004/0.022 | 1.71 | 0.087 | 0.0000 | 191.9 / 0.839 | 0 |
| flat | stress_friction_0p15 | as2 | 8/8 | 0.056 | 0.054 | 0.942 | — | 0.471/-0.018/0.007 | 1.28 | 0.073 | 0.0000 | 148.4 / 0.858 | 0 |
| flat | stress_push_lateral_1p0 | loaded | 8/8 | 0.124 | 0.047 | 0.892 | — | 0.446/0.009/0.016 | 5.66 | 0.042 | 0.0000 | 340.3 / 1.487 | 0 |
| flat | stress_push_lateral_1p0 | as2 | 8/8 | 0.131 | 0.061 | 0.887 | — | 0.443/0.004/0.012 | 5.99 | 0.044 | 0.0000 | 364.7 / 2.108 | 0 |
| flat_limits | forward_2p0 | loaded | 8/8 | 1.999 | 0.042 | 0.001 | — | 0.001/-0.014/0.002 | 3.79 | 0.015 | 0.0000 | 157.8 / 0.690 | 0 |
| flat_limits | forward_2p0 | as2 | 8/8 | 2.014 | 0.034 | -0.007 | — | -0.013/-0.012/0.005 | 2.23 | 0.017 | 0.0000 | 146.1 / 0.845 | 0 |
| flat_limits | backward_1p0 | loaded | 8/8 | 0.136 | 0.043 | 0.876 | — | -0.876/-0.026/-0.001 | 2.54 | 0.078 | 0.0000 | 261.9 / 1.144 | 0 |
| flat_limits | backward_1p0 | as2 | 8/8 | 0.126 | 0.068 | 0.897 | — | -0.897/-0.010/0.008 | 1.81 | 0.089 | 0.0000 | 240.1 / 1.388 | 0 |
| flat_limits | lateral_1p0 | loaded | 8/8 | 0.209 | 0.056 | 0.807 | — | 0.044/0.807/-0.032 | 2.69 | 0.078 | 0.0000 | 303.7 / 1.327 | 0 |
| flat_limits | lateral_1p0 | as2 | 8/8 | 0.164 | 0.048 | 0.860 | — | 0.033/0.860/-0.014 | 2.10 | 0.074 | 0.0000 | 335.3 / 1.938 | 0 |
| flat_limits | yaw_1p0 | loaded | 8/8 | 0.028 | 0.086 | — | 0.921 | -0.020/0.002/0.921 | 2.45 | 0.026 | 0.0000 | 168.5 / 0.737 | 0 |
| flat_limits | yaw_1p0 | as2 | 8/8 | 0.043 | 0.060 | — | 0.950 | 0.011/-0.032/0.950 | 1.27 | 0.027 | 0.0000 | 149.6 / 0.865 | 0 |
| flat_limits | fast_diagonal | loaded | 8/8 | 1.837 | 0.069 | -0.018 | 1.004 | -0.052/0.020/1.004 | 2.85 | 0.039 | 0.0000 | 170.0 / 0.743 | 0 |
| flat_limits | fast_diagonal | as2 | 8/8 | 1.828 | 0.045 | -0.014 | 1.001 | -0.027/-0.004/1.001 | 2.87 | 0.044 | 0.0000 | 142.3 / 0.822 | 0 |
| rough | stand | loaded | 8/8 | 0.001 | 0.004 | — | — | -0.001/-0.001/0.003 | 3.93 | 0.002 | 0.0000 | 90.8 / 0.397 | 4386 (diagnostic) |
| rough | stand | as2 | 8/8 | 0.001 | 0.003 | — | — | 0.000/-0.001/0.003 | 2.75 | 0.001 | 0.0000 | 72.4 / 0.418 | 4477 (diagnostic) |
| rough | forward_0p3 | loaded | 8/8 | 0.271 | 0.267 | 0.370 | — | 0.111/0.008/0.037 | 32.00 | 0.115 | 0.0000 | 333.6 / 1.458 | 4386 (diagnostic) |
| rough | forward_0p3 | as2 | 8/8 | 0.279 | 0.244 | 0.276 | — | 0.083/0.000/0.035 | 20.75 | 0.119 | 0.0000 | 252.7 / 1.460 | 4477 (diagnostic) |
| rough | forward_0p8 | loaded | 6/8 | 0.436 | 0.322 | 0.561 | — | 0.449/-0.007/-0.003 | 32.04 | 0.183 | 0.0000 | 383.4 / 1.675 | 4386 (diagnostic) |
| rough | forward_0p8 | as2 | 8/8 | 0.408 | 0.241 | 0.606 | — | 0.485/-0.005/-0.013 | 14.17 | 0.157 | 0.0000 | 309.6 / 1.789 | 4477 (diagnostic) |
| rough | yaw_0p6 | loaded | 8/8 | 0.169 | 0.300 | — | 0.622 | 0.002/0.027/0.373 | 12.86 | 0.119 | 0.0000 | 258.5 / 1.130 | 4386 (diagnostic) |
| rough | yaw_0p6 | as2 | 8/8 | 0.156 | 0.354 | — | 0.547 | -0.001/0.015/0.328 | 12.15 | 0.110 | 0.0000 | 222.0 / 1.283 | 4477 (diagnostic) |
| slope | stand | loaded | 8/8 | 0.000 | 0.000 | — | — | 0.000/0.000/-0.000 | 0.30 | 0.000 | 0.0000 | 77.2 / 0.337 | 121 (diagnostic) |
| slope | stand | as2 | 8/8 | 0.000 | 0.000 | — | — | -0.000/-0.000/0.000 | 0.34 | 0.000 | 0.0000 | 57.1 / 0.330 | 120 (diagnostic) |
| slope | forward_0p3 | loaded | 8/8 | 0.214 | 0.062 | 1.330 | — | 0.399/-0.001/-0.003 | 16.29 | 0.062 | 0.0000 | 297.6 / 1.300 | 121 (diagnostic) |
| slope | forward_0p3 | as2 | 8/8 | 0.153 | 0.113 | 1.174 | — | 0.352/-0.053/-0.013 | 17.18 | 0.052 | 0.0000 | 278.2 / 1.608 | 120 (diagnostic) |
| slope | forward_0p8 | loaded | 8/8 | 0.312 | 0.092 | 1.281 | — | 1.025/0.092/-0.009 | 15.63 | 0.151 | 0.0000 | 377.0 / 1.647 | 121 (diagnostic) |
| slope | forward_0p8 | as2 | 8/8 | 0.241 | 0.131 | 1.203 | — | 0.962/-0.044/-0.022 | 16.14 | 0.162 | 0.0000 | 367.4 / 2.123 | 120 (diagnostic) |
| slope | yaw_0p6 | loaded | 8/8 | 0.031 | 0.108 | — | 0.825 | 0.024/-0.003/0.495 | 2.36 | 0.021 | 0.0000 | 175.3 / 0.766 | 121 (diagnostic) |
| slope | yaw_0p6 | as2 | 8/8 | 0.060 | 0.083 | — | 0.875 | 0.017/-0.041/0.525 | 1.70 | 0.017 | 0.0000 | 127.2 / 0.735 | 120 (diagnostic) |
| stairs | stand | loaded | 8/8 | 0.000 | 0.000 | — | — | 0.000/0.000/0.000 | 0.30 | 0.000 | 0.0000 | 69.4 / 0.303 | 0 |
| stairs | stand | as2 | 8/8 | 0.000 | 0.000 | — | — | -0.000/0.000/-0.000 | 0.34 | 0.000 | 0.0000 | 49.5 / 0.286 | 0 |
| stairs | forward_0p3 | loaded | 8/8 | 0.096 | 0.047 | 1.136 | — | 0.341/-0.011/0.003 | 6.62 | 0.037 | 0.0000 | 217.8 / 0.952 | 0 |
| stairs | forward_0p3 | as2 | 8/8 | 0.076 | 0.063 | 1.069 | — | 0.321/-0.014/0.006 | 6.56 | 0.032 | 0.0000 | 166.1 / 0.960 | 0 |
| stairs | forward_0p8 | loaded | 8/8 | 0.121 | 0.061 | 1.041 | — | 0.833/-0.029/0.009 | 7.10 | 0.087 | 0.0000 | 313.5 / 1.370 | 0 |
| stairs | forward_0p8 | as2 | 8/8 | 0.112 | 0.060 | 1.029 | — | 0.823/-0.005/0.011 | 7.42 | 0.094 | 0.0000 | 273.6 / 1.581 | 0 |
| stairs | yaw_0p6 | loaded | 8/8 | 0.029 | 0.107 | — | 0.826 | 0.023/-0.002/0.496 | 2.20 | 0.022 | 0.0000 | 160.5 / 0.701 | 0 |
| stairs | yaw_0p6 | as2 | 8/8 | 0.060 | 0.082 | — | 0.876 | 0.017/-0.041/0.526 | 1.63 | 0.017 | 0.0000 | 117.3 / 0.678 | 0 |

## Pair validation

- flat: paired
- flat_limits: paired
- rough: paired
- slope: paired
- stairs: paired

## Flat stand load distribution

| Robot | Front Fz fraction | Rear Fz fraction | Mean CoM-root world xyz (m) | Mean CoM-root body xyz (m) | Samples |
|---|---:|---:|---|---|---:|
| loaded | 0.5658 | 0.4342 | 0.0290/0.0017/0.0478 | 0.0288/0.0013/0.0479 | 5608 |
| as2 | 0.4785 | 0.5215 | -0.0071/0.0016/-0.0172 | -0.0071/0.0017/-0.0172 | 5608 |

Command achievement must be read independently from survival. For example, a high survival fraction with translation projection near zero means the robot remained upright while failing to perform the requested translation.

## Artifacts

- `comparison.csv`: one row per robot, group, and command.
- `stand_load_distribution.csv`: flat stand front/rear load and CoM offsets.
- `comparison.json`: paired configuration checks and structured results.
- Each group is paired only when the recorded evaluation settings match exactly. Checkpoint paths and hashes are recorded for provenance; the policies are intentionally different.
