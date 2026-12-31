#!/bin/bash
# render each scene for four policies (10 fps, 8 s), then join them 2x2; at most 6 renderers at once
cd $V; rm -f out/*; L=$V/osmesa/usr/lib/x86_64-linux-gnu; export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while IFS=';' read -r out npz case label; do printf '%s\0' "roll/$npz.npz" "$case" "$label" "out/$out.mp4"; done <<'L' |
stand_floor_0;W_50000;stand|floor;W 5000 it (from PiPER policy)
stand_floor_1;C_5000;stand|floor;C 5000 it (from scratch)
stand_floor_2;piper;stand|floor;PiPER policy, before training
stand_floor_3;G1;stand|floor;G 1600 it (small CPU test)
early_fall_0;C_1000;forward_0.4|floor;C 1000 it, walking 0.4 m/s
early_fall_1;B0_1000;forward_0.4|floor;B0 1000 it, walking 0.4 m/s
early_fall_2;C_5000;forward_0.4|floor;C 5000 it, walking 0.4 m/s
early_fall_3;W_50000;forward_0.4|floor;W 5000 it, walking 0.4 m/s
turn_0;piper;turn_0.6|air;PiPER policy, before training
turn_1;W_50000;turn_0.6|air;W 5000 it (from PiPER policy)
turn_2;C_5000;turn_0.6|air;C 5000 it (from scratch)
turn_3;B0_1000;turn_0.6|air;B0 1000 it (from scratch)
L
 PYTHONPATH=$W/mujoco_mount_compare/.deps MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=$L xargs -0 -n4 -P6 nice -n 5 python3 $V/render/panel.py
FF=$(python3 -c "import imageio_ffmpeg as f;print(f.get_ffmpeg_exe())")
for n in stand_floor early_fall turn; do
 $FF -y -loglevel error -i out/${n}_0.mp4 -i out/${n}_1.mp4 -i out/${n}_2.mp4 -i out/${n}_3.mp4 -filter_complex "xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0" -c:v libx264 -crf 23 -pix_fmt yuv420p -movflags +faststart -threads 2 out/$n.mp4
 $FF -y -loglevel error -ss 7.5 -i out/$n.mp4 -frames:v 1 out/$n.png; done; ls -la out | grep -v '_[0-3].mp4'
