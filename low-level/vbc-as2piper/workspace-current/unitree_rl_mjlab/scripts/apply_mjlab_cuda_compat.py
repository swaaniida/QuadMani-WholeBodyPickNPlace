"""Apply the minimal Warp API/CUDA 12.2 compatibility patch to mjlab 1.2.0."""

from importlib.metadata import version
from pathlib import Path

import mjlab.sim.sim as sim_module
import mujoco_warp._src.sensor as sensor_module


if version("mjlab") != "1.2.0" or version("mujoco-warp") != "3.6.0":
  raise SystemExit("Expected mjlab==1.2.0 and mujoco-warp==3.6.0")

path = Path(sim_module.__file__)
source = path.read_text()

old_driver = "driver_ver = wp.context.runtime.driver_version"
new_driver = "driver_ver = self.wp_device.runtime.driver_version"
if old_driver in source:
  source = source.replace(old_driver, new_driver, 1)
elif new_driver not in source:
  raise SystemExit(f"Could not find expected driver-version expression in {path}")

old_model = "self._wp_model = mjwarp.put_model(self._mj_model)"
new_model = """self._wp_model = mjwarp.put_model(self._mj_model)
      if not wp.is_conditional_graph_supported():
        self._wp_model.opt.graph_conditional = False"""
extra_conditional = "\n      if not wp.is_conditional_graph_supported():\n        self._wp_model.opt.graph_conditional = False"
while extra_conditional + extra_conditional in source:
  source = source.replace(extra_conditional + extra_conditional, extra_conditional)
if new_model in source:
  pass
elif old_model in source:
  source = source.replace(old_model, new_model, 1)
elif new_model not in source:
  raise SystemExit(f"Could not find expected MJWarp model initialization in {path}")

path.write_text(source)
print(f"Patched {path}")

sensor_path = Path(sensor_module.__file__)
sensor_source = sensor_path.read_text()
bad_unknown = """else:  # UNKNOWN
    axis = wp.vec3(xmat[0, frame_axis], xmat[1, frame_axis], xmat[2, frame_axis])"""
safe_unknown = """else:  # UNKNOWN sensor frame has no defined world axis.
    axis = wp.vec3(0.0, 0.0, 0.0)"""
if bad_unknown in sensor_source:
  sensor_source = sensor_source.replace(bad_unknown, safe_unknown, 1)
elif safe_unknown not in sensor_source:
  raise SystemExit(f"Could not find expected UNKNOWN frame-axis branch in {sensor_path}")
sensor_path.write_text(sensor_source)
print(f"Patched {sensor_path}")
