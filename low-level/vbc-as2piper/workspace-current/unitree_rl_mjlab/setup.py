"""Installation script for the 'unitree_rl_mjlab' python package."""

from setuptools import setup, find_packages

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    "mjlab==1.2.0",
    # 3.6.0 warns (rather than aborting) on CUDA < 12.4, allowing
    # CUDA-12-compatible Warp wheels to run on supported older drivers.
    "mujoco-warp==3.6.0",
    "warp-lang==1.19.0",
    # rsl-rl-lib 5.0.1 still passes Settings(start_method=...), removed later.
    "wandb==0.23.0",
    # mjlab imports scipy unconditionally for terrain generation.
    "scipy>=1.14",
]

# Installation operation
setup(
    name="unitree_rl_mjlab",
    packages=["src"],
    version="0.0.1",
    install_requires=INSTALL_REQUIRES,
)
