"""factorio_rl - prototype hierarchical RL agent for Factorio 2.x.

Layers (see DESIGN.md):
  gamedata/   recipe + technology graph extracted from the installed game (data.raw)
  spec.py     the macro-MDP contract shared by the surrogate simulator and the real game
  sim/        fast vectorised surrogate of the factory economy (pre-training)
  envs/       real-game environments (headless Factorio + Lua bridge mod over RCON)
  agent/      PPO with invalid-action masking
  baselines/  scripted strategist used for validation and calibration
"""

__version__ = "0.1.0"
