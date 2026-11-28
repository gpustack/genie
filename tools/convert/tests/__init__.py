"""Test tree for the development-only model converter.

The tree is split on purpose. `unit/` is the light gate and holds only
tests over committed fixtures. `heavy/` holds the real-model runs and is
never reached by the light command.
"""
