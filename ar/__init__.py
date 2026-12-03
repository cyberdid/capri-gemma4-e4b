"""Capri Gemma 4 E4B Autoresearch (v2) harness.

Only ``ar/recipe.yaml`` may be edited by an autoresearch agent between trials.
All split definitions, scoring rules, B-12 prompt contracts, and trial execution
code are fixed and hashed into every ``trial_result.json``.
"""

from __future__ import annotations

__all__ = [
    "recipe_schema",
    "splits",
    "score",
    "run_trial",
    "colab_queue_driver",
]
