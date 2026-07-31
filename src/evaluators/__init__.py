
"""Evaluator package exports.

Heavy visual evaluators depend on optional plotting packages.  Keep imports
lazy so lightweight utilities such as ``frozen_feature_ncm`` remain usable in
minimal experiment environments.
"""

__all__ = ["Evaluator", "GradCAMVisualizer"]


def __getattr__(name):
    if name == "Evaluator":
        from .evaluator import Evaluator

        return Evaluator
    if name == "GradCAMVisualizer":
        from .gradcam_visualizer import GradCAMVisualizer

        return GradCAMVisualizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
