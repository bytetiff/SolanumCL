"""Utility package exports.

Heavy optional utilities are imported lazily so lightweight helpers can be used
without installing every analysis dependency.
"""

_EXPORTS = {
    'DuplicateDetector': ('.duplicate_detector', 'DuplicateDetector'),
    'DuplicateReport': ('.duplicate_detector', 'DuplicateReport'),
    'ImageInfo': ('.duplicate_detector', 'ImageInfo'),
    'load_config': ('.config', 'load_config'),
    'save_config': ('.config', 'save_config'),
    'create_scheduler_with_warmup': ('.scheduler', 'create_scheduler_with_warmup'),
    'MaskedCrossEntropyLoss': ('.masked_loss', 'MaskedCrossEntropyLoss'),
    'GradCAM': ('.gradcam', 'GradCAM'),
    'GuidedGradCAM': ('.gradcam', 'GuidedGradCAM'),
    'TrainLogger': ('.train_logger', 'TrainLogger'),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _EXPORTS[name]
    from importlib import import_module

    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
