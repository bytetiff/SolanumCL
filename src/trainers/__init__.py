"""Trainer package exports.

Imports are lazy to avoid loading optional training dependencies when a caller
only needs one concrete trainer module.
"""

_EXPORTS = {
    'Trainer': ('.trainer', 'Trainer'),
    'run_sgfr_leafnet': ('.sgfr_leafnet_trainer', 'run_sgfr_leafnet'),
    'run_gacl_leafnet': ('.gacl_leafnet_trainer', 'run_gacl_leafnet'),
    'run_gacl_cifar100': ('.gacl_cifar100_trainer', 'run_gacl_cifar100'),
    'run_ease_leafnet': ('.ease_leafnet_trainer', 'run_ease_leafnet'),
    'run_ease_cifar100': ('.ease_cifar100_trainer', 'run_ease_cifar100'),
    'run_naiveft_leafnet': ('.naiveft_leafnet_trainer', 'run_naiveft_leafnet'),
    'run_naiveft_cifar100': ('.naiveft_cifar100_trainer', 'run_naiveft_cifar100'),
    'run_joint_leafnet': ('.joint_leafnet_trainer', 'run_joint_leafnet'),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _EXPORTS[name]
    from importlib import import_module

    try:
        module = import_module(module_name, __name__)
    except ModuleNotFoundError as exc:
        if exc.name in {'tensorboard', 'torchvision'}:
            return None
        raise
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
