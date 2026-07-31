"""
XPU-совместимость для Mammoth (Intel Arc B580).

Monkey-patch: перенаправляет torch.cuda → torch.xpu до импорта Mammoth.

ИСПОЛЬЗОВАНИЕ (обязательно ПЕРВАЯ строка в скрипте):
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    import xpu_patch          # <-- до любого mammoth-импорта!
    sys.path.insert(0, 'mammoth')
    from models import ...
"""

import torch
import warnings

# ── Импорт IPEX ───────────────────────────────────────────────────────────────
try:
    import intel_extension_for_pytorch as ipex  # СРАЗУ после torch!
    _IPEX_AVAILABLE = True
except ImportError:
    _IPEX_AVAILABLE = False
    warnings.warn("[XPU Patch] intel_extension_for_pytorch не найден — XPU недоступен.")

_XPU_AVAILABLE = _IPEX_AVAILABLE and torch.xpu.is_available()
DEVICE = 'xpu' if _XPU_AVAILABLE else 'cpu'
DTYPE  = torch.bfloat16  # BF16: Arc B580 не поддерживает GradScaler (FP64)

print(f"[XPU Patch] device={DEVICE}  dtype={DTYPE}  ipex={_IPEX_AVAILABLE}")

# ══════════════════════════════════════════════════════════════════════════════
# 1. torch.cuda → XPU/CPU availability checks
# ══════════════════════════════════════════════════════════════════════════════
if _XPU_AVAILABLE:
    torch.cuda.is_available    = lambda: True
    torch.cuda.device_count    = torch.xpu.device_count
    torch.cuda.current_device  = lambda: 0
    torch.cuda.synchronize     = torch.xpu.synchronize
    try:
        torch.cuda.get_device_name = lambda idx=0: torch.xpu.get_device_name(idx)
    except Exception:
        torch.cuda.get_device_name = lambda idx=0: "Intel Arc XPU"
    try:
        torch.cuda.memory_allocated = lambda idx=0: torch.xpu.memory_stats().get('allocated_bytes.all.current', 0)
        torch.cuda.max_memory_allocated = lambda idx=0: torch.xpu.memory_stats().get('allocated_bytes.all.peak', 0)
    except Exception:
        pass
    print(f"[XPU Patch] GPU name: {torch.xpu.get_device_name(0)}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Перенаправление .cuda() → .to('xpu')
# ══════════════════════════════════════════════════════════════════════════════
def _safe_device(device):
    """'cuda' / 'cuda:0' / torch.device('cuda') → 'xpu'"""
    if isinstance(device, torch.device):
        if device.type == 'cuda':
            return torch.device('xpu')
    elif isinstance(device, str) and 'cuda' in device:
        return 'xpu'
    return device


if _XPU_AVAILABLE:
    # Tensor.cuda()
    def _tensor_cuda(self, device=None, *args, **kwargs):
        return self.to('xpu')
    torch.Tensor.cuda = _tensor_cuda

    # Module.cuda()
    def _module_cuda(self, device=None):
        return self.to('xpu')
    torch.nn.Module.cuda = _module_cuda


# ══════════════════════════════════════════════════════════════════════════════
# 3. Перенаправление .to('cuda') → .to('xpu')
# ══════════════════════════════════════════════════════════════════════════════
if _XPU_AVAILABLE:
    _orig_tensor_to = torch.Tensor.to

    def _tensor_to(self, *args, **kwargs):
        if args:
            args = (_safe_device(args[0]),) + args[1:]
        return _orig_tensor_to(self, *args, **kwargs)

    torch.Tensor.to = _tensor_to

    _orig_module_to = torch.nn.Module.to

    def _module_to(self, *args, **kwargs):
        if args:
            args = (_safe_device(args[0]),) + args[1:]
        elif 'device' in kwargs:
            kwargs['device'] = _safe_device(kwargs['device'])
        return _orig_module_to(self, *args, **kwargs)

    torch.nn.Module.to = _module_to


# ══════════════════════════════════════════════════════════════════════════════
# 4. AMP: autocast + no-op GradScaler
# ══════════════════════════════════════════════════════════════════════════════
if _XPU_AVAILABLE:
    # autocast: перенаправить cuda → xpu, форсировать BF16
    _orig_autocast = torch.cuda.amp.autocast

    class _XPUAutocast:
        """Заменяет torch.cuda.amp.autocast на XPU-версию с BF16."""
        def __init__(self, enabled=True, dtype=torch.bfloat16, **kwargs):
            self._ctx = torch.amp.autocast('xpu', enabled=enabled, dtype=dtype)

        def __enter__(self):
            return self._ctx.__enter__()

        def __exit__(self, *args):
            return self._ctx.__exit__(*args)

        def __call__(self, func):
            import functools
            @functools.wraps(func)
            def wrapper(*a, **kw):
                with _XPUAutocast():
                    return func(*a, **kw)
            return wrapper

    torch.cuda.amp.autocast = _XPUAutocast

    # GradScaler: no-op (BF16 на Arc B580 не требует scaling)
    class _NoOpGradScaler:
        """GradScaler не поддерживается на Arc B580 — заглушка."""
        def __init__(self, *args, **kwargs):
            pass
        def scale(self, loss):
            return loss
        def step(self, optimizer):
            optimizer.step()
        def update(self):
            pass
        def unscale_(self, optimizer):
            pass
        def get_scale(self):
            return 1.0
        def state_dict(self):
            return {}
        def load_state_dict(self, sd):
            pass

    torch.cuda.amp.GradScaler = _NoOpGradScaler


# ══════════════════════════════════════════════════════════════════════════════
# 5. torch.zeros/ones/rand на нужном device
# ══════════════════════════════════════════════════════════════════════════════
if _XPU_AVAILABLE:
    _orig_zeros_like = torch.zeros_like
    _orig_ones_like  = torch.ones_like

    # Не трогаем zeros_like / ones_like — они наследуют device от входного тензора.
    # Если Mammoth явно передаёт device='cuda', это поймает _safe_device выше.
    pass


# ══════════════════════════════════════════════════════════════════════════════
# 6. Утилита: оптимизация модели через IPEX (для вызова после load)
# ══════════════════════════════════════════════════════════════════════════════
def optimize_for_xpu(model, optimizer=None, dtype=torch.bfloat16):
    """
    Оптимизировать модель и (опционально) оптимайзер для XPU.

    Args:
        model:     nn.Module, уже на XPU
        optimizer: torch.optim.Optimizer или None
        dtype:     torch.bfloat16 (рекомендуется)

    Returns:
        (model, optimizer) или model если optimizer=None
    """
    if not _XPU_AVAILABLE or not _IPEX_AVAILABLE:
        return (model, optimizer) if optimizer is not None else model

    if optimizer is not None:
        model, optimizer = ipex.optimize(model, optimizer=optimizer, dtype=dtype)
        return model, optimizer
    else:
        model = ipex.optimize(model, dtype=dtype)
        return model


print(f"[XPU Patch] OK. Perenapravleniya: .cuda()->xpu, .to('cuda')->xpu, "
      f"autocast->BF16, GradScaler->no-op")
