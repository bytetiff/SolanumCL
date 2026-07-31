"""
EASE-ConvNeXt: Adapter components for EASE on ConvNeXt-Tiny.

Adapts EASE (CVPR 2024) from ViT to ConvNeXt-Tiny via forward hooks.
Each ConvNextLayer block gets a parallel bottleneck adapter per task.

hook formula: block_output_new = block_output + adapter(block_input)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ConvNeXt-Tiny structure
STAGE_DIMS = {0: 96, 1: 192, 2: 384, 3: 768}
BLOCKS_PER_STAGE = {0: 3, 1: 3, 2: 9, 3: 3}


# ─────────────────────────────────────────────────────────────────────────────
# Adapter module
# ─────────────────────────────────────────────────────────────────────────────

class ConvNeXtAdapter(nn.Module):
    """
    Bottleneck adapter parallel to a ConvNextLayer block.

    Input/output: (B, C, H, W) in NCHW format.
    Near-zero init on 'up' ensures adapter starts as identity → stable training.
    """

    def __init__(self, in_dim: int, bottleneck_dim: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.down = nn.Linear(in_dim, bottleneck_dim)
        self.act  = nn.GELU()
        self.up   = nn.Linear(bottleneck_dim, in_dim)
        # Near-zero init
        nn.init.kaiming_normal_(self.down.weight, nonlinearity='linear')
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = x.permute(0, 2, 3, 1)          # NCHW → NHWC
        h = self.norm(h)
        h = self.up(self.act(self.down(h)))
        return h.permute(0, 3, 1, 2)        # NHWC → NCHW


# ─────────────────────────────────────────────────────────────────────────────
# Per-task adapter set
# ─────────────────────────────────────────────────────────────────────────────

class TaskAdapterSet(nn.Module):
    """
    All block-level adapters for a single task.

    Keys in ModuleDict: "s{stage}b{block}", e.g. "s2b0", "s3b2".
    """

    def __init__(self, adapt_stages: tuple, bottleneck_dim: int = 64):
        super().__init__()
        self.adapt_stages   = adapt_stages
        self.bottleneck_dim = bottleneck_dim

        adapters = {}
        for s in adapt_stages:
            dim = STAGE_DIMS[s]
            for b in range(BLOCKS_PER_STAGE[s]):
                key = f"s{s}b{b}"
                adapters[key] = ConvNeXtAdapter(dim, bottleneck_dim)
        self.adapters = nn.ModuleDict(adapters)

    def get(self, stage: int, block: int) -> ConvNeXtAdapter:
        return self.adapters[f"s{stage}b{block}"]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ─────────────────────────────────────────────────────────────────────────────
# Hook management
# ─────────────────────────────────────────────────────────────────────────────

def register_adapter_hooks(model: nn.Module,
                           adapter_set: TaskAdapterSet,
                           adapt_stages: tuple) -> list:
    """
    Register forward hooks on ConvNextLayer blocks.

    hook: block_output += adapter(block_input)
    Hooks are registered on model.model.convnext.encoder.stages[s].layers[b].

    Returns list of hook handles (call remove_hooks() when done).
    """
    hooks = []
    for s in adapt_stages:
        stage = model.model.convnext.encoder.stages[s]
        for b in range(BLOCKS_PER_STAGE[s]):
            block   = stage.layers[b]
            adapter = adapter_set.get(s, b)

            def make_hook(adp):
                def hook(module, inp, out):
                    # inp[0]: block input (B, C, H, W)
                    # out:    block output (B, C, H, W) — residual already added
                    return out + adp(inp[0])
                return hook

            handle = block.register_forward_hook(make_hook(adapter))
            hooks.append(handle)
    return hooks


def remove_hooks(hooks: list) -> None:
    for h in hooks:
        h.remove()


# ─────────────────────────────────────────────────────────────────────────────
# Prototype computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_prototypes(model: nn.Module,
                       adapter_set: TaskAdapterSet,
                       adapt_stages: tuple,
                       train_loader,
                       task_classes: list,
                       device: str,
                       dtype) -> dict:
    """
    Compute per-class mean feature prototypes (L2-normalised).

    Hooks must NOT be pre-registered — this function registers/removes them.
    Returns: {class_id: Tensor(768,)} on CPU.
    """
    model.eval()
    adapter_set.eval()

    hooks = register_adapter_hooks(model, adapter_set, adapt_stages)
    features_by_class = {c: [] for c in task_classes}

    with torch.no_grad():
        for imgs, labels, _ in train_loader:
            imgs = imgs.to(device)

            if device == 'xpu':
                with torch.amp.autocast('xpu', enabled=True, dtype=dtype):
                    outputs = model.model.convnext(pixel_values=imgs)
            else:
                outputs = model.model.convnext(pixel_values=imgs)

            feats = outputs.pooler_output  # (B, 768)

            for feat, lbl in zip(feats.cpu().float(), labels.cpu()):
                c = lbl.item()
                if c in features_by_class:
                    features_by_class[c].append(feat)

    remove_hooks(hooks)

    prototypes = {}
    for c, feats in features_by_class.items():
        if feats:
            mean_feat = torch.stack(feats).mean(0)
            prototypes[c] = F.normalize(mean_feat, dim=0)

    return prototypes


# ─────────────────────────────────────────────────────────────────────────────
# NCM evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_ncm(model: nn.Module,
                 loader,
                 prototypes: dict,
                 task_classes: list,
                 device: str,
                 dtype) -> float:
    """
    Nearest Class Mean evaluation using cosine similarity.

    Hooks for the correct task adapter MUST be registered before calling.
    prototypes: {class_id: Tensor(feat_dim,)} — L2-normalised, on CPU.
    """
    model.eval()

    # Stack prototypes in task_classes order
    class_ids    = task_classes
    proto_matrix = torch.stack([prototypes[c] for c in class_ids]).to(device)  # (K, D)

    correct = total = 0
    with torch.no_grad():
        for imgs, labels, _ in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            if device == 'xpu':
                with torch.amp.autocast('xpu', enabled=True, dtype=dtype):
                    outputs = model.model.convnext(pixel_values=imgs)
            else:
                outputs = model.model.convnext(pixel_values=imgs)

            feats = outputs.pooler_output          # (B, D)
            feats = F.normalize(feats.float(), dim=1)

            sims        = feats @ proto_matrix.float().T   # (B, K)
            pred_idx    = sims.argmax(dim=1)               # index into class_ids
            preds       = torch.tensor(
                [class_ids[i] for i in pred_idx.cpu().tolist()],
                device=device
            )

            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return correct / total if total > 0 else 0.0


def evaluate_cil_ncm(model: nn.Module,
                     loader,
                     task_adapter_sets: list,
                     task_prototypes: list,
                     adapt_stages: tuple,
                     device: str,
                     dtype,
                     batch_size: int = 64) -> float:
    """
    Class-IL evaluation for EASE: no task oracle.

    For each test image, tries ALL task adapters, computes cosine similarity
    to each adapter's prototypes, and picks the globally best-matching class.
    This is the standard Class-IL evaluation for adapter-based methods.
    """
    from ease_convnext import register_adapter_hooks, remove_hooks

    model.eval()

    # Collect all images and labels into memory (test sets are small)
    all_imgs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels, _ in loader:
            all_imgs.append(imgs)
            all_labels.append(labels)

    all_imgs   = torch.cat(all_imgs)           # [N, 3, H, W]  on CPU
    all_labels = torch.cat(all_labels)         # [N]            on CPU
    N = all_imgs.shape[0]

    best_sims  = torch.full((N,), -float('inf'))
    best_preds = torch.zeros(N, dtype=torch.long)

    with torch.no_grad():
        for t, (adapter_set, protos) in enumerate(
                zip(task_adapter_sets, task_prototypes)):

            hooks = register_adapter_hooks(model, adapter_set, adapt_stages)

            # Extract features for all images under adapter t
            task_feats = []
            for i in range(0, N, batch_size):
                batch = all_imgs[i:i + batch_size].to(device)
                if device == 'xpu':
                    with torch.amp.autocast('xpu', enabled=True, dtype=dtype):
                        out = model.model.convnext(pixel_values=batch)
                else:
                    out = model.model.convnext(pixel_values=batch)
                feat = F.normalize(out.pooler_output.float(), dim=1)
                task_feats.append(feat.cpu())

            remove_hooks(hooks)

            task_feats   = torch.cat(task_feats)          # [N, D]
            class_ids    = sorted(protos.keys())
            proto_matrix = torch.stack([protos[c] for c in class_ids])  # [K, D]

            sims          = task_feats @ proto_matrix.float().T   # [N, K]
            best_sim_t, best_idx_t = sims.max(dim=1)
            best_class_t  = torch.tensor([class_ids[i] for i in best_idx_t.tolist()])

            # Update global best where this adapter is more confident
            mask = best_sim_t > best_sims
            best_sims[mask]  = best_sim_t[mask]
            best_preds[mask] = best_class_t[mask]

    correct = (best_preds == all_labels).sum().item()
    return correct / N if N > 0 else 0.0
