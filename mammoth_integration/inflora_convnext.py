"""
InfLoRA-ConvNeXt: Interference-Free Low-Rank Adaptation for ConvNeXt-Tiny.

Adapts InfLoRA (CVPR 2024) from ViT to ConvNeXt-Tiny.
- LoRA injected into pwconv1 and pwconv2 of target blocks via forward hooks
- A matrices initialized in null space of previous task A matrices
- Gradient projection ensures A stays orthogonal to past task subspaces during training
- Evaluation: NCM (same as EASE, consistent comparison)

Key difference vs EASE:
  EASE  = bottleneck adapter, no subspace constraint (soft)
  InfLoRA = LoRA with hard orthogonality constraint → zero interference by design
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ConvNeXt-Tiny structure
STAGE_DIMS = {0: 96, 1: 192, 2: 384, 3: 768}
BLOCKS_PER_STAGE = {0: 3, 1: 3, 2: 9, 3: 3}


# ─────────────────────────────────────────────────────────────────────────────
# Per-task LoRA parameter set
# ─────────────────────────────────────────────────────────────────────────────

class TaskLoRASet(nn.Module):
    """
    Per-task LoRA A and B matrices for pwconv1 and pwconv2 in target stages.

    Keys in ParameterDict:
        "s{s}b{b}_p1_A"  (r × dim)        pwconv1 input projection
        "s{s}b{b}_p1_B"  (4*dim × r)      pwconv1 output projection
        "s{s}b{b}_p2_A"  (r × 4*dim)      pwconv2 input projection
        "s{s}b{b}_p2_B"  (dim × r)        pwconv2 output projection

    B always initialised to zero → LoRA output starts at 0.
    A initialised with small random values (then projected to null space for t>0).
    """

    def __init__(self, adapt_stages: tuple, rank: int = 8):
        super().__init__()
        self.adapt_stages = adapt_stages
        self.rank = rank

        params = {}
        for s in adapt_stages:
            dim = STAGE_DIMS[s]
            for b in range(BLOCKS_PER_STAGE[s]):
                # pwconv1: dim → 4*dim
                params[f"s{s}b{b}_p1_A"] = nn.Parameter(
                    torch.randn(rank, dim) * 0.02)
                params[f"s{s}b{b}_p1_B"] = nn.Parameter(
                    torch.zeros(4 * dim, rank))
                # pwconv2: 4*dim → dim
                params[f"s{s}b{b}_p2_A"] = nn.Parameter(
                    torch.randn(rank, 4 * dim) * 0.02)
                params[f"s{s}b{b}_p2_B"] = nn.Parameter(
                    torch.zeros(dim, rank))

        self.lora_params = nn.ParameterDict(params)

    def get_A(self, key: str) -> nn.Parameter:
        return self.lora_params[f"{key}_A"]

    def get_B(self, key: str) -> nn.Parameter:
        return self.lora_params[f"{key}_B"]

    def module_keys(self) -> list:
        """Return sorted list of module keys (without _A/_B suffix)."""
        keys = set()
        for name in self.lora_params:
            keys.add(name[:-2])   # strip _A or _B
        return sorted(keys)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ─────────────────────────────────────────────────────────────────────────────
# Subspace manager
# ─────────────────────────────────────────────────────────────────────────────

class SubspaceManager:
    """
    Tracks past task A matrices and provides null-space projection.

    For a module with key k and past A matrices A_1, ..., A_{t-1} each (r × d_in):
      M = stack([A_1; ...; A_{t-1}])  ∈ R^{(t-1)*r × d_in}

    Null-space projection of X ∈ R^{r × d_in}:
      X_proj = X - X @ M^T @ (MM^T + ε I)^{-1} @ M
    This removes the component of X lying in the row space of M,
    so M @ X_proj^T ≈ 0 (orthogonal to all past task subspaces).
    """

    def __init__(self):
        self.past_A: dict = {}   # key → list[Tensor (r, d_in)]

    def store_task_A(self, key: str, A: torch.Tensor) -> None:
        if key not in self.past_A:
            self.past_A[key] = []
        self.past_A[key].append(A.detach().float().cpu().clone())

    def project_to_null(self, key: str, X: torch.Tensor) -> torch.Tensor:
        """Project X (r, d_in) to null space of past task A matrices."""
        if key not in self.past_A or not self.past_A[key]:
            return X

        dev   = X.device
        dtype = X.dtype

        # Stack past A matrices: M ∈ R^{(t*r) × d_in}
        M = torch.cat(self.past_A[key], dim=0).to(dev).to(dtype)

        # X_proj = X - X @ M^T @ (MM^T + εI)^{-1} @ M
        XMt     = X @ M.T                                         # (r, t*r)
        MMt     = M @ M.T                                         # (t*r, t*r)
        eps     = 1e-6 * torch.eye(MMt.shape[0], device=dev, dtype=dtype)
        MMt_inv = torch.linalg.pinv(MMt + eps)                    # (t*r, t*r)
        proj    = XMt @ MMt_inv @ M                               # (r, d_in)
        return X - proj


# ─────────────────────────────────────────────────────────────────────────────
# Hook management
# ─────────────────────────────────────────────────────────────────────────────

def register_lora_hooks(model: nn.Module,
                        lora_set: TaskLoRASet,
                        adapt_stages: tuple) -> list:
    """
    Register forward hooks on pwconv1 and pwconv2 of target ConvNextLayer blocks.

    hook formula: out += (1/rank) * F.linear(F.linear(inp, A), B)
    Hooks are on model.model.convnext.encoder.stages[s].layers[b].pwconv{1,2}.
    """
    hooks = []
    scale = 1.0 / lora_set.rank

    for s in adapt_stages:
        stage = model.model.convnext.encoder.stages[s]
        for b in range(BLOCKS_PER_STAGE[s]):
            block = stage.layers[b]

            def make_hook(A, B, sc):
                def hook(module, inp, out):
                    # inp[0]: (..., d_in)  out: (..., d_out)
                    return out + sc * F.linear(F.linear(inp[0], A), B)
                return hook

            A1 = lora_set.get_A(f"s{s}b{b}_p1")
            B1 = lora_set.get_B(f"s{s}b{b}_p1")
            hooks.append(block.pwconv1.register_forward_hook(
                make_hook(A1, B1, scale)))

            A2 = lora_set.get_A(f"s{s}b{b}_p2")
            B2 = lora_set.get_B(f"s{s}b{b}_p2")
            hooks.append(block.pwconv2.register_forward_hook(
                make_hook(A2, B2, scale)))

    return hooks


def remove_hooks(hooks: list) -> None:
    for h in hooks:
        h.remove()


# ─────────────────────────────────────────────────────────────────────────────
# Null-space operations
# ─────────────────────────────────────────────────────────────────────────────

def apply_null_space_init(lora_set: TaskLoRASet,
                          subspace_mgr: SubspaceManager) -> None:
    """
    Re-initialise A matrices so they are orthogonal to past task subspaces.
    Call before training task t > 0.
    """
    with torch.no_grad():
        for key in lora_set.module_keys():
            A = lora_set.get_A(key)
            A_proj = subspace_mgr.project_to_null(key, A)
            A.copy_(A_proj)


def project_gradients(lora_set: TaskLoRASet,
                      subspace_mgr: SubspaceManager) -> None:
    """
    Project A parameter gradients to null space of past task subspaces.
    Call after loss.backward() and before optimizer.step().
    """
    with torch.no_grad():
        for key in lora_set.module_keys():
            A = lora_set.get_A(key)
            if A.grad is not None:
                A.grad.data = subspace_mgr.project_to_null(key, A.grad.data)


def store_task_A(lora_set: TaskLoRASet,
                 subspace_mgr: SubspaceManager) -> None:
    """Store current task's A matrices for future null-space computation."""
    for key in lora_set.module_keys():
        subspace_mgr.store_task_A(key, lora_set.get_A(key))


# ─────────────────────────────────────────────────────────────────────────────
# Prototype computation and NCM evaluation (mirrors ease_convnext.py)
# ─────────────────────────────────────────────────────────────────────────────

def compute_prototypes(model: nn.Module,
                       lora_set: TaskLoRASet,
                       adapt_stages: tuple,
                       train_loader,
                       task_classes: list,
                       device: str,
                       dtype) -> dict:
    """
    Compute L2-normalised per-class mean feature prototypes.
    Registers and removes LoRA hooks internally.
    Returns: {class_id: Tensor(feat_dim,)} on CPU.
    """
    model.eval()
    lora_set.eval()

    hooks = register_lora_hooks(model, lora_set, adapt_stages)
    features_by_class = {c: [] for c in task_classes}

    with torch.no_grad():
        for imgs, labels, _ in train_loader:
            imgs = imgs.to(device)

            if device == 'xpu':
                with torch.amp.autocast('xpu', enabled=True, dtype=dtype):
                    outputs = model.model.convnext(pixel_values=imgs)
            else:
                outputs = model.model.convnext(pixel_values=imgs)

            feats = outputs.pooler_output   # (B, 768)

            for feat, lbl in zip(feats.cpu().float(), labels.cpu()):
                c = lbl.item()
                if c in features_by_class:
                    features_by_class[c].append(feat)

    remove_hooks(hooks)

    prototypes = {}
    for c, feats in features_by_class.items():
        if feats:
            prototypes[c] = F.normalize(torch.stack(feats).mean(0), dim=0)

    return prototypes


def evaluate_ncm(model: nn.Module,
                 loader,
                 prototypes: dict,
                 task_classes: list,
                 device: str,
                 dtype) -> float:
    """
    NCM evaluation via cosine similarity.
    LoRA hooks for the correct task MUST be registered before calling.
    """
    model.eval()

    class_ids    = task_classes
    proto_matrix = torch.stack(
        [prototypes[c] for c in class_ids]).to(device)   # (K, D)

    correct = total = 0
    with torch.no_grad():
        for imgs, labels, _ in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            if device == 'xpu':
                with torch.amp.autocast('xpu', enabled=True, dtype=dtype):
                    outputs = model.model.convnext(pixel_values=imgs)
            else:
                outputs = model.model.convnext(pixel_values=imgs)

            feats    = F.normalize(outputs.pooler_output.float(), dim=1)
            sims     = feats @ proto_matrix.float().T      # (B, K)
            pred_idx = sims.argmax(dim=1)
            preds    = torch.tensor(
                [class_ids[i] for i in pred_idx.cpu().tolist()],
                device=device)

            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return correct / total if total > 0 else 0.0


def evaluate_cil_ncm(model: nn.Module,
                     loader,
                     task_lora_sets: list,
                     task_prototypes: list,
                     adapt_stages: tuple,
                     device: str,
                     dtype,
                     batch_size: int = 64) -> float:
    """
    Class-IL evaluation for InfLoRA: no task oracle.

    Tries ALL task LoRA adapters, picks globally best-matching prototype.
    """
    from inflora_convnext import register_lora_hooks, remove_hooks

    model.eval()

    all_imgs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels, _ in loader:
            all_imgs.append(imgs)
            all_labels.append(labels)

    all_imgs   = torch.cat(all_imgs)
    all_labels = torch.cat(all_labels)
    N = all_imgs.shape[0]

    best_sims  = torch.full((N,), -float('inf'))
    best_preds = torch.zeros(N, dtype=torch.long)

    with torch.no_grad():
        for t, (lora_set, protos) in enumerate(
                zip(task_lora_sets, task_prototypes)):

            hooks = register_lora_hooks(model, lora_set, adapt_stages)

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

            task_feats   = torch.cat(task_feats)
            class_ids    = sorted(protos.keys())
            proto_matrix = torch.stack([protos[c] for c in class_ids])

            sims          = task_feats @ proto_matrix.float().T
            best_sim_t, best_idx_t = sims.max(dim=1)
            best_class_t  = torch.tensor([class_ids[i] for i in best_idx_t.tolist()])

            mask = best_sim_t > best_sims
            best_sims[mask]  = best_sim_t[mask]
            best_preds[mask] = best_class_t[mask]

    correct = (best_preds == all_labels).sum().item()
    return correct / N if N > 0 else 0.0
