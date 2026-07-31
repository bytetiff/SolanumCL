"""ViT CODA-Prompt components for rehearsal-free class-incremental learning."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTConfig, ViTModel


def _ortho_penalty(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    gram = x @ x.T
    eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    return (gram - eye).pow(2).mean()


class CodaPrompt(nn.Module):
    """CODA-Prompt component pool.

    The implementation follows the CVPR 2023 CODA-Prompt design: each prompted
    transformer layer owns decomposed key, attention, and prompt components.
    During task training, previous components are available but detached, while
    the current task slice remains trainable.
    """

    def __init__(
        self,
        embed_dim: int,
        n_tasks: int,
        pool_size: int = 100,
        prompt_length: int = 8,
        ortho_mu: float = 0.0,
        layers: Sequence[int] = (0, 1, 2, 3, 4),
    ) -> None:
        super().__init__()
        if prompt_length % 2 != 0:
            raise ValueError('CODA-Prompt prompt_length must be even')
        if pool_size < n_tasks:
            raise ValueError('pool_size must be at least n_tasks')

        self.embed_dim = int(embed_dim)
        self.n_tasks = int(n_tasks)
        self.pool_size = int(pool_size)
        self.prompt_length = int(prompt_length)
        self.ortho_mu = float(ortho_mu)
        self.layers = tuple(int(x) for x in layers)
        self.current_task = 0

        self.keys = nn.ParameterDict()
        self.attn = nn.ParameterDict()
        self.prompts = nn.ParameterDict()
        for layer_idx in self.layers:
            key = nn.Parameter(torch.empty(self.pool_size, self.embed_dim))
            attn = nn.Parameter(torch.empty(self.pool_size, self.embed_dim))
            prompt = nn.Parameter(torch.empty(self.pool_size, self.prompt_length, self.embed_dim))
            nn.init.uniform_(key, -0.02, 0.02)
            nn.init.uniform_(attn, -0.02, 0.02)
            nn.init.uniform_(prompt, -0.02, 0.02)
            self.keys[str(layer_idx)] = key
            self.attn[str(layer_idx)] = attn
            self.prompts[str(layer_idx)] = prompt

        self.begin_task(0)

    @property
    def components_per_task(self) -> int:
        return self.pool_size // self.n_tasks

    def _task_bounds(self, task_idx: Optional[int] = None) -> Tuple[int, int]:
        task = self.current_task if task_idx is None else int(task_idx)
        start = task * self.components_per_task
        if task == self.n_tasks - 1:
            finish = self.pool_size
        else:
            finish = (task + 1) * self.components_per_task
        return start, finish

    @torch.no_grad()
    def _gram_schmidt_slice(self, tensor: torch.Tensor, start: int, finish: int) -> None:
        device = tensor.device
        dtype = tensor.dtype
        flat = tensor.detach().float().cpu().view(tensor.shape[0], -1).clone()
        for idx in range(start, finish):
            vec = torch.randn_like(flat[idx])
            for prev in range(idx):
                base = flat[prev]
                denom = torch.dot(base, base).clamp_min(1e-8)
                vec = vec - torch.dot(vec, base) / denom * base
            flat[idx].copy_(F.normalize(vec, dim=0))
        tensor.copy_(flat.view_as(tensor).to(device=device, dtype=dtype))

    @torch.no_grad()
    def begin_task(self, task_idx: int) -> None:
        self.current_task = int(task_idx)
        start, finish = self._task_bounds(task_idx)
        for layer_idx in self.layers:
            name = str(layer_idx)
            self._gram_schmidt_slice(self.keys[name], start, finish)
            self._gram_schmidt_slice(self.attn[name], start, finish)
            self._gram_schmidt_slice(self.prompts[name], start, finish)

    def forward(
        self,
        query: torch.Tensor,
        layer_idx: int,
        train: bool = False,
    ) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        if layer_idx not in self.layers:
            zero = query.new_zeros(())
            return None, zero

        name = str(layer_idx)
        start, finish = self._task_bounds()
        if train:
            if start > 0:
                key = torch.cat([self.keys[name][:start].detach(), self.keys[name][start:finish]], dim=0)
                attn = torch.cat([self.attn[name][:start].detach(), self.attn[name][start:finish]], dim=0)
                prompt = torch.cat(
                    [self.prompts[name][:start].detach(), self.prompts[name][start:finish]],
                    dim=0,
                )
            else:
                key = self.keys[name][start:finish]
                attn = self.attn[name][start:finish]
                prompt = self.prompts[name][start:finish]
        else:
            key = self.keys[name][:finish]
            attn = self.attn[name][:finish]
            prompt = self.prompts[name][:finish]

        attended_query = torch.einsum('bd,kd->bkd', query.float(), attn.float())
        weights = torch.einsum(
            'bkd,kd->bk',
            F.normalize(attended_query, dim=2),
            F.normalize(key.float(), dim=1),
        )
        prompt_tokens = torch.einsum('bk,kld->bld', weights, prompt.float()).to(query.dtype)
        split = self.prompt_length // 2
        prefix_key = prompt_tokens[:, :split, :]
        prefix_value = prompt_tokens[:, split:, :]

        if train and self.ortho_mu > 0:
            penalty = _ortho_penalty(key) + _ortho_penalty(attn)
            penalty = penalty + _ortho_penalty(prompt.view(prompt.shape[0], -1))
            penalty = penalty * self.ortho_mu
        else:
            penalty = query.new_zeros(())
        return (prefix_key, prefix_value), penalty


class CodaPromptedViT(nn.Module):
    """Frozen ViT backbone with trainable CODA prompts and expanding head."""

    def __init__(
        self,
        num_classes: int,
        n_tasks: int,
        model_name: str = 'google/vit-base-patch16-224-in21k',
        backbone_source: str = 'hf',
        pretrained: bool = True,
        local_files_only: bool = False,
        allow_random_fallback: bool = False,
        pool_size: int = 100,
        prompt_length: int = 8,
        ortho_mu: float = 0.0,
        prompt_layers: Sequence[int] = (0, 1, 2, 3, 4),
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
    ) -> None:
        super().__init__()
        self.backbone_source = backbone_source.lower()
        if self.backbone_source not in {'hf', 'timm'}:
            raise ValueError("backbone_source must be either 'hf' or 'timm'")

        if self.backbone_source == 'hf' and pretrained:
            try:
                self.vit = ViTModel.from_pretrained(
                    model_name,
                    add_pooling_layer=False,
                    local_files_only=local_files_only,
                )
            except OSError:
                if not allow_random_fallback:
                    raise
                config = ViTConfig(
                    image_size=224,
                    patch_size=16,
                    hidden_size=hidden_size,
                    num_hidden_layers=num_hidden_layers,
                    num_attention_heads=num_attention_heads,
                    intermediate_size=intermediate_size,
                )
                self.vit = ViTModel(config, add_pooling_layer=False)
        elif self.backbone_source == 'hf':
            config = ViTConfig(
                image_size=224,
                patch_size=16,
                hidden_size=hidden_size,
                num_hidden_layers=num_hidden_layers,
                num_attention_heads=num_attention_heads,
                intermediate_size=intermediate_size,
            )
            self.vit = ViTModel(config, add_pooling_layer=False)
        else:
            try:
                import timm
            except ImportError as exc:
                raise ImportError(
                    "CODA-Prompt timm backbone requested but timm is not installed. "
                    "Install it with: pip install timm"
                ) from exc
            if local_files_only:
                print('[WARN] --local-files-only is ignored for timm backbones')
            self.vit = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,
            )

        for param in self.vit.parameters():
            param.requires_grad = False

        if self.backbone_source == 'hf':
            embed_dim = int(self.vit.config.hidden_size)
            n_layers = int(self.vit.config.num_hidden_layers)
        else:
            embed_dim = int(getattr(self.vit, 'embed_dim', getattr(self.vit, 'num_features')))
            n_layers = len(self.vit.blocks)
        valid_layers = [layer for layer in prompt_layers if layer < n_layers]
        self.prompt = CodaPrompt(
            embed_dim=embed_dim,
            n_tasks=n_tasks,
            pool_size=pool_size,
            prompt_length=prompt_length,
            ortho_mu=ortho_mu,
            layers=valid_layers,
        )
        self.classifier = nn.Linear(embed_dim, num_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    @property
    def num_classes(self) -> int:
        return int(self.classifier.out_features)

    def begin_task(self, task_idx: int) -> None:
        self.prompt.begin_task(task_idx)

    def expand_head(self, n_new_classes: int) -> None:
        if n_new_classes <= 0:
            return
        old = self.classifier
        new = nn.Linear(old.in_features, old.out_features + n_new_classes).to(old.weight.device)
        nn.init.xavier_uniform_(new.weight)
        nn.init.zeros_(new.bias)
        with torch.no_grad():
            new.weight[:old.out_features].copy_(old.weight)
            new.bias[:old.out_features].copy_(old.bias)
        self.classifier = new

    def prompt_parameter_count(self) -> int:
        return sum(p.numel() for p in self.prompt.parameters())

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _embeddings(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.backbone_source == 'timm':
            return self._timm_embeddings(pixel_values)
        expected_dtype = self.vit.embeddings.patch_embeddings.projection.weight.dtype
        if pixel_values.dtype != expected_dtype:
            pixel_values = pixel_values.to(expected_dtype)
        return self.vit.embeddings(pixel_values, interpolate_pos_encoding=False)

    def _timm_embeddings(self, pixel_values: torch.Tensor) -> torch.Tensor:
        expected_dtype = self.vit.patch_embed.proj.weight.dtype
        if pixel_values.dtype != expected_dtype:
            pixel_values = pixel_values.to(expected_dtype)
        hidden_states = self.vit.patch_embed(pixel_values)
        if hasattr(self.vit, '_pos_embed'):
            hidden_states = self.vit._pos_embed(hidden_states)
        else:
            cls_token = self.vit.cls_token.expand(hidden_states.shape[0], -1, -1)
            hidden_states = torch.cat((cls_token, hidden_states), dim=1)
            hidden_states = hidden_states + self.vit.pos_embed
            hidden_states = self.vit.pos_drop(hidden_states)
        if hasattr(self.vit, 'patch_drop'):
            hidden_states = self.vit.patch_drop(hidden_states)
        if hasattr(self.vit, 'norm_pre'):
            hidden_states = self.vit.norm_pre(hidden_states)
        return hidden_states

    def _attention_with_prompt(
        self,
        attention_module: nn.Module,
        hidden_states: torch.Tensor,
        prompt_pair: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        self_attn = attention_module.attention
        batch_size, _, _ = hidden_states.shape
        new_shape = batch_size, -1, self_attn.num_attention_heads, self_attn.attention_head_size

        key_layer = self_attn.key(hidden_states).view(*new_shape).transpose(1, 2)
        value_layer = self_attn.value(hidden_states).view(*new_shape).transpose(1, 2)
        query_layer = self_attn.query(hidden_states).view(*new_shape).transpose(1, 2)

        if prompt_pair is not None:
            prefix_key, prefix_value = prompt_pair
            prefix_shape = batch_size, -1, self_attn.num_attention_heads, self_attn.attention_head_size
            prefix_key = prefix_key.to(hidden_states.dtype).view(*prefix_shape).transpose(1, 2)
            prefix_value = prefix_value.to(hidden_states.dtype).view(*prefix_shape).transpose(1, 2)
            key_layer = torch.cat([prefix_key, key_layer], dim=2)
            value_layer = torch.cat([prefix_value, value_layer], dim=2)

        scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) * self_attn.scaling
        probs = F.softmax(scores, dim=-1)
        probs = F.dropout(probs, p=self_attn.dropout_prob, training=self_attn.training)
        context = torch.matmul(probs, value_layer)
        context = context.transpose(1, 2).reshape(batch_size, -1, self_attn.all_head_size)
        return attention_module.output(context, hidden_states)

    def _timm_attention_with_prompt(
        self,
        attention_module: nn.Module,
        hidden_states: torch.Tensor,
        prompt_pair: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        batch_size, n_tokens, channels = hidden_states.shape
        qkv = attention_module.qkv(hidden_states)
        qkv = qkv.reshape(
            batch_size,
            n_tokens,
            3,
            attention_module.num_heads,
            channels // attention_module.num_heads,
        ).permute(2, 0, 3, 1, 4)
        query_layer, key_layer, value_layer = qkv.unbind(0)

        if prompt_pair is not None:
            prefix_key, prefix_value = prompt_pair
            prefix_key = prefix_key.to(hidden_states.dtype).reshape(
                batch_size,
                -1,
                attention_module.num_heads,
                channels // attention_module.num_heads,
            ).transpose(1, 2)
            prefix_value = prefix_value.to(hidden_states.dtype).reshape(
                batch_size,
                -1,
                attention_module.num_heads,
                channels // attention_module.num_heads,
            ).transpose(1, 2)
            key_layer = torch.cat([prefix_key, key_layer], dim=2)
            value_layer = torch.cat([prefix_value, value_layer], dim=2)

        query_layer = query_layer * attention_module.scale
        scores = query_layer @ key_layer.transpose(-2, -1)
        probs = scores.softmax(dim=-1)
        probs = attention_module.attn_drop(probs)
        context = probs @ value_layer
        context = context.transpose(1, 2).reshape(batch_size, n_tokens, channels)
        context = attention_module.proj(context)
        context = attention_module.proj_drop(context)
        return context

    @staticmethod
    def _timm_residual(block: nn.Module, idx: int, tensor: torch.Tensor) -> torch.Tensor:
        layer_scale = getattr(block, f'ls{idx}', nn.Identity())
        drop_path = getattr(block, f'drop_path{idx}', nn.Identity())
        return drop_path(layer_scale(tensor))

    def _forward_encoder(
        self,
        hidden_states: torch.Tensor,
        query: Optional[torch.Tensor] = None,
        train_prompt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.backbone_source == 'timm':
            return self._forward_timm_encoder(hidden_states, query, train_prompt)

        prompt_loss = hidden_states.new_zeros(())
        for layer_idx, layer in enumerate(self.vit.encoder.layer):
            if query is None:
                hidden_states = layer(hidden_states)
                continue

            prompt_pair, layer_loss = self.prompt(query, layer_idx, train=train_prompt)
            hidden_norm = layer.layernorm_before(hidden_states)
            attention_output = self._attention_with_prompt(layer.attention, hidden_norm, prompt_pair)
            hidden_states = attention_output + hidden_states
            layer_output = layer.layernorm_after(hidden_states)
            layer_output = layer.intermediate(layer_output)
            hidden_states = layer.output(layer_output, hidden_states)
            prompt_loss = prompt_loss + layer_loss

        hidden_states = self.vit.layernorm(hidden_states)
        return hidden_states, prompt_loss

    def _forward_timm_encoder(
        self,
        hidden_states: torch.Tensor,
        query: Optional[torch.Tensor] = None,
        train_prompt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prompt_loss = hidden_states.new_zeros(())
        for layer_idx, block in enumerate(self.vit.blocks):
            if query is None:
                hidden_states = block(hidden_states)
                continue

            prompt_pair, layer_loss = self.prompt(query, layer_idx, train=train_prompt)
            attention_output = self._timm_attention_with_prompt(
                block.attn,
                block.norm1(hidden_states),
                prompt_pair,
            )
            hidden_states = hidden_states + self._timm_residual(block, 1, attention_output)
            mlp_output = block.mlp(block.norm2(hidden_states))
            hidden_states = hidden_states + self._timm_residual(block, 2, mlp_output)
            prompt_loss = prompt_loss + layer_loss

        hidden_states = self.vit.norm(hidden_states)
        return hidden_states, prompt_loss

    def _query_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            hidden_states = self._embeddings(pixel_values)
            hidden_states, _ = self._forward_encoder(hidden_states, query=None, train_prompt=False)
        return hidden_states[:, 0, :].detach()

    def forward(self, pixel_values: torch.Tensor, train_prompt: bool = False):
        query = self._query_features(pixel_values)
        hidden_states = self._embeddings(pixel_values)
        hidden_states, prompt_loss = self._forward_encoder(
            hidden_states,
            query=query,
            train_prompt=train_prompt,
        )
        logits = self.classifier(hidden_states[:, 0, :].float())
        if train_prompt:
            return logits, prompt_loss
        return logits


def current_task_mask(num_classes: int, class_ids: Iterable[int], device: torch.device | str) -> torch.Tensor:
    mask = torch.zeros(num_classes, dtype=torch.bool, device=device)
    mask[list(class_ids)] = True
    return mask
