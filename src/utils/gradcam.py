
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
import numpy as np


class GradCAM:

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.model.eval()

        if target_layer is None:
            if hasattr(model, 'model') and hasattr(model.model, 'convnext'):
                self.target_layer = model.model.convnext.encoder.stages[-1]
            elif hasattr(model, 'convnext'):
                self.target_layer = model.convnext.encoder.stages[-1]
            else:
                raise ValueError("Could not find target layer. Please specify target_layer explicitly.")
        else:
            self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        self._register_hooks()

    def _register_hooks(self):

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(
        self,
        input_image: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        self.model.zero_grad()

        # Forward pass
        output = self.model(input_image)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1.0
        output.backward(gradient=one_hot, retain_graph=True)

        gradients = self.gradients  # [1, C, H', W']
        activations = self.activations  # [1, C, H', W']

        weights = gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        cam = (weights * activations).sum(dim=1, keepdim=True)  # [1, 1, H', W']

        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam

    def generate_batch_cams(
        self,
        images: torch.Tensor,
        target_classes: Optional[List[int]] = None
    ) -> List[np.ndarray]:
        cams = []

        for i in range(images.size(0)):
            target_class = target_classes[i] if target_classes else None
            cam = self.generate_cam(images[i:i+1], target_class)
            cams.append(cam)

        return cams


class GuidedGradCAM(GradCAM):

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        super().__init__(model, target_layer)

        self._register_guided_hooks()

    def _register_guided_hooks(self):

        def guided_relu_hook(module, grad_input, grad_output):
            return (F.relu(grad_input[0]),)

        for module in self.model.modules():
            if isinstance(module, (nn.ReLU, nn.GELU)):
                module.register_full_backward_hook(guided_relu_hook)

    def generate_guided_gradcam(
        self,
        input_image: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        cam = self.generate_cam(input_image, target_class)

        input_size = input_image.shape[-2:]
        cam_resized = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
        cam_resized = F.interpolate(
            cam_resized,
            size=input_size,
            mode='bilinear',
            align_corners=False
        ).squeeze().numpy()

        input_image.requires_grad = True
        self.model.zero_grad()

        output = self.model(input_image)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1.0
        output.backward(gradient=one_hot)

        guided_grads = input_image.grad.data.squeeze().cpu().numpy()
        guided_grads = np.transpose(guided_grads, (1, 2, 0))  # [H, W, C]

        guided_grads = (guided_grads - guided_grads.min()) / (guided_grads.max() - guided_grads.min() + 1e-8)

        guided_gradcam = guided_grads * cam_resized[..., np.newaxis]

        return guided_gradcam
