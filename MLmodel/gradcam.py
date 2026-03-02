import torch
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.model.eval()

    def generate(self, input_tensor, class_idx):

        # Forward pass through feature extractor
        features = self.model.features(input_tensor)
        features = F.relu(features)

        # Forward pass through classifier manually
        pooled = F.adaptive_avg_pool2d(features, (1, 1))
        flattened = torch.flatten(pooled, 1)
        output = self.model.classifier(flattened)

        # Select target class
        target = output[:, class_idx]

        # Compute gradients safely
        gradients = torch.autograd.grad(
            outputs=target,
            inputs=features,
            grad_outputs=torch.ones_like(target),
            retain_graph=True
        )[0]

        # Global average pooling on gradients
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)

        # Weighted combination
        cam = torch.sum(weights * features, dim=1)
        cam = F.relu(cam)

        cam = cam.squeeze().detach().cpu().numpy()
        cam = cv2.resize(cam, (224, 224))

        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        return cam