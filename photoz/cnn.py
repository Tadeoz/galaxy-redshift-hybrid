"""Two-branch network after the UCLA Astrophysics Data Lab design.

One branch reads the five-band image and the other the five magnitudes. Their outputs are
joined into 232 features, and a single linear layer turns the features into a redshift.
Batch normalization is an addition to the original design.
"""
import torch
from torch import nn


class RedshiftCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, channels = [], 5
        for width, pool in ((32, True), (64, True), (128, True), (256, True), (256, True),
                            (512, False), (512, False)):
            layers += [nn.Conv2d(channels, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU()]
            if pool:
                layers.append(nn.MaxPool2d(2))
            channels = width
        self.image_branch = nn.Sequential(
            *layers, nn.Flatten(), nn.Linear(512 * 2 * 2, 512), nn.Tanh(), nn.Dropout(0.2),
            nn.Linear(512, 128), nn.Tanh(), nn.Linear(128, 32), nn.Tanh())
        dense, inputs = [], 5
        for _ in range(6):
            dense += [nn.Linear(inputs, 200), nn.ReLU()]
            inputs = 200
        self.magnitude_branch = nn.Sequential(*dense)
        self.output = nn.Linear(232, 1)

    def features(self, images, mags):
        return torch.cat([self.image_branch(images), self.magnitude_branch(mags)], dim=1)

    def forward(self, images, mags):
        return self.output(self.features(images, mags)).squeeze(1)


def augment(images):
    """Random quarter turns and mirror images. The sky has no preferred direction."""
    images = torch.rot90(images, int(torch.randint(4, (1,))), dims=(2, 3))
    return images.flip(3) if torch.rand(1) < 0.5 else images
