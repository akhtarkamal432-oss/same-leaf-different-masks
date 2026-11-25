import torch
from torch import nn
from torch.nn import functional as F

MODELS = ['unet_r34', 'unetpp_r34', 'deeplabv3plus_r34', 'deeplabv3plus_r50',
          'linknet_r18', 'segformer_b2', 'regressor_r34']


class SegFormer(nn.Module):
    def __init__(self, pretrained=True, config_dict=None):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if config_dict is not None:
            self.net = SegformerForSemanticSegmentation(SegformerConfig.from_dict(config_dict))
        elif pretrained:
            # Explicit ImageNet-only initialization; never silently switch to ADE20K.
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                'nvidia/mit-b2', num_labels=3, ignore_mismatched_sizes=True)
        else:
            config = SegformerConfig(num_labels=3, depths=[3, 4, 6, 3],
                hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768)
            self.net = SegformerForSemanticSegmentation(config)

    def forward(self, x):
        logits = self.net(pixel_values=x).logits
        return F.interpolate(logits, x.shape[-2:], mode='bilinear', align_corners=False)


class Regressor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import resnet34, ResNet34_Weights
        self.net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x):
        return torch.sigmoid(self.net(x).squeeze(1))


def build_model(name, pretrained=True, architecture=None):
    if name == 'segformer_b2':
        return SegFormer(pretrained, architecture)
    if name == 'regressor_r34':
        return Regressor(pretrained)
    import segmentation_models_pytorch as smp
    spec = {'unet_r34': (smp.Unet, 'resnet34'),
            'unetpp_r34': (smp.UnetPlusPlus, 'resnet34'),
            'deeplabv3plus_r34': (smp.DeepLabV3Plus, 'resnet34'),
            'deeplabv3plus_r50': (smp.DeepLabV3Plus, 'resnet50'),
            'linknet_r18': (smp.Linknet, 'resnet18')}
    if name not in spec:
        raise ValueError(name)
    cls, encoder = spec[name]
    return cls(encoder_name=encoder, encoder_weights='imagenet' if pretrained else None,
               in_channels=3, classes=3)


def architecture_config(model, name):
    return model.net.config.to_dict() if name == 'segformer_b2' else None
