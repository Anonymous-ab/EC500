"""MedicalNet 3D ResNet + spatial-attention architecture (copied from supplied script)."""
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

def conv3x3x3(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

class BasicBlock3D(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)

class Bottleneck3D(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = conv3x3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = nn.Conv3d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)

RESNET_CONFIGS = {
    10:  (BasicBlock3D, [1, 1, 1, 1]),
    18:  (BasicBlock3D, [2, 2, 2, 2]),
    34:  (BasicBlock3D, [3, 4, 6, 3]),
    50:  (Bottleneck3D, [3, 4, 6, 3]),
    101: (Bottleneck3D, [3, 4, 23, 3]),
    152: (Bottleneck3D, [3, 8, 36, 3]),
    200: (Bottleneck3D, [3, 24, 36, 3]),
}

class MedicalNetResNet3D(nn.Module):
    """MedicalNet-style 3D ResNet; depth must match the pretrained checkpoint."""
    def __init__(self, depth=101, num_classes=2, n_input_channels=1):
        super().__init__()
        if depth not in RESNET_CONFIGS:
            raise ValueError(f"Unsupported ResNet depth {depth}; choose {list(RESNET_CONFIGS)}")
        block, layers = RESNET_CONFIGS[depth]
        self.depth = depth
        self.inplanes = 64
        self.conv1 = nn.Conv3d(n_input_channels, 64, kernel_size=7,
            stride=(1, 2, 2), padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.feature_dim = 512 * block.expansion
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(self.feature_dim, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        outplanes = planes * block.expansion
        downsample = None
        if stride != 1 or self.inplanes != outplanes:
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, outplanes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(outplanes))
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = outplanes
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward_features(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        return x
#        return torch.flatten(self.avgpool(x), 1)

    def forward(self, x):
        return self.fc(self.forward_features(x))

class SpatialAttentionPool3D(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()

        self.attention = nn.Conv3d(
            feature_dim,
            1,
            kernel_size=1,
            bias=False
        )

    def forward(self, feature_map):

        B, C, D, H, W = feature_map.shape
        attention_scores = self.attention(feature_map)
        attention_scores = attention_scores.view(B, 1, -1)
        attention_weights = torch.softmax(
            attention_scores,
            dim=-1
        )

        features = feature_map.view(B, C, -1)

        pooled_features = torch.sum(
            features * attention_weights,
            dim=-1
        )

        return pooled_features

class CovidMedicalNet3D(nn.Module):
    def __init__(self, pretrained_checkpoint=None, resnet_depth=101,
                 fine_tune="layer4_fc", classifier_type="linear",
                 dropout=0.3, mlp_hidden_dims=(512, 128)):
        super().__init__()
        self.backbone = MedicalNetResNet3D(depth=resnet_depth, num_classes=2, n_input_channels=1)
        self.attention_pool = SpatialAttentionPool3D(self.backbone.feature_dim)
        # In inference, the complete fine-tuned checkpoint restores backbone + attention + classifier.
        # Loading original MedicalNet weights is optional and is not needed for evaluation.
        self.pretrained_load_report = (
            load_medicalnet_weights(self.backbone, pretrained_checkpoint)
            if pretrained_checkpoint is not None else None
        )

        self.classifier_type = classifier_type
        self.mlp_hidden_dims = tuple(mlp_hidden_dims)
        # Dropout is applied to the pooled feature vector for both linear and MLP heads.
        self.feature_dropout = nn.Dropout(p=dropout)
        if classifier_type == "linear":
            self.classifier = nn.Linear(self.backbone.feature_dim, 2)
        elif classifier_type == "mlp":
            mlp_layers = []
            in_features = self.backbone.feature_dim
            for hidden_features in mlp_hidden_dims:
                mlp_layers.extend([
                    nn.Linear(in_features, hidden_features),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ])
                in_features = hidden_features
            mlp_layers.append(nn.Linear(in_features, 2))
            self.classifier = nn.Sequential(*mlp_layers)
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")

        self.fine_tune = fine_tune
        self._configure_trainable_layers(fine_tune)

    def _configure_trainable_layers(self, mode):
        for p in self.backbone.parameters():
            p.requires_grad = False
        if mode == "linear":
            pass
        elif mode == "layer4_fc":
            for p in self.backbone.layer4.parameters():
                p.requires_grad = True
        elif mode == "layer3_layer4_fc":
            for name in ("layer3", "layer4"):
                for p in getattr(self.backbone, name).parameters():
                    p.requires_grad = True
        elif mode == "full":
            for p in self.backbone.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown fine-tune mode: {mode}")
        for p in self.classifier.parameters():
            p.requires_grad = True
        for p in self.attention_pool.parameters():
            p.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for name in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"):
                module = getattr(self.backbone, name)
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
        return self


    def forward(self, volume):
    
        # Extract final feature map from ResNet-50
        feature_map = self.backbone.forward_features(volume)

        features = self.attention_pool(feature_map)
        features = self.feature_dropout(features)

        logits = self.classifier(features)
    
        return logits

def load_medicalnet_weights(model, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"MedicalNet pretrained checkpoint not found: {checkpoint_path}")
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = raw.get("state_dict", raw.get("model_state_dict", raw))
    cleaned = {}
    for key, value in state.items():
        while key.startswith("module."):
            key = key[len("module."):]
        if key.startswith(("conv_seg.", "segmentation_head.")):
            continue
        cleaned[key] = value
    model_state = model.state_dict()
    cleaned = {k: v for k, v in cleaned.items()
               if not k.startswith("fc.") and k in model_state
               and model_state[k].shape == v.shape}
    result = model.load_state_dict(cleaned, strict=False)
    loaded_backbone = sum(k.startswith(("conv1.", "bn1.", "layer")) for k in cleaned)
    if loaded_backbone == 0:
        raise RuntimeError(
            f"No MedicalNet backbone weights matched ResNet-{model.depth}. "
            "The checkpoint depth/architecture must match --resnet-depth."
        )
    print(f"Loaded {len(cleaned)} matching MedicalNet tensors for ResNet-{model.depth}; "
          f"missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}")
    return {"checkpoint": str(checkpoint_path), "resnet_depth": model.depth,
            "loaded_tensors": len(cleaned), "missing_keys": result.missing_keys,
            "unexpected_keys": result.unexpected_keys}
