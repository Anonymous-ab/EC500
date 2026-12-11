"""ResNet50 + GRU architecture (copied from the supplied baseline training script)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.utils.rnn import pack_padded_sequence

class ResNet50FeatureExtractor(nn.Module):

    def __init__(self, weights='IMAGENET1K_V2'):
        super().__init__()
        try:
            from torchvision.models import resnet50, ResNet50_Weights
            weight_map = {'IMAGENET1K_V1': ResNet50_Weights.IMAGENET1K_V1, 'IMAGENET1K_V2': ResNet50_Weights.IMAGENET1K_V2, 'DEFAULT': ResNet50_Weights.DEFAULT, 'NONE': None}
            if weights not in weight_map:
                raise ValueError(f'Unsupported ResNet weight choice: {weights}')
            backbone = resnet50(weights=weight_map[weights])
        except ImportError:
            from torchvision.models import resnet50
            if weights == 'NONE':
                backbone = resnet50(pretrained=False)
            else:
                print('WARNING: older torchvision API; loading legacy ImageNet pretrained ResNet50 weights.')
                backbone = resnet50(pretrained=True)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.output_dim = 2048
        self.weights_name = weights

    def forward(self, x):
        x = self.features(x)
        return torch.flatten(x, 1)

class CovidResNetGRU(nn.Module):

    def __init__(self, num_classes=2, gru_hidden_size=128, dropout_p=0.2, cnn_chunk_size=8, use_checkpoint=True, resnet_weights='IMAGENET1K_V2'):
        super().__init__()
        self.cnn = ResNet50FeatureExtractor(weights=resnet_weights)
        self.feature_bn = nn.BatchNorm1d(self.cnn.output_dim)
        self.feature_dropout = nn.Dropout(p=dropout_p)
        self.gru = nn.GRU(input_size=self.cnn.output_dim, hidden_size=gru_hidden_size, num_layers=1, batch_first=True, bidirectional=False)
        self.classifier_dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(gru_hidden_size, num_classes)
        self.cnn_chunk_size = cnn_chunk_size
        self.use_checkpoint = use_checkpoint

    def _encode_slices(self, slices):
        feature_parts = []
        for start in range(0, slices.size(0), self.cnn_chunk_size):
            chunk = slices[start:start + self.cnn_chunk_size]
            if self.training and self.use_checkpoint and torch.is_grad_enabled():
                features = checkpoint(self.cnn, chunk, use_reentrant=False)
            else:
                features = self.cnn(chunk)
            feature_parts.append(features)
        features = torch.cat(feature_parts, dim=0)
        if self.training and features.size(0) == 1:
            features = F.batch_norm(features, self.feature_bn.running_mean, self.feature_bn.running_var, self.feature_bn.weight, self.feature_bn.bias, training=False, momentum=0.0, eps=self.feature_bn.eps)
        else:
            features = self.feature_bn(features)
        return self.feature_dropout(features)

    def forward(self, images, lengths):
        batch_size, max_len, channels, height, width = images.shape
        time_ids = torch.arange(max_len, device=images.device).unsqueeze(0)
        valid_mask = time_ids < lengths.to(images.device).unsqueeze(1)
        flat_images = images.reshape(batch_size * max_len, channels, height, width)
        valid_indices = valid_mask.reshape(-1).nonzero(as_tuple=True)[0]
        valid_images = flat_images.index_select(0, valid_indices)
        valid_features = self._encode_slices(valid_images)
        all_features = valid_features.new_zeros(batch_size * max_len, self.cnn.output_dim)
        all_features = all_features.index_copy(0, valid_indices, valid_features)
        sequence_features = all_features.view(batch_size, max_len, self.cnn.output_dim)
        packed = pack_padded_sequence(sequence_features, lengths.detach().cpu(), batch_first=True, enforce_sorted=False)
        _, final_hidden = self.gru(packed)
        scan_representation = final_hidden[-1]
        scan_representation = self.classifier_dropout(scan_representation)
        logits = self.classifier(scan_representation)
        return logits
