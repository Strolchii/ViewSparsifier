import timm
import torch

import torch.nn as nn


class CropModel(nn.Module):
    def __init__(self, input_model, 
                 views_per_sample,
                 image_size, 
                 fusion_dropout,
                 ):
        super(CropModel, self).__init__()

        self.views_per_sample = views_per_sample
        self.n = input_model

        if "precalc" not in input_model:
            if "vit" in input_model or 'eva02' in input_model:
                self.input_model = timm.create_model(input_model, pretrained=True, num_classes=0, img_size=image_size)
            else:
                self.input_model = timm.create_model(input_model, pretrained=True, num_classes=0)
            self.feature_dim = self.input_model.num_features

        else:
            self.input_model = 'precalc'
            if 'dinov2' in input_model:
                self.feature_dim = 1536 
            elif 'eva02' in input_model:
                if 'enormous' in input_model:
                    self.feature_dim = 1792
                else:
                    self.feature_dim = 1024 
            elif 'so150m2' in input_model:
                self.feature_dim = 832
            elif 'so400m' in input_model:
                self.feature_dim = 1152
            elif 'siglip2-giant' in input_model:
                self.feature_dim = 1536
            elif 'laion' in input_model:
                self.feature_dim = 1024
                
        self.positional_encoding = nn.Parameter(torch.randn(1, views_per_sample, self.feature_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.feature_dim, 
            dim_feedforward=1024,
            nhead=8, 
            batch_first=True,
            dropout=fusion_dropout,
        )
        self.viewXfusion = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.head_method = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim//2),
            nn.PReLU(),
            nn.Linear(self.feature_dim//2, 1),
        )

    def forward(self, x):
        # x: [batch_size, views_per_sample, C, H, W]
        # views_per_sample == config.ones_count

        if self.input_model != 'precalc':
            batch_size, views_per_sample, C, H, W = x.shape
            x = x.view(batch_size*views_per_sample, C, H, W)  
            img_features = self.input_model(x)  
            feat_dim = img_features.shape[-1]
            img_features = img_features.view(batch_size, views_per_sample, feat_dim)  
        else:
            batch_size, views_per_sample, feat_dim = x.shape
            img_features = x

        img_features = img_features + self.positional_encoding
        transformer_features = self.viewXfusion(img_features)
        final_feature = transformer_features.mean(dim=1)  
        pred = self.head_method(final_feature)

        return pred
