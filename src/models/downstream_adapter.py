"""Shared feature projection and temporal attention for ordered video segments."""

import torch
import torch.nn as nn

from src.models.query_pooling import ExpressionReadout, QueryPooler
from src.utils.tensors import trunc_normal_


class DownstreamAdapter(nn.Module):
    """Shared low-dimensional adaptation, temporal context and expression readout."""

    def __init__(
        self,
        input_dim=1280,
        embed_dim=512,
        num_heads=16,
        num_segments=8,
        tokens_per_segment=1568,
        use_tsa=True,
        mlp_ratio=4.0,
        depth=3,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        qkv_bias=True,
        num_classes=6,
        complete_block=True,
        dropout=0.1,
        gamma_init=0.1,
        classifier_depth=3,
        segment_pooler_depth=1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.num_segments = num_segments
        self.tokens_per_segment = tokens_per_segment
        self.use_tsa = use_tsa
        self.depth = depth
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout
        self.init_std = init_std

        if use_tsa:
            self.segment_pooler = QueryPooler(
                num_queries=1, embed_dim=embed_dim, num_heads=num_heads,
                mlp_ratio=mlp_ratio, depth=segment_pooler_depth, norm_layer=norm_layer,
                init_std=init_std, qkv_bias=qkv_bias, complete_block=complete_block,
            )
            self.temporal_pos_embed = nn.Parameter(torch.zeros(1, num_segments, embed_dim))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio), dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.temporal_encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=depth, norm=norm_layer(embed_dim),
            )
            self.temporal_dropout = nn.Dropout(dropout)
            self.gate = nn.Sequential(
                norm_layer(embed_dim * 2), nn.Linear(embed_dim * 2, embed_dim),
                nn.GELU(), nn.Dropout(dropout), nn.Linear(embed_dim, embed_dim), nn.Sigmoid(),
            )
            self.enhancement = nn.Sequential(
                norm_layer(embed_dim), nn.Linear(embed_dim, embed_dim),
                nn.GELU(), nn.Dropout(dropout), nn.Linear(embed_dim, embed_dim),
            )
            self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.classifier = ExpressionReadout(
            embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
            depth=classifier_depth, norm_layer=norm_layer, init_std=init_std,
            qkv_bias=qkv_bias, num_classes=num_classes, complete_block=complete_block,
        )
        if use_tsa:
            trunc_normal_(self.temporal_pos_embed, std=init_std)
            for module in (self.gate, self.enhancement):
                for layer in module.modules():
                    if isinstance(layer, nn.Linear):
                        trunc_normal_(layer.weight, std=init_std)
                        nn.init.zeros_(layer.bias)
                    elif isinstance(layer, nn.LayerNorm):
                        nn.init.ones_(layer.weight)
                        nn.init.zeros_(layer.bias)

        # Initialize the projection after the temporal blocks and classifier.
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, embed_dim, bias=True), nn.GELU(), nn.LayerNorm(embed_dim),
        )
        trunc_normal_(self.input_projection[0].weight, std=init_std)
        nn.init.zeros_(self.input_projection[0].bias)
        nn.init.ones_(self.input_projection[2].weight)
        nn.init.zeros_(self.input_projection[2].bias)
        self._shape_logged = False

    def forward(self, segments, return_embeddings=False):
        batch = segments[0].shape[0]

        # All segments share this trainable projection, outside the frozen encoder.
        projected = [self.input_projection(x) for x in segments]
        features = torch.stack(projected, dim=1)
        if self.use_tsa:
            pooled = self.segment_pooler(
                features.reshape(batch * self.num_segments, self.tokens_per_segment, self.embed_dim)
            ).reshape(batch, self.num_segments, self.embed_dim)
            temporal = self.temporal_encoder(self.temporal_dropout(pooled + self.temporal_pos_embed))
            gate = self.gate(torch.cat([pooled, temporal], dim=-1))
            residual = self.enhancement(temporal)
            enhanced = features + self.gamma * gate.unsqueeze(2) * residual.unsqueeze(2)
        else:
            enhanced = features
        if return_embeddings:
            embeddings = [self.classifier.pooler(enhanced[:, i]).squeeze(1) for i in range(self.num_segments)]
            logits = [self.classifier.linear(x) for x in embeddings]
        else:
            embeddings = None
            logits = [self.classifier(enhanced[:, i]) for i in range(self.num_segments)]

        if not self._shape_logged:
            print(f"TSA enabled={self.use_tsa} | projection=Linear -> GELU -> LayerNorm | "
                  f"dim={self.embed_dim} heads={self.num_heads} depth={self.depth} "
                  f"segments={self.num_segments}", flush=True)
            shapes = [
                ("vjepa_segment_before_projection", segments[0]),
                ("segment_after_projection", projected[0]), ("segment_feats", features),
            ]
            if self.use_tsa:
                shapes.extend([("segment_pooled", pooled), ("temporal_context", temporal), ("gate", gate)])
            shapes.extend([("enhanced_feats", enhanced), ("logits[0]", logits[0])])
            for name, tensor in shapes:
                print(f"{name}: {list(tensor.shape)}", flush=True)
            self._shape_logged = True
        return (logits, embeddings) if return_embeddings else logits
