"""Keras 3 (PyTorch backend) RGB Image-to-LaTeX model: DenseNet121 + 2D PE + Transformer."""

import math
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("KERAS_HOME", str(ROOT / ".keras_home"))

import keras
from keras import layers, ops


@keras.saving.register_keras_serializable(package="hme100k")
class PositionalEncoding2D(layers.Layer):
    """Fixed 2D sinusoidal positional encoding added to (B, H, W, C) feature maps."""

    def __init__(self, height: int = 16, width: int = 32, hidden_dim: int = 256, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if hidden_dim % 4 != 0:
            raise ValueError("hidden_dim must be divisible by 4 for 2D positional encoding.")
        self.height = height
        self.width = width
        self.hidden_dim = hidden_dim

    def build(self, input_shape) -> None:
        half_dim = self.hidden_dim // 2
        div_term = [
            math.exp(-(i * math.log(10000.0)) / half_dim)
            for i in range(0, half_dim, 2)
        ]

        pe_y = [[0.0] * half_dim for _ in range(self.height)]
        for y in range(self.height):
            for k, d in enumerate(div_term):
                pe_y[y][2 * k] = math.sin(y * d)
                pe_y[y][2 * k + 1] = math.cos(y * d)

        pe_x = [[0.0] * half_dim for _ in range(self.width)]
        for x in range(self.width):
            for k, d in enumerate(div_term):
                pe_x[x][2 * k] = math.sin(x * d)
                pe_x[x][2 * k + 1] = math.cos(x * d)

        grid = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                row.append(pe_y[y] + pe_x[x])
            grid.append(row)

        grid_np = np.asarray(grid, dtype=np.float32)
        self.pe = self.add_weight(
            name="pe",
            shape=(self.height, self.width, self.hidden_dim),
            initializer=keras.initializers.Constant(grid_np),
            trainable=False,
        )
        super().build(input_shape)

    def call(self, inputs):
        pe = ops.cast(self.pe, inputs.dtype)
        return inputs + ops.expand_dims(pe, axis=0)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "height": self.height,
            "width": self.width,
            "hidden_dim": self.hidden_dim,
        })
        return config


@keras.saving.register_keras_serializable(package="hme100k")
class TransformerEncoderBlock(layers.Layer):
    """Pre-LN Transformer encoder block for global 2D visual reasoning."""

    def __init__(self, hidden_dim: int = 256, num_heads: int = 8, dropout: float = 0.15, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout

        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=hidden_dim // num_heads,
            dropout=dropout,
        )
        self.drop1 = layers.Dropout(dropout)

        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        self.ffn_dense1 = layers.Dense(hidden_dim * 4, activation="gelu")
        self.ffn_drop = layers.Dropout(dropout)
        self.ffn_dense2 = layers.Dense(hidden_dim)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training: bool = False):
        h = self.norm1(x)
        attn_out = self.attn(query=h, value=h, key=h, training=training)
        x = x + self.drop1(attn_out, training=training)

        h = self.norm2(x)
        h = self.ffn_dense1(h)
        h = self.ffn_drop(h, training=training)
        h = self.ffn_dense2(h)
        return x + self.drop2(h, training=training)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "dropout": self.dropout_rate,
        })
        return config


@keras.saving.register_keras_serializable(package="hme100k")
class TransformerDecoderBlock(layers.Layer):
    """Pre-LN Transformer decoder block with causal self-attention and visual cross-attention."""

    def __init__(self, hidden_dim: int = 256, num_heads: int = 8, dropout: float = 0.15, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout

        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.self_attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=hidden_dim // num_heads,
            dropout=dropout,
        )
        self.drop1 = layers.Dropout(dropout)

        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        self.cross_attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=hidden_dim // num_heads,
            dropout=dropout,
        )
        self.drop2 = layers.Dropout(dropout)

        self.norm3 = layers.LayerNormalization(epsilon=1e-5)
        self.ffn_dense1 = layers.Dense(hidden_dim * 4, activation="gelu")
        self.ffn_drop = layers.Dropout(dropout)
        self.ffn_dense2 = layers.Dense(hidden_dim)
        self.drop3 = layers.Dropout(dropout)

    def call(self, x, memory, padding_mask=None, training: bool = False):
        h = self.norm1(x)
        attn_mask = None
        if padding_mask is not None:
            # padding_mask: (B, L) True = valid token
            attn_mask = ops.expand_dims(padding_mask, axis=1)
        self_out = self.self_attn(
            query=h,
            value=h,
            key=h,
            attention_mask=attn_mask,
            use_causal_mask=True,
            training=training,
        )
        x = x + self.drop1(self_out, training=training)

        h = self.norm2(x)
        cross_out = self.cross_attn(
            query=h,
            value=memory,
            key=memory,
            training=training,
        )
        x = x + self.drop2(cross_out, training=training)

        h = self.norm3(x)
        h = self.ffn_dense1(h)
        h = self.ffn_drop(h, training=training)
        h = self.ffn_dense2(h)
        return x + self.drop3(h, training=training)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "dropout": self.dropout_rate,
        })
        return config


@keras.saving.register_keras_serializable(package="hme100k")
class HME100KModel(keras.Model):
    """Full-RGB Image-to-LaTeX model: DenseNet121 (16x32) + 2D PE + Transformer encoder/decoder."""

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 256,
        max_length: int = 384,
        num_heads: int = 8,
        encoder_layers: int = 2,
        decoder_layers: int = 4,
        dropout: float = 0.15,
        pretrained_backbone: bool = True,
        pad_id: int = 0,
        feat_width: int = 32,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        feat_width = int(feat_width)
        if feat_width not in (32, 64):
            raise ValueError(f"feat_width must be 32 or 64, got {feat_width}")
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.max_length = int(max_length)
        self.num_heads = int(num_heads)
        self.encoder_layers_count = int(encoder_layers)
        self.decoder_layers_count = int(decoder_layers)
        self.dropout_rate = float(dropout)
        self.pretrained_backbone = bool(pretrained_backbone)
        self.pad_id = int(pad_id)
        self.feat_width = feat_width

        weights = "imagenet" if pretrained_backbone else None
        base_cnn = keras.applications.DenseNet121(
            include_top=False,
            weights=weights,
            input_shape=(128, 512, 3),
        )
        # conv3_block12_concat has shape (B, 16, 64, 512) for (128, 512, 3) input
        feat_out = base_cnn.get_layer("conv3_block12_concat").output
        self.backbone = keras.Model(inputs=base_cnn.input, outputs=feat_out, name="densenet_stage3")

        # Downsample width 64 -> feat_width while keeping height = 16 -> (B, 16, feat_width, hidden_dim)
        stride_w = 2 if self.feat_width == 32 else 1
        self.proj_conv = layers.Conv2D(
            hidden_dim,
            kernel_size=3,
            strides=(1, stride_w),
            padding="same",
            use_bias=False,
        )
        self.proj_norm = layers.LayerNormalization(epsilon=1e-5)
        self.pos_encoding_2d = PositionalEncoding2D(height=16, width=self.feat_width, hidden_dim=hidden_dim)

        self.encoder_blocks = [
            TransformerEncoderBlock(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(encoder_layers)
        ]

        self.token_embedding = layers.Embedding(vocab_size, hidden_dim)
        self.pos_embedding = layers.Embedding(max_length, hidden_dim)
        self.emb_dropout = layers.Dropout(dropout)

        self.decoder_blocks = [
            TransformerDecoderBlock(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(decoder_layers)
        ]
        self.final_norm = layers.LayerNormalization(epsilon=1e-5)
        self.classifier = layers.Dense(vocab_size)

    def encode(self, images, training: bool = False):
        # images: (B, 128, 512, 3) in [0, 255]
        x = ops.cast(images, "float32") / 255.0
        mean = ops.convert_to_tensor([0.485, 0.456, 0.406], dtype="float32")
        std = ops.convert_to_tensor([0.229, 0.224, 0.225], dtype="float32")
        x = (x - mean) / std

        feats = self.backbone(x, training=training)
        feats = self.proj_conv(feats)
        feats = self.proj_norm(feats)
        feats = self.pos_encoding_2d(feats)

        batch_size = ops.shape(feats)[0]
        memory = ops.reshape(feats, (batch_size, 16 * self.feat_width, self.hidden_dim))
        for block in self.encoder_blocks:
            memory = block(memory, training=training)
        return memory

    def decode(self, decoder_ids, memory, training: bool = False):
        seq_len = ops.shape(decoder_ids)[1]
        positions = ops.expand_dims(ops.arange(seq_len, dtype="int32"), axis=0)
        x = self.token_embedding(decoder_ids) + self.pos_embedding(positions)
        x = self.emb_dropout(x, training=training)

        padding_mask = ops.not_equal(decoder_ids, self.pad_id)
        for block in self.decoder_blocks:
            x = block(x, memory=memory, padding_mask=padding_mask, training=training)

        x = self.final_norm(x)
        return self.classifier(x)

    def call(self, inputs, training: bool = False):
        images = inputs["images"]
        decoder_ids = inputs["decoder_ids"]
        memory = self.encode(images, training=training)
        return self.decode(decoder_ids, memory, training=training)

    def get_config(self) -> Dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "hidden_dim": self.hidden_dim,
            "max_length": self.max_length,
            "num_heads": self.num_heads,
            "encoder_layers": self.encoder_layers_count,
            "decoder_layers": self.decoder_layers_count,
            "dropout": self.dropout_rate,
            "pretrained_backbone": False,  # weights are loaded from .keras checkpoint
            "pad_id": self.pad_id,
            "feat_width": self.feat_width,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]):
        return cls(**config)


@keras.saving.register_keras_serializable(package="hme100k")
class MaskedSparseCategoricalCrossentropy(keras.losses.Loss):
    """Cross-entropy ignoring PAD tokens with optional label smoothing."""

    def __init__(self, label_smoothing: float = 0.1, pad_id: int = 0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.label_smoothing = float(label_smoothing)
        self.pad_id = int(pad_id)

    def call(self, y_true, y_pred):
        y_true = ops.cast(y_true, "int32")
        mask = ops.cast(ops.not_equal(y_true, self.pad_id), "float32")
        vocab_size = ops.shape(y_pred)[-1]

        if self.label_smoothing > 0.0:
            one_hot = ops.one_hot(y_true, vocab_size)
            smooth = self.label_smoothing / ops.cast(vocab_size, "float32")
            soft_targets = one_hot * (1.0 - self.label_smoothing) + smooth
            loss = keras.losses.categorical_crossentropy(
                soft_targets, y_pred, from_logits=True
            )
        else:
            loss = keras.losses.sparse_categorical_crossentropy(
                y_true, y_pred, from_logits=True
            )

        loss = loss * mask
        return ops.sum(loss) / ops.maximum(ops.sum(mask), 1.0)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "label_smoothing": self.label_smoothing,
            "pad_id": self.pad_id,
        })
        return config


@keras.saving.register_keras_serializable(package="hme100k")
class MaskedTokenAccuracy(keras.metrics.Metric):
    """Token accuracy ignoring PAD tokens."""

    def __init__(self, pad_id: int = 0, name: str = "token_acc", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)
        self.pad_id = int(pad_id)
        self.correct = self.add_weight(name="correct", initializer="zeros")
        self.total = self.add_weight(name="total", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = ops.cast(y_true, "int32")
        preds = ops.cast(ops.argmax(y_pred, axis=-1), "int32")
        valid = ops.not_equal(y_true, self.pad_id)
        matches = ops.logical_and(ops.equal(preds, y_true), valid)
        self.correct.assign_add(ops.sum(ops.cast(matches, "float32")))
        self.total.assign_add(ops.sum(ops.cast(valid, "float32")))

    def result(self):
        return self.correct / ops.maximum(self.total, 1.0)

    def reset_state(self):
        self.correct.assign(0.0)
        self.total.assign(0.0)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"pad_id": self.pad_id})
        return config


@keras.saving.register_keras_serializable(package="hme100k")
class TeacherForcedExactMatch(keras.metrics.Metric):
    """Sequence-level teacher-forced exact match ignoring PAD tokens."""

    def __init__(self, pad_id: int = 0, name: str = "tf_em", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)
        self.pad_id = int(pad_id)
        self.exact = self.add_weight(name="exact", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = ops.cast(y_true, "int32")
        preds = ops.cast(ops.argmax(y_pred, axis=-1), "int32")
        valid = ops.not_equal(y_true, self.pad_id)
        matches = ops.logical_or(ops.equal(preds, y_true), ops.logical_not(valid))
        seq_match = ops.all(matches, axis=-1)
        self.exact.assign_add(ops.sum(ops.cast(seq_match, "float32")))
        self.count.assign_add(ops.cast(ops.shape(y_true)[0], "float32"))

    def result(self):
        return self.exact / ops.maximum(self.count, 1.0)

    def reset_state(self):
        self.exact.assign(0.0)
        self.count.assign(0.0)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"pad_id": self.pad_id})
        return config
