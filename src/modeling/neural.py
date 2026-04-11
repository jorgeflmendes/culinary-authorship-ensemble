"""Neural architectures and training utilities."""

import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.model_selection import train_test_split

from ..runtime import DEVICE, USE_GPU, console

class ImprovedMLP(nn.Module):
    """Improved MLP with residual connections"""
    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.input_bn = nn.BatchNorm1d(input_dim)

        self.encoder1 = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.45),
        )

        self.encoder2 = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.40),
        )

        self.encoder3 = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.35),
        )

        self.encoder4 = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
        )

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.input_bn(x)

        h1 = self.encoder1(x)
        h2 = self.encoder2(h1) + h1
        h3 = self.encoder3(h2)
        h4 = self.encoder4(h3)

        return self.classifier(h4)

def train_mlp(X_train_fold, y_train_fold, input_dim, num_classes, config):
    model = ImprovedMLP(input_dim, num_classes).to(DEVICE)
    optimizer = AdamW(
        model.parameters(),
        lr=config.MLP_LR,
        weight_decay=config.MLP_WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss(
        label_smoothing=config.MLP_LABEL_SMOOTHING
    )

    X_train_inner, X_val_inner, y_train_inner, y_val_inner = (
        train_test_split(
            X_train_fold,
            y_train_fold,
            test_size=0.15,
            random_state=config.RANDOM_STATE,
            stratify=y_train_fold,
        )
    )

    if not isinstance(X_train_inner, np.ndarray):
        X_train_inner = X_train_inner.toarray()
        X_val_inner = X_val_inner.toarray()

    g = torch.Generator()
    g.manual_seed(config.RANDOM_STATE)

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train_inner, dtype=torch.float32),
            torch.tensor(y_train_inner),
        ),
        batch_size=config.MLP_BATCH_SIZE,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_val_inner, dtype=torch.float32),
            torch.tensor(y_val_inner),
        ),
        batch_size=config.MLP_BATCH_SIZE * 2,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=len(train_loader) * config.MLP_EPOCHS,
        eta_min=1e-7,
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=(USE_GPU and config.MLP_USE_AMP)
    )

    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(config.MLP_EPOCHS):
        model.train()
        for features, labels in train_loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE).long()

            with torch.cuda.amp.autocast(
                enabled=(USE_GPU and config.MLP_USE_AMP)
            ):
                outputs = model(features)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for features, labels in val_loader:
                with torch.cuda.amp.autocast(
                    enabled=(USE_GPU and config.MLP_USE_AMP)
                ):
                    val_loss += criterion(
                        model(features.to(DEVICE)),
                        labels.to(DEVICE).long(),
                    ).item()

        avg_val_loss = val_loss / len(val_loader)

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.MLP_PATIENCE:
            break

    return model

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, max(channels // reduction, 8))
        self.fc2 = nn.Linear(max(channels // reduction, 8), channels)

    def forward(self, x):
        b, c, _ = x.size()
        s = F.adaptive_avg_pool1d(x, 1).view(b, c)
        e = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).view(b, c, 1)
        return x * e

class MultiHeadAttentionPooling(nn.Module):
    def __init__(self, in_dim, heads=6):
        super().__init__()
        self.heads = heads
        self.proj = nn.Linear(in_dim, heads)
        self.scale = 1.0 / (in_dim**0.5)

    def forward(self, x):
        x = x.transpose(1, 2)
        attn_logits = self.proj(x) * self.scale
        attn_weights = F.softmax(attn_logits, dim=1)
        weighted = torch.einsum("bsh,bsc->bhc", attn_weights, x)
        return weighted.flatten(1)

class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(
            in_channels, out_channels, 1, bias=False
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)

class EnhancedTextCNN(nn.Module):
    """Enhanced CNN with more capacity"""
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        n_filters,
        filter_sizes,
        num_classes,
        dropout,
        num_extra_features,
        pretrained_embedding=None,
        attn_heads=6,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )
        if pretrained_embedding is not None:
            self.embedding.weight.data.copy_(pretrained_embedding)
            self.embedding.weight.requires_grad = True

        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    DepthwiseSeparableConv1d(
                        embedding_dim, n_filters, fs, padding=fs // 2
                    ),
                    SEBlock(n_filters),
                )
                for fs in filter_sizes
            ]
        )

        self.att_pools = nn.ModuleList(
            [
                MultiHeadAttentionPooling(n_filters, heads=attn_heads)
                for _ in filter_sizes
            ]
        )

        total_filters = n_filters * len(filter_sizes) * attn_heads
        fusion_dim = total_filters + num_extra_features

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 1536),
            nn.LayerNorm(1536),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(1536, 768),
            nn.LayerNorm(768),
            nn.SiLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(768, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(384, num_classes),
        )

    def forward(self, text, extra_features):
        emb = self.embedding(text).permute(0, 2, 1)
        pooled_outs = [
            att(conv(emb))
            for conv, att in zip(self.convs, self.att_pools)
        ]
        cat = torch.cat(pooled_outs, dim=1)
        cat = torch.cat((cat, extra_features), dim=1)
        return self.fusion(cat)

def load_glove_embeddings(path, word_index, max_vocab_size, embed_dim):
    if not os.path.exists(path):
        raise FileNotFoundError(f"GloVe file not found at '{path}'.")

    console.print("  [yellow]→[/yellow] Loading GloVe embeddings...")

    embeddings_index = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            coefs = np.asarray(values[1:], dtype="float32")
            embeddings_index[word] = coefs

    embedding_matrix = np.zeros((max_vocab_size, embed_dim))
    for word, i in word_index.items():
        if i >= max_vocab_size:
            continue
        embedding_vector = embeddings_index.get(word)
        if embedding_vector is not None:
            embedding_matrix[i] = embedding_vector

    return torch.tensor(embedding_matrix, dtype=torch.float32)

class CNNTensorDataset(Dataset):
    def __init__(self, text, extra_feats, labels):
        self.text = torch.tensor(text, dtype=torch.long)
        self.extra_feats = torch.tensor(extra_feats, dtype=torch.float32)
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.text[idx],
            self.extra_feats[idx],
            self.labels[idx],
        )

def train_fixed_cnn(
    model,
    X_train_text,
    X_train_extra,
    y_train_fold,
    X_val_text,
    X_val_extra,
    y_val_fold,
    config,
):
    optimizer = AdamW(
        model.parameters(), lr=config.CNN_LR, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.12)

    g = torch.Generator()
    g.manual_seed(config.RANDOM_STATE)

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    train_loader = DataLoader(
        CNNTensorDataset(X_train_text, X_train_extra, y_train_fold),
        batch_size=config.CNN_BATCH_SIZE,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        CNNTensorDataset(X_val_text, X_val_extra, y_val_fold),
        batch_size=config.CNN_BATCH_SIZE * 2,
    )

    scheduler = OneCycleLR(
        optimizer,
        max_lr=config.CNN_LR,
        epochs=config.CNN_EPOCHS,
        steps_per_epoch=len(train_loader),
    )

    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(config.CNN_EPOCHS):
        model.train()
        for text, extra, labels in train_loader:
            text = text.to(DEVICE)
            extra = extra.to(DEVICE)
            labels = labels.to(DEVICE).long()

            optimizer.zero_grad()
            outputs = model(text, extra)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for text, extra, labels in val_loader:
                val_loss += criterion(
                    model(text.to(DEVICE), extra.to(DEVICE)),
                    labels.to(DEVICE).long(),
                ).item()

        avg_val_loss = val_loss / len(val_loader)

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.CNN_PATIENCE:
            break

    return model

