"""Transformer datasets and transformer-specific helpers."""

import numpy as np
import torch
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from torch.optim import AdamW
from torch.utils.data import Dataset

from ..runtime import DEVICE, console

class TransformerDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer.encode_plus(
            str(self.texts[idx]),
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }

def get_llrd_optimizer(model, base_lr, decay_rate):
    optimizer_grouped_parameters = []
    no_decay = ["bias", "LayerNorm.weight"]

    optimizer_grouped_parameters.extend(
        [
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if "deberta.encoder" not in n
                    and not any(nd in n for nd in no_decay)
                ],
                "lr": base_lr,
                "weight_decay": 0.01,
            },
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if "deberta.encoder" not in n
                    and any(nd in n for nd in no_decay)
                ],
                "lr": base_lr,
                "weight_decay": 0.0,
            },
        ]
    )

    num_layers = len(model.deberta.encoder.layer)
    for i in range(num_layers):
        layer_lr = base_lr * (decay_rate ** (num_layers - i))
        optimizer_grouped_parameters.extend(
            [
                {
                    "params": [
                        p
                        for n, p in model.named_parameters()
                        if f"deberta.encoder.layer.{i}." in n
                        and not any(nd in n for nd in no_decay)
                    ],
                    "lr": layer_lr,
                    "weight_decay": 0.01,
                },
                {
                    "params": [
                        p
                        for n, p in model.named_parameters()
                        if f"deberta.encoder.layer.{i}." in n
                        and any(nd in n for nd in no_decay)
                    ],
                    "lr": layer_lr,
                    "weight_decay": 0.0,
                },
            ]
        )

    return AdamW(optimizer_grouped_parameters, lr=base_lr)

def train_transformer_epoch(
    model, data_loader, optimizer, scheduler, accumulation_steps=1
):
    model.train()
    total_loss = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        console=console,
    ) as progress:
        task = progress.add_task(
            "[cyan]Training transformer...", total=len(data_loader)
        )

        for i, batch in enumerate(data_loader):
            outputs = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                labels=batch["labels"].to(DEVICE),
            )
            loss = outputs.loss / accumulation_steps
            total_loss += loss.item()
            loss.backward()

            if (i + 1) % accumulation_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            progress.update(task, advance=1)

    return total_loss * accumulation_steps / len(data_loader)

def get_transformer_predictions(model, data_loader):
    model.eval()
    all_preds = []

    with torch.no_grad():
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
        ) as progress:
            task = progress.add_task(
                "[cyan]Predicting...", total=len(data_loader)
            )

            for batch in data_loader:
                outputs = model(
                    input_ids=batch["input_ids"].to(DEVICE),
                    attention_mask=batch["attention_mask"].to(DEVICE),
                )
                all_preds.append(
                    torch.softmax(outputs.logits, dim=1).cpu().numpy()
                )
                progress.update(task, advance=1)

    return np.vstack(all_preds)

