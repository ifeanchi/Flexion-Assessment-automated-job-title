"""Fine-tuned transformer encoder with an ordinal head.

One model serves every skill area. The input is a text pair, (skill name and
rubric, narrative), so the model is conditioned on the rubric rather than having
one head or one model per skill.

Two heads share the encoder:

* level        CORAL (Cao et al., 2020): three binary questions, "at least
               competent?", "at least expert?", "at least master?", sharing one
               weight vector with a separate bias each. That bakes the ordering
               into the model. `head="softmax"` gives a plain four-way classifier
               to compare against.
* sufficiency  one logit: does this narrative contain enough to rate at all?
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from ..taxonomy import Taxonomy, load_taxonomy
from .base import Item

N_LEVELS = 4


@dataclass
class EncoderConfig:
    base: str = "distilroberta-base"
    head: str = "coral"  # or "softmax"
    max_length: int = 160
    epochs: int = 4
    batch_size: int = 32
    lr: float = 3e-5
    head_lr: float = 1e-3
    # CORAL's three cutpoints are scalars that must end up several logits
    # apart. Adam moves a parameter by at most about `lr` per step, so at the
    # head's 1e-3 they cannot get there in a few hundred steps and the model
    # collapses towards predicting only the two extreme levels (QWK 0.81 on the
    # first run). They get their own, larger rate and start from class priors.
    cutpoint_lr: float = 2e-2
    warmup: float = 0.1
    seed: int = 13


class OrdinalEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, head: str):
        super().__init__()
        self.encoder = encoder
        self.head = head
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        if head == "coral":
            self.level = nn.Linear(hidden, 1, bias=False)
            self.cutpoints = nn.Parameter(torch.zeros(N_LEVELS - 1))
        else:
            self.level = nn.Linear(hidden, N_LEVELS)
        self.sufficiency = nn.Linear(hidden, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(states.dtype)
        pooled = self.dropout((states * mask).sum(1) / mask.sum(1).clamp(min=1.0))
        level = self.level(pooled)
        if self.head == "coral":
            level = level + self.cutpoints  # (n, 3): logit of P(level > k)
        return level, self.sufficiency(pooled).squeeze(-1)


def level_probabilities(level_logits: torch.Tensor, head: str) -> torch.Tensor:
    if head != "coral":
        return level_logits.softmax(dim=-1)
    exceed = level_logits.sigmoid()  # P(level > 0), P(level > 1), P(level > 2)
    ones, zeros = torch.ones_like(exceed[:, :1]), torch.zeros_like(exceed[:, :1])
    p = torch.cat([ones, exceed], dim=1) - torch.cat([exceed, zeros], dim=1)
    # The cutpoints are not forced to be ordered, so guard against tiny
    # negative differences.
    p = p.clamp(min=1e-6)
    return p / p.sum(dim=1, keepdim=True)


def _loss(level_logits, sufficiency_logit, ranks, sufficient, head: str) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(sufficiency_logit, sufficient.float())
    if sufficient.any():
        rated = level_logits[sufficient]
        target = ranks[sufficient]
        if head == "coral":
            thresholds = torch.arange(N_LEVELS - 1, device=target.device)
            cumulative = (target.unsqueeze(1) > thresholds).float()
            loss = loss + nn.functional.binary_cross_entropy_with_logits(rated, cumulative)
        else:
            loss = loss + nn.functional.cross_entropy(rated, target)
    return loss


class EncoderClassifier:
    def __init__(
        self,
        model: OrdinalEncoder,
        tokenizer,
        config: EncoderConfig,
        version: str,
        taxonomy: Taxonomy | None = None,
        device: str | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.version = version
        self.taxonomy = taxonomy or load_taxonomy()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def encode(self, items: Sequence[Item]) -> dict[str, torch.Tensor]:
        return self.tokenizer(
            [self.taxonomy.prompt(skill_id) for skill_id, _ in items],
            [text for _, text in items],
            truncation="only_second",
            max_length=self.config.max_length,
            padding=True,
            return_tensors="pt",
        )

    @torch.inference_mode()
    def predict(self, items: Sequence[Item], batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
        if not items:
            return np.zeros((0, N_LEVELS)), np.zeros(0)
        # Batch similar lengths together so short narratives are not padded to
        # the length of the longest one.
        order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
        probabilities = np.zeros((len(items), N_LEVELS))
        sufficiency = np.zeros(len(items))
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch = self.encode([items[i] for i in rows]).to(self.device)
            with torch.autocast("cuda", enabled=self.device == "cuda"):
                level_logits, sufficiency_logit = self.model(batch["input_ids"], batch["attention_mask"])
            probabilities[rows] = level_probabilities(level_logits.float(), self.config.head).cpu().numpy()
            sufficiency[rows] = sufficiency_logit.float().sigmoid().cpu().numpy()
        return probabilities, sufficiency

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), directory / "weights.pt")
        self.model.encoder.config.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        (directory / "encoder.json").write_text(
            json.dumps({"config": asdict(self.config), "version": self.version}, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path, device: str | None = None) -> "EncoderClassifier":
        blob = json.loads((directory / "encoder.json").read_text(encoding="utf-8"))
        config = EncoderConfig(**blob["config"])
        # Build the architecture from the saved config, so loading never needs
        # to download the base model.
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(directory))
        model = OrdinalEncoder(encoder, config.head)
        model.load_state_dict(torch.load(directory / "weights.pt", map_location="cpu", weights_only=True))
        return cls(model, AutoTokenizer.from_pretrained(directory), config, blob["version"], device=device)


def train_encoder(
    train_items: Sequence[Item],
    train_ranks: Sequence[int | None],
    config: EncoderConfig,
    version: str,
    on_epoch: Callable[[int, float, "EncoderClassifier"], float] | None = None,
) -> EncoderClassifier:
    """Fine-tunes and returns the classifier from the best epoch.

    `on_epoch(epoch, train_loss, classifier)` returns a validation score, higher
    is better; the weights from the best-scoring epoch are kept.
    """
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.base)
    model = OrdinalEncoder(AutoModel.from_pretrained(config.base), config.head)
    classifier = EncoderClassifier(model, tokenizer, config, version)
    device = classifier.device

    ranks = torch.tensor([r if r is not None else 0 for r in train_ranks])
    sufficient = torch.tensor([r is not None for r in train_ranks])

    groups = [
        {"params": model.encoder.parameters(), "lr": config.lr},
        {
            "params": [
                p for n, p in model.named_parameters() if not n.startswith("encoder.") and n != "cutpoints"
            ],
            "lr": config.head_lr,
        },
    ]
    if config.head == "coral":
        # Start each cutpoint at the log-odds of exceeding that level in the
        # training data, which is where they would sit for an uninformative input.
        rated = ranks[sufficient]
        exceed = torch.stack([(rated > k).float().mean() for k in range(N_LEVELS - 1)]).clamp(0.02, 0.98)
        model.cutpoints.data = torch.logit(exceed).to(device)
        groups.append({"params": [model.cutpoints], "lr": config.cutpoint_lr, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = config.epochs * int(np.ceil(len(train_items) / config.batch_size))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(config.warmup * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best_score, best_state = -np.inf, None
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(len(train_items))
        total = 0.0
        for start in range(0, len(order), config.batch_size):
            rows = order[start : start + config.batch_size]
            batch = classifier.encode([train_items[i] for i in rows]).to(device)
            with torch.autocast("cuda", enabled=device == "cuda"):
                level_logits, sufficiency_logit = model(batch["input_ids"], batch["attention_mask"])
            loss = _loss(
                level_logits.float(),
                sufficiency_logit.float(),
                ranks[rows].to(device),
                sufficient[rows].to(device),
                config.head,
            )
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(rows)
        model.eval()
        train_loss = total / len(train_items)
        score = on_epoch(epoch, train_loss, classifier) if on_epoch else -train_loss
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(device).eval()
    return classifier
