"""Train Scryptsss: a ~30M parameter GPT-style model on screenplay text.

Architecture: GPT-2 (HuggingFace) with a small custom BPE tokenizer.
Target: ~30M parameters, saved as a HuggingFace model for GGUF conversion.
"""
import os
import math
import random
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    get_cosine_schedule_with_warmup,
)

CORPUS_DIR = os.path.expanduser("~/workspace/scryptsss/corpus")
MODEL_DIR = os.path.expanduser("~/workspace/scryptsss/model")
SEQ_LEN = 128
BATCH_SIZE = 4
EPOCHS = 50
LR = 3e-4
WARMUP_STEPS = 50
SEED = 42
CHECKPOINT_EVERY = 10  # epochs

torch.manual_seed(SEED)
random.seed(SEED)
torch.set_num_threads(4)

# ---- tokenizer ----
tokenizer = PreTrainedTokenizerFast(tokenizer_file=os.path.join(MODEL_DIR, "tokenizer.json"))
tokenizer.pad_token = "<|pad|>"
tokenizer.eos_token = "<|endoftext|>"
tokenizer.bos_token = "<|endoftext|>"
VOCAB_SIZE = tokenizer.vocab_size
print("Vocab size:", VOCAB_SIZE)

# ---- data ----
eos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
all_ids = []
for fname in sorted(os.listdir(CORPUS_DIR)):
    if not fname.endswith(".txt"):
        continue
    with open(os.path.join(CORPUS_DIR, fname), encoding="utf-8") as f:
        text = f.read()
    ids = tokenizer.encode(text)
    all_ids.extend(ids + [eos_id])
print("Total tokens:", len(all_ids))

# Chunk into non-overlapping sequences of SEQ_LEN (+1 for labels shift handled by model)
blocks = []
for i in range(0, len(all_ids) - SEQ_LEN, SEQ_LEN):
    blocks.append(all_ids[i : i + SEQ_LEN])
print("Sequences:", len(blocks))


class ScreenplayDataset(Dataset):
    def __len__(self):
        return len(blocks)

    def __getitem__(self, idx):
        ids = torch.tensor(blocks[idx], dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}


def collate(batch):
    input_ids = torch.stack([b["input_ids"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    return {"input_ids": input_ids, "labels": labels}


loader = DataLoader(
    ScreenplayDataset(), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate
)

# ---- model: GPT-2 arch sized to ~30M params ----
config = GPT2Config(
    vocab_size=VOCAB_SIZE,
    n_positions=512,
    n_ctx=512,
    n_embd=512,
    n_layer=9,
    n_head=8,
    bos_token_id=eos_id,
    eos_token_id=eos_id,
    pad_token_id=tokenizer.convert_tokens_to_ids("<|pad|>"),
)
model = GPT2LMHeadModel(config)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {n_params:,}")

device = torch.device("cpu")
model.to(device)
model.train()

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(loader) * EPOCHS
scheduler = get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps=WARMUP_STEPS, num_training_steps=total_steps
)
print(f"Total training steps: {total_steps}")

step = 0
for epoch in range(EPOCHS):
    total_loss = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        total_loss += loss.item()
        step += 1
        if step % 100 == 0:
            print(f"step {step}/{total_steps} loss {loss.item():.4f}", flush=True)
    avg = total_loss / len(loader)
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"epoch {epoch + 1}/{EPOCHS} avg loss {avg:.4f} ppl {math.exp(avg):.1f}", flush=True)
    if (epoch + 1) % CHECKPOINT_EVERY == 0:
        ckpt = os.path.join(MODEL_DIR, f"checkpoint-epoch-{epoch + 1}")
        os.makedirs(ckpt, exist_ok=True)
        model.save_pretrained(ckpt)
        print(f"saved checkpoint {ckpt}", flush=True)

# ---- save ----
model.config.use_cache = True
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
print("Saved model to", MODEL_DIR)
print(f"Final parameters: {n_params:,}")
