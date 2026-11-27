"""Train a BPE tokenizer on the Scryptsss screenplay corpus."""
import os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

CORPUS_DIR = os.path.expanduser("~/workspace/scryptsss/corpus")
OUT_DIR = os.path.expanduser("~/workspace/scryptsss/model")
VOCAB_SIZE = 2000

os.makedirs(OUT_DIR, exist_ok=True)

files = sorted(
    os.path.join(CORPUS_DIR, f)
    for f in os.listdir(CORPUS_DIR)
    if f.endswith(".txt")
)
print(f"Training tokenizer on {len(files)} files")

tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=["<|endoftext|>", "<|pad|>", "<|unk|>"],
    show_progress=True,
)
tok.train(files, trainer)
tok.save(os.path.join(OUT_DIR, "tokenizer.json"))
print("Saved tokenizer.json")
print("Vocab size:", tok.get_vocab_size())
# Quick sanity check
enc = tok.encode("FADE IN:\n\nEXT. TRAIN STATION - NIGHT\n\nELENA\nHello.")
print("Sample encoding:", enc.tokens[:20])
