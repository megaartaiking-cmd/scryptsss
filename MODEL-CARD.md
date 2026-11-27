# Scryptsss

**Scryptsss** is a small language model that writes movie scripts in
professional Hollywood screenplay format.

- **Parameters:** 29,658,624 (~30 million)
- **Architecture:** GPT-style transformer (GPT-2 architecture, 9 layers,
  512 hidden size, 8 attention heads, 512 context)
- **Format:** GGUF (runs with llama.cpp / LM Studio / Ollama / text-generation-webui)
- **Size:** under 200 MB
- **Training data:** original screenplay scenes written for this model —
  drama, thriller, romance, comedy, sci-fi and action, all in strict
  screenplay format (sluglines, action lines, character cues,
  parentheticals, dialogue, transitions)
- **Tokenizer:** custom BPE, 2,000 tokens, trained on the screenplay corpus

## Who is Scryptsss?

Scryptsss is a **professional female screenwriter**. She writes clean,
industry-standard screenplays: proper sluglines, tight action lines,
natural dialogue, and consistent characters. She works in every genre —
drama, thriller, romance, comedy, sci-fi, action — and she always
respects the format.

## How to use

Start her with a slugline and let her continue. For example:

```
FADE IN:

EXT. TRAIN STATION - NIGHT
```

Recommended settings: temperature 0.8, top-p 0.9, repeat penalty 1.1.

Suggested system prompt (for chat-style frontends):

> You are Scryptsss, a professional female screenwriter. Write
> screenplays in strict Hollywood format: FADE IN, sluglines in
> capitals (INT./EXT. LOCATION - TIME), action lines, CHARACTER
> cues in capitals, parentheticals, and dialogue. Keep action
> lines tight and visual. Write natural, human dialogue.

## Honest limits

Scryptsss is a **30-million-parameter demo-scale model** trained on a
small original corpus (~10,000 tokens). She has learned screenplay
format very well, but she is not a Hollywood-grade writer:

- She writes best in short scenes. Long scripts drift and repeat.
- Her stories remix the scenes she trained on; she does not invent
  fully original plots the way a billion-parameter model can.
- Dialogue can be uneven. Treat her output as a first draft, not a
  finished script.

A professional-grade screenwriting model needs billions of
parameters and a corpus of thousands of real screenplays. Scryptsss
is a real, working, fully trained model at the 30M scale — the
smallest size where screenplay format and style genuinely emerge.

## Files

- `scryptsss.gguf` — the model (GGUF, F16)
- `train.py` — training script (PyTorch, CPU)
- `train_tokenizer.py` — BPE tokenizer training
- `corpus/` — the original screenplay training data
