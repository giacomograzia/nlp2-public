import os
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

# global vars
# EMBEDDER 
MODEL_ID = "Qwen/Qwen3-Embedding-4B" 

# the predictors are the same
# = same passages presented to peple
ANY_PARTICIPANT = "/scratch-shared/scur0416/brainPreprocessed/M02.npz"
OUT_DIR        = "/scratch-shared/scur0416/embeddings/qwen3_4b_embedder_embeddings"
BATCH_SIZE     = 8
MAX_LENGTH     = 128 # passages max at 76 tokens
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT_DIR, exist_ok=True)

# load passage texts
print("Loading passage texts...")
d = np.load(ANY_PARTICIPANT, allow_pickle=True)
passages = list(d["combined_text"])   #list of 168 strings
print(f"  {len(passages)} passages loaded :)")

# load model
# AutoModel = bare transformer w/o LM head on top
# ok because we only need hidden states, no logits
# load in bfloat16 (less memory used)

print(f"\nLoading model {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
model     = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
model     = model.to(DEVICE)
model.eval()

n_layers = model.config.num_hidden_layers
print(f"  Layers: {n_layers}  |  Hidden size: {model.config.hidden_size}")
print(f"  Running on: {DEVICE}")

# last-token pooling
# left padding, last real token is idx -1
def last_token_pool(hidden_states, attention_mask):
    # hidden_states: (batch, seq_len, hidden_size)
    # attention_mask: (batch, seq_len)
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    
    if left_padding:
        # last token
        return hidden_states[:, -1, :]
    
    else:
        # in case of right padding find last real token
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = hidden_states.shape[0]
        return hidden_states[
            torch.arange(batch_size, device=hidden_states.device),
            sequence_lengths
        ]

# extract hidden states layer by layer
# a list of (batch_size, hidden_size) tensors. 
# after all batches are done
# stack each layer's list into a (168, 4096)
#  matrix and save it.

# init one empty list per layer 
# layer 0 = token embeddings
# layers 1-32 = transformer layers

n_total_layers = n_layers + 1   # add 1 for embedding layer i.e. 0
all_layers = [[] for _ in range(n_total_layers)]

print(f"\nExtracting embeddings in batches of {BATCH_SIZE}...")

n_batches = (len(passages) + BATCH_SIZE - 1) // BATCH_SIZE

for batch_idx in range(n_batches):
    batch_passages = passages[batch_idx * BATCH_SIZE : (batch_idx + 1) * BATCH_SIZE]

    print(f"  Batch {batch_idx + 1}/{n_batches} ({len(batch_passages)} passages)...",
          end=" ", flush=True)

    # tokenize,left padding so last 
    # token is always at position -1
    inputs = tokenizer(
        batch_passages,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,   # returns hidden states at every layer!!
        )

    # outputs.hidden_states -> tuple of (n_layers + 1) tensors,
    # each of shape (batch_size, seq_len, hidden_size)
    for layer_idx, layer_hidden in enumerate(outputs.hidden_states):
        vec = last_token_pool(layer_hidden, inputs["attention_mask"])
        # move to CPU and cast to float32 before storing — saves memory
        all_layers[layer_idx].append(vec.cpu().float().numpy())

    print("done")

# lastly stack and save
# ech element of all_layers = list of (batch_size, 4096) arrays.
# > concatenate along axis 0 to get (168, 4096) and save as .npy
print(f"\nSaving {n_total_layers} layer files to {OUT_DIR}...")

for layer_idx, batches in enumerate(all_layers):
    layer_matrix = np.concatenate(batches, axis=0)   # (168, 4096)

    assert layer_matrix.shape == (len(passages), model.config.hidden_size), \
        f"Unexpected shape at layer {layer_idx}: {layer_matrix.shape}"

    out_path = os.path.join(OUT_DIR, f"layer_{layer_idx:02d}.npy")
    np.save(out_path, layer_matrix)

print("Done.")
print(f"  Shape per file : ({len(passages)}, {model.config.hidden_size})")
print(f"  Total files    : {n_total_layers}")
print(f"  Saved to       : {OUT_DIR}")