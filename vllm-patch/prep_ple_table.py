# Extract the Qwen3.8-Flash-Next FP8 PLE n-gram table into one flat binary.
#
# The offload process can then mmap this file instead of holding a ~51 GB
# anonymous allocation, which a 62 GiB host cannot afford. Row order matches
# copy_ple_embedding_shard_ with tp_start=0: shards concatenated by index.
import json
import os

import torch
from safetensors.torch import load_file

MODEL = "/model"
OUT = "/out/ple_table.fp8.bin"
PREFIX = (
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
)

index = json.load(open(f"{MODEL}/model.safetensors.index.json"))
weight_map = index["weight_map"]
shards: dict[int, tuple[str, str]] = {}
for name, file in weight_map.items():
    if name.startswith(PREFIX) and name.endswith(".weight"):
        shards[int(name[len(PREFIX) : -len(".weight")])] = (name, file)
assert shards, "no PLE shards found in the checkpoint index"
count = len(shards)
assert sorted(shards) == list(range(count)), "shard indices not contiguous"

total_rows = 0
head_dim = None
cached_file = None
cache = None
with open(OUT, "wb") as out:
    for i in range(count):
        name, file = shards[i]
        if file != cached_file:
            cache = load_file(os.path.join(MODEL, file))
            cached_file = file
        tensor = cache[name]
        assert tensor.dtype == torch.float8_e4m3fn, (name, tensor.dtype)
        assert tensor.dim() == 2, (name, tensor.shape)
        if head_dim is None:
            head_dim = tensor.shape[1]
        assert tensor.shape[1] == head_dim, (name, tensor.shape)
        out.write(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        total_rows += tensor.shape[0]
        if i % 16 == 0:
            print(f"shard {i}/{count} rows={total_rows}", flush=True)

meta = {
    "rows": total_rows,
    "head_dim": head_dim,
    "dtype": "float8_e4m3fn",
    "shards": count,
    "bytes": total_rows * head_dim,
}
json.dump(meta, open(OUT + ".json", "w"))
assert os.path.getsize(OUT) == meta["bytes"], "written size mismatch"
print("DONE", meta)
