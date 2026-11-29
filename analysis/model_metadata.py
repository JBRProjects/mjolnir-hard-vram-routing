"""Read model identity from the committed shard files' GGUF metadata.

The tier labels in the paper are taken from `general.name` /
`general.architecture` in the first shard of each tier, not inferred from
filenames. This script writes that evidence to analysis/model_metadata.json /
.md. The weights themselves are not committed; on a machine without them the
script reports the missing files instead of guessing.

  python analysis/model_metadata.py
"""
import json, pathlib, struct, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
CORE = BASE.parent / "core"
SHARDS = {
    "turbo": CORE / "jayvis-turbo.gguf",
    "vector": CORE / "jayvis-vector-00001-of-00006.gguf",
    "ultra": CORE / "jayvis-ultra-00001-of-00007.gguf",
}
WANTED = ("general.name", "general.architecture", "tokenizer.ggml.model")

_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _cstr(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _value(f, typ):
    if typ == 8:
        return _cstr(f)
    if typ == 9:
        etype = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if etype == 8:
            return [_cstr(f) for _ in range(n)]
        size = _SIZES.get(etype, 0)
        f.read(n * size)
        return f"<array of {n} items, type {etype}>"
    size = _SIZES.get(typ)
    if size is None:
        raise ValueError(f"unsupported GGUF value type {typ}")
    return f.read(size)


def read_metadata(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return {}
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        out = {}
        for _ in range(n_kv):
            key = _cstr(f)
            typ = struct.unpack("<I", f.read(4))[0]
            val = _value(f, typ)
            if key in WANTED:
                out[key] = val.decode("utf-8", "replace") if isinstance(val, bytes) else val
        return out


def main():
    snap = {}
    lines = ["## Model identities from GGUF metadata\n",
             "| tier | general.name | general.architecture | tokenizer.ggml.model |",
             "|---|---|---|---|"]
    for tier, path in SHARDS.items():
        md = read_metadata(path) if path.exists() else {}
        snap[tier] = {"file": str(path.relative_to(BASE.parent)), **md}
        name = md.get("general.name", "(weights not present)")
        arch = md.get("general.architecture", "—")
        tok = md.get("tokenizer.ggml.model", "—")
        lines.append(f"| {tier} | {name} | {arch} | {tok} |")
    text = "\n".join(lines) + "\n"
    (BASE / "analysis" / "model_metadata.md").write_text(text, encoding="utf-8")
    (BASE / "analysis" / "model_metadata.json").write_text(
        json.dumps(snap, indent=1, sort_keys=True), encoding="utf-8")
    print(text)
    print("wrote analysis/model_metadata.md and analysis/model_metadata.json")


if __name__ == "__main__":
    main()
