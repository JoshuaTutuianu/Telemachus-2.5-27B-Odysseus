#!/usr/bin/env python3
"""Export a PEFT LoRA adapter to F16 GGUF via PrismML-Eng/llama.cpp and verify all tensor shapes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_gguf(gguf_py: Path, lora_gguf: Path, base_gguf: Path | None) -> dict:
    sys.path.insert(0, str(gguf_py))
    from gguf import GGUFReader

    lora = GGUFReader(str(lora_gguf))
    lora_tensors = {t.name: tuple(int(x) for x in t.shape) for t in lora.tensors}
    alpha = lora.fields.get("adapter.lora.alpha")
    arch = lora.fields.get("general.architecture")
    info = {
        "file": str(lora_gguf),
        "size_mb": round(lora_gguf.stat().st_size / 1e6, 2),
        "sha256": sha256_file(lora_gguf),
        "arch": arch.contents() if arch else None,
        "alpha": alpha.contents() if alpha else None,
        "num_tensors": len(lora_tensors),
        "verified_base": None,
    }
    print(f"[verify] {lora_gguf.name}: {info['size_mb']} MB, arch={info['arch']}, alpha={info['alpha']}, tensors={info['num_tensors']}", flush=True)
    if not lora_tensors:
        raise RuntimeError("Exported GGUF has 0 tensors")

    if base_gguf and base_gguf.is_file():
        base = GGUFReader(str(base_gguf))
        base_tensors = {t.name: tuple(int(x) for x in t.shape) for t in base.tensors}
        mismatches = []
        checked = 0
        for name, shape in lora_tensors.items():
            if name.endswith(".lora_a"):
                bname = name[: -len(".lora_a")]
                if bname not in base_tensors:
                    mismatches.append(f"MISSING {bname}")
                elif shape[0] != base_tensors[bname][0]:
                    mismatches.append(f"MISMATCH {name}: {shape} vs {base_tensors[bname]}")
                checked += 1
            elif name.endswith(".lora_b"):
                bname = name[: -len(".lora_b")]
                if bname not in base_tensors:
                    mismatches.append(f"MISSING {bname}")
                elif shape[1] != base_tensors[bname][1]:
                    mismatches.append(f"MISMATCH {name}: {shape} vs {base_tensors[bname]}")
                checked += 1
        if mismatches:
            raise RuntimeError(f"Shape verification failed against {base_gguf.name}:\n" + "\n".join(mismatches[:20]))
        info["verified_base"] = {"name": base_gguf.name, "tensors_checked": checked}
        print(f"[verify] OK: {checked} LoRA tensors match {base_gguf.name} shapes exactly.", flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-cpp-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--outfile", type=Path, required=True)
    parser.add_argument("--outtype", default="f16", choices=["f16", "bf16", "f32"])
    parser.add_argument("--base-gguf", type=Path, default=None)
    args = parser.parse_args()

    converter = args.llama_cpp_dir / "convert_lora_to_gguf.py"
    gguf_py = args.llama_cpp_dir / "gguf-py"
    args.outfile.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(converter),
        "--base", str(args.base),
        "--outfile", str(args.outfile),
        "--outtype", args.outtype,
        str(args.adapter),
    ]
    env = os.environ.copy()
    env.pop("NO_LOCAL_GGUF", None)
    print("[export] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)
    info = verify_gguf(gguf_py, args.outfile, args.base_gguf)
    (args.outfile.parent / f"{args.outfile.stem}_export.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
