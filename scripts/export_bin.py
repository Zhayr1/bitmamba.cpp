import argparse
import os
import struct
import sys
import numpy as np


def pack_ternary_weights(weights, layer_name):
    """Packs ternary weights (-1, 0, 1) into 2-bit format (4 weights/byte)."""
    rows, cols = weights.shape
    if cols % 4 != 0:
        raise ValueError(
            f"Fatal error in {layer_name}: 'cols' ({cols}) must be divisible by 4 for BitNet packing."
        )

    flat_shifted = (weights.flatten() + 1).astype(np.uint8)
    reshaped = flat_shifted.reshape(-1, 4)
    packed = (
        reshaped[:, 0]
        | (reshaped[:, 1] << 2)
        | (reshaped[:, 2] << 4)
        | (reshaped[:, 3] << 6)
    )
    return packed.astype(np.uint8)


def pack_embed_fp16(data):
    """Pack FP32 embedding [vocab, d_model] into FP16 (type 4)."""
    return data.astype(np.float16).tobytes()


def pack_embed_int8_row(data):
    """Pack FP32 embedding [vocab, d_model] into per-row INT8 (type 5):
    each row is [float32 scale | int8[d_model]], where x ~= q * scale.
    """
    rows, cols = data.shape
    max_abs = np.max(np.abs(data), axis=1, keepdims=True)
    scales = np.where(max_abs > 1e-7, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(data / scales), -127, 127).astype(np.int8)

    scales_bytes = scales.reshape(-1).view(np.uint8).reshape(rows, 4)
    q_bytes = q.view(np.uint8)
    return np.concatenate([scales_bytes, q_bytes], axis=1).tobytes()


def convert_bin_embed(input_bin, output_bin, embed_dtype="fp16"):
    """Convert embed.weight inside an existing .bin file from FP32 (type 0)
    to FP16 (type 4) or INT8 per-row (type 5), copying all other layers verbatim.
    """
    if embed_dtype not in ("fp16", "int8"):
        raise ValueError("embed_dtype must be 'fp16' or 'int8'")

    with open(input_bin, "rb") as fin:
        header = fin.read(20)
        magic, vocab_size, d_model, n_layers, n_heads = struct.unpack("iiiii", header)
        if magic != 0x42495432:
            raise ValueError(f"Invalid magic in {input_bin}")

        embed_type = struct.unpack("i", fin.read(4))[0]
        if embed_type != 0:
            raise ValueError(f"Expected FP32 embed (type 0), got type {embed_type}")

        ndim = struct.unpack("i", fin.read(4))[0]
        dims = struct.unpack(f"{ndim}i", fin.read(4 * ndim))
        rows, cols = dims[0], dims[1]
        embed_f32 = np.frombuffer(fin.read(rows * cols * 4), dtype=np.float32).reshape(rows, cols)
        rest = fin.read()

    if embed_dtype == "fp16":
        new_type = 4
        new_payload = pack_embed_fp16(embed_f32)
    else:
        new_type = 5
        new_payload = pack_embed_int8_row(embed_f32)

    with open(output_bin, "wb") as fout:
        fout.write(header)
        fout.write(struct.pack("iii", new_type, rows, cols))
        fout.write(new_payload)
        fout.write(rest)

    old_mb = os.path.getsize(input_bin) / 1024 / 1024
    new_mb = os.path.getsize(output_bin) / 1024 / 1024
    print(
        f"Converted embed ({rows}x{cols}) FP32 -> {embed_dtype.upper()}: "
        f"{old_mb:.1f} MB -> {new_mb:.1f} MB ({output_bin})"
    )


def export_packed(model, output_path, embed_dtype="fp32"):
    from tqdm import tqdm

    print(f"Exporting BitMamba-2 PACKED (2-bit, embed={embed_dtype}) to {output_path}...")

    total_params = 0
    compressed_bytes = 0

    with open(output_path, "wb") as f:
        header = struct.pack(
            "iiiii",
            0x42495432,
            model.vocab_size,
            model.d_model,
            model.n_layers,
            model.n_heads,
        )
        f.write(header)

        state_dict = model.state_dict()
        keys_to_write = ["embed.weight"]
        for i in range(model.n_layers):
            base = f"layers.{i}."
            keys_to_write.extend([
                base + "in_proj.norm.weight", base + "in_proj.weight",
                base + "conv1d.weight", base + "conv1d.bias",
                base + "dt_bias", base + "A_log", base + "D",
                base + "out_proj.norm.weight", base + "out_proj.weight",
            ])
        keys_to_write.extend(["norm_f.weight", "lm_head.norm.weight", "lm_head.weight"])

        progress = tqdm(keys_to_write, unit="layer")

        for name in progress:
            if name not in state_dict:
                print(f"Warning: {name} not found in state_dict, skipping...")
                continue

            data = state_dict[name].detach().cpu().float().numpy()
            if np.isnan(data).any():
                print(f"\nCRITICAL: NaNs found in {name}. Model is corrupt.")
                sys.exit(1)

            is_bitlinear_weight = (
                "weight" in name
                and ("in_proj" in name or "out_proj" in name or "lm_head" in name)
                and "norm" not in name
                and "embed" not in name
            )

            if is_bitlinear_weight:
                mean_abs = np.mean(np.abs(data))
                scale = 1.0 if mean_abs == 0 else (1.0 / mean_abs)
                quant = np.clip(np.round(data * scale), -1, 1).astype(np.int8)
                packed_data = pack_ternary_weights(quant, name)

                f.write(struct.pack("i", 2))
                f.write(struct.pack("ii", data.shape[0], data.shape[1]))
                f.write(struct.pack("f", float(scale)))
                f.write(packed_data.tobytes())
                compressed_bytes += packed_data.nbytes

            elif name == "embed.weight" and embed_dtype in ("fp16", "int8"):
                rows, cols = data.shape
                if embed_dtype == "fp16":
                    payload = pack_embed_fp16(data)
                    f.write(struct.pack("iii", 4, rows, cols))
                else:
                    payload = pack_embed_int8_row(data)
                    f.write(struct.pack("iii", 5, rows, cols))
                f.write(payload)
                compressed_bytes += len(payload)

            else:
                f.write(struct.pack("i", 0))
                dims = data.shape
                f.write(struct.pack("i", len(dims)))
                for d in dims:
                    f.write(struct.pack("i", d))
                f.write(data.tobytes())
                compressed_bytes += data.nbytes

            total_params += data.size

    print("\nExport completed.")
    print(f"  Final size: {compressed_bytes / 1024 / 1024:.2f} MB")
    print(f"  Total parameters: {total_params / 1e9:.2f} B")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export BitMamba-2 model to binary format.")
    parser.add_argument("--version", type=str, choices=["1b", "250m"], required=False,
                        help="Model version: '1b' or '250m'")
    parser.add_argument("--ckpt_path", type=str, required=False,
                        help="Path to the JAX checkpoint file (.msgpack)")
    parser.add_argument("--output_name", type=str, required=True,
                        help="Output binary filename")
    parser.add_argument("--embed-dtype", type=str, choices=["fp32", "fp16", "int8"], default="fp32",
                        help="Embedding storage dtype: fp32 (default), fp16 (lossless 2x smaller), int8 (4x smaller)")
    parser.add_argument("--repack-embed-bin", type=str, default=None,
                        help="Convert embed.weight in an existing .bin file to --embed-dtype without needing msgpack")

    args = parser.parse_args()

    if args.repack_embed_bin:
        convert_bin_embed(args.repack_embed_bin, args.output_name, embed_dtype=args.embed_dtype)
        sys.exit(0)

    if not args.version or not args.ckpt_path:
        parser.error("--version and --ckpt_path are required unless --repack-embed-bin is used")

    if not os.path.exists(args.ckpt_path):
        print(f"Not found: {args.ckpt_path}")
        sys.exit(1)

    from config import CONFIG_1B, CONFIG_255M
    from loader import load_checkpoint
    from torch_model import BitMambaLM

    print(f"Loading PyTorch model ({args.version})...")
    config = CONFIG_1B if args.version == "1b" else CONFIG_255M
    model = BitMambaLM(**config)
    load_checkpoint(model, args.ckpt_path)

    export_packed(model, args.output_name, embed_dtype=args.embed_dtype)
    print(f"\nDone. Use: ./build/bitmamba {args.output_name} \"Hello, I am\" tokenizer")
