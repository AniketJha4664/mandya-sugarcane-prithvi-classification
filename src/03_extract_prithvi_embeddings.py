"""Extract Prithvi-EO-2.0-600M-TL spatiotemporal embeddings from Sentinel-2 chips.

Loads data/processed/prithvi_chips.npz ((N, 6, 6, 32, 32) int16 + temporal_coords +
location_coords), normalizes with official Prithvi v2 HLS mean/std, bilinearly resizes
32x32 -> 42x42 (exact 3x14 multiple for Prithvi-600M patch_size=14), runs FP16 GPU
inference with auto-halving batch size on CUDA OOM, pools spatiotemporal encoder
tokens (1280-dim), verifies zero NaNs, and writes data/processed/prithvi_embeddings.parquet.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from terratorch.datasets import HLSBands
from terratorch.registry import BACKBONE_REGISTRY
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHIPS_PATH = PROCESSED_DIR / "prithvi_chips.npz"
EMBEDDINGS_PATH = PROCESSED_DIR / "prithvi_embeddings.parquet"

BACKBONE_NAME = "prithvi_eo_v2_600_tl"
NUM_FRAMES = 6
PATCH_SIZE = 14
TARGET_IMG_SIZE = 42  # 3 x 14 patch tokens per frame (centered on GT polygon)
EMBED_DIM = 1280

PRITHVI_BANDS = [
    HLSBands.BLUE,
    HLSBands.GREEN,
    HLSBands.RED,
    HLSBands.NIR_NARROW,
    HLSBands.SWIR_1,
    HLSBands.SWIR_2,
]

# Official Prithvi-EO-2.0 HLS normalization statistics (B2, B3, B4, B8A, B11, B12)
HLS_MEAN = np.array([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0], dtype=np.float32)
HLS_STD = np.array([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0], dtype=np.float32)


def load_prithvi_backbone(device: torch.device) -> torch.nn.Module:
    """Build pretrained Prithvi-EO-2.0-600M-TL encoder backbone via BACKBONE_REGISTRY."""
    model = BACKBONE_REGISTRY.build(
        BACKBONE_NAME,
        pretrained=True,
        num_frames=NUM_FRAMES,
        img_size=TARGET_IMG_SIZE,
        bands=PRITHVI_BANDS,
        out_indices=[-1],
    )
    model.eval()
    # Use FP16 weights on CUDA so 600M params (~1.25 GB) fit comfortably in 4 GB VRAM
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device)
    return model


def preprocess_batch(
    chips_np: np.ndarray,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Normalize (B, 6, 6, 32, 32) int16 chips and resize spatially to 42x42."""
    x = torch.from_numpy(chips_np).to(device=device, dtype=torch.float32)
    x = (x - mean_t) / std_t
    bsz, chans, frames, height, width = x.shape
    if height != TARGET_IMG_SIZE or width != TARGET_IMG_SIZE:
        x_bt = x.permute(0, 2, 1, 3, 4).reshape(bsz * frames, chans, height, width)
        x_bt = F.interpolate(
            x_bt,
            size=(TARGET_IMG_SIZE, TARGET_IMG_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        x = x_bt.reshape(bsz, frames, chans, TARGET_IMG_SIZE, TARGET_IMG_SIZE).permute(
            0, 2, 1, 3, 4
        )
    if device.type == "cuda":
        x = x.half()
    return x


def pool_encoder_tokens(last_hidden: torch.Tensor) -> np.ndarray:
    """Pool (B, 1 + T*3*3, 1280) encoder tokens into (B, 1280) float32 embeddings.

    Combines center-patch temporal mean (0.5) with global spatiotemporal patch mean (0.5)
    so smallholder target fields at the chip center are emphasized alongside context.
    """
    patch_tokens = last_hidden[:, 1:, :].float()
    bsz = patch_tokens.shape[0]
    grid_h = TARGET_IMG_SIZE // PATCH_SIZE
    grid_w = TARGET_IMG_SIZE // PATCH_SIZE
    tokens_5d = patch_tokens.reshape(bsz, NUM_FRAMES, grid_h, grid_w, EMBED_DIM)

    global_mean = tokens_5d.mean(dim=(1, 2, 3))
    center_mean = tokens_5d[:, :, grid_h // 2, grid_w // 2, :].mean(dim=1)
    pooled = 0.5 * center_mean + 0.5 * global_mean
    return pooled.cpu().numpy().astype(np.float32)


def extract_embeddings(
    chips: np.ndarray,
    temporal_coords: np.ndarray,
    location_coords: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    initial_batch_size: int = 16,
) -> np.ndarray:
    """Run batched inference with automatic batch-size halving on CUDA OOM."""
    n_samples = chips.shape[0]
    embeddings = np.empty((n_samples, EMBED_DIM), dtype=np.float32)

    mean_t = torch.tensor(HLS_MEAN, device=device, dtype=torch.float32).view(1, 6, 1, 1, 1)
    std_t = torch.tensor(HLS_STD, device=device, dtype=torch.float32).view(1, 6, 1, 1, 1)

    batch_size = initial_batch_size
    pos = 0
    pbar = tqdm(total=n_samples, desc="Prithvi-600M inference")

    while pos < n_samples:
        cur_bs = min(batch_size, n_samples - pos)
        try:
            x = preprocess_batch(chips[pos : pos + cur_bs], mean_t, std_t, device)
            # Keep temporal/location coords in float32 so sin/cos encodings retain precision
            t_coords = torch.from_numpy(temporal_coords[pos : pos + cur_bs]).to(
                device=device, dtype=torch.float32
            )
            l_coords = torch.from_numpy(location_coords[pos : pos + cur_bs]).to(
                device=device, dtype=torch.float32
            )

            with torch.inference_mode():
                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        feats = model(x, temporal_coords=t_coords, location_coords=l_coords)
                else:
                    feats = model(x, temporal_coords=t_coords, location_coords=l_coords)

            last_hidden = feats[-1]
            batch_emb = pool_encoder_tokens(last_hidden)
            if not np.isfinite(batch_emb).all():
                raise RuntimeError(f"Non-finite embeddings detected at batch start={pos}")

            embeddings[pos : pos + cur_bs] = batch_emb
            pos += cur_bs
            pbar.update(cur_bs)

        except torch.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            if batch_size <= 1:
                raise
            batch_size = max(1, batch_size // 2)
            print(f"\n[OOM] Halving batch_size -> {batch_size} at sample {pos}", flush=True)

    pbar.close()
    return embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract Prithvi-EO-2.0-600M-TL embeddings from prithvi_chips.npz."
    )
    parser.add_argument("--chips-path", type=Path, default=CHIPS_PATH)
    parser.add_argument("--output-path", type=Path, default=EMBEDDINGS_PATH)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Optional subset size for testing.")
    parser.add_argument(
        "--existing-embeddings",
        type=Path,
        default=None,
        help="Optional existing parquet (e.g. prithvi_embeddings.parquet) to reuse matching sample_ids.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1e9:.2f} GB VRAM)", flush=True)

    with np.load(args.chips_path) as data:
        chips = data["chips"]
        sample_id = data["sample_id"]
        location_coords = data["location_coords"]
        temporal_coords = data["temporal_coords"]
        is_sugarcane = data["is_sugarcane"]
        fold_id = data["fold_id"]

    if args.limit is not None:
        chips = chips[: args.limit]
        sample_id = sample_id[: args.limit]
        location_coords = location_coords[: args.limit]
        temporal_coords = temporal_coords[: args.limit]
        is_sugarcane = is_sugarcane[: args.limit]
        fold_id = fold_id[: args.limit]

    assert chips.ndim == 5 and chips.shape[1:] == (6, 6, 32, 32), f"Bad chip shape: {chips.shape}"
    print(f"Loaded chips: {chips.shape} {chips.dtype}", flush=True)

    emb_cols = [f"prithvi_{i:04d}" for i in range(EMBED_DIM)]
    embeddings = np.empty((len(sample_id), EMBED_DIM), dtype=np.float32)
    reused_mask = np.zeros(len(sample_id), dtype=bool)

    if args.existing_embeddings is not None and args.existing_embeddings.exists() and args.limit is None:
        exist_df = pd.read_parquet(args.existing_embeddings)
        exist_df = exist_df.set_index("sample_id")
        common_sids = set(exist_df.index.astype(np.int64).tolist()) & set(sample_id.astype(np.int64).tolist())
        if common_sids:
            reused_mask = np.isin(sample_id, list(common_sids))
            reused_sids = sample_id[reused_mask]
            embeddings[reused_mask] = exist_df.loc[reused_sids, emb_cols].to_numpy(dtype=np.float32)
            print(
                f"Incremental mode: reused {int(reused_mask.sum())} embeddings from {args.existing_embeddings.name}; "
                f"computing {int((~reused_mask).sum())} new chips.",
                flush=True,
            )

    new_mask = ~reused_mask
    if new_mask.any():
        model = load_prithvi_backbone(device)
        print(
            f"Loaded {BACKBONE_NAME} (num_frames={NUM_FRAMES}, img_size={TARGET_IMG_SIZE}, "
            f"patch_size={PATCH_SIZE}, embed_dim={EMBED_DIM})",
            flush=True,
        )

        new_embeddings = extract_embeddings(
            chips=chips[new_mask],
            temporal_coords=temporal_coords[new_mask],
            location_coords=location_coords[new_mask],
            model=model,
            device=device,
            initial_batch_size=args.batch_size,
        )
        embeddings[new_mask] = new_embeddings

    nan_cnt = int(np.isnan(embeddings).sum())
    inf_cnt = int(np.isinf(embeddings).sum())
    assert embeddings.shape == (len(sample_id), EMBED_DIM), f"Bad emb shape: {embeddings.shape}"
    assert nan_cnt == 0 and inf_cnt == 0, f"Found NaNs={nan_cnt}, Infs={inf_cnt}"
    df_meta = pd.DataFrame(
        {
            "sample_id": sample_id.astype(np.int64),
            "fold_id": fold_id.astype(np.int64),
            "is_sugarcane": is_sugarcane.astype(np.int64),
        }
    )
    df_emb = pd.DataFrame(embeddings, columns=emb_cols)
    out_df = pd.concat([df_meta, df_emb], axis=1)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.output_path, index=False)
    print(
        f"Saved {args.output_path} | shape={out_df.shape} | embed_dim={EMBED_DIM} "
        f"| NaNs={nan_cnt} | Infs={inf_cnt}",
        flush=True,
    )


if __name__ == "__main__":
    main()
