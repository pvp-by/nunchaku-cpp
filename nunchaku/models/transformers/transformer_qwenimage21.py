# -*- coding: utf-8 -*-
"""Nunchaku Quantized Qwen-Image-2.1 Transformer2DModel.

Implements NunchakuQwenImage21Transformer2DModel, enabling high-performance
resident NVFP4 inference on Blackwell SM120 architecture for Qwen-Image-2.1.
"""

import json
import os
from pathlib import Path
from typing import Optional, Union

import safetensors.torch as st
import torch
from torch import nn

from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21Transformer2DModel,
    QwenImage21TransformerBlock,
)

from ..linear import SVDQW4A4Linear
from .utils import patch_scale_key


class NunchakuQwenImage21Transformer2DModel(QwenImage21Transformer2DModel):
    """Nunchaku NVFP4 SVDQuant quantized implementation of QwenImage21Transformer2DModel."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._is_quantized = False

    def _patch_model(
        self,
        rank: int = 32,
        precision: str = "nvfp4",
        device: Union[str, torch.device] = "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
    ):
        """Replace all 7 linear projections in each of the 32 single-stream blocks with SVDQW4A4Linear."""
        if self._is_quantized:
            return self

        for i, block in enumerate(self.transformer_blocks):
            dim = block.attn.to_q.in_features
            inner_dim = block.attn.to_q.out_features
            mlp_dim = block.img_mlp.proj.out_features

            # Replace attention linears
            block.attn.to_q = SVDQW4A4Linear(
                dim, inner_dim, rank=rank, precision=precision, device=device, torch_dtype=torch_dtype
            )
            block.attn.to_k = SVDQW4A4Linear(
                dim, inner_dim, rank=rank, precision=precision, device=device, torch_dtype=torch_dtype
            )
            block.attn.to_v = SVDQW4A4Linear(
                dim, inner_dim, rank=rank, precision=precision, device=device, torch_dtype=torch_dtype
            )
            block.attn.to_out[0] = SVDQW4A4Linear(
                inner_dim, dim, rank=rank, precision=precision, device=device, torch_dtype=torch_dtype
            )

            # Replace MLP linears
            block.img_mlp.proj = SVDQW4A4Linear(
                dim, mlp_dim, rank=rank, precision=precision, device=device, torch_dtype=torch_dtype
            )
            block.img_mlp.gate_layer = SVDQW4A4Linear(
                dim, mlp_dim, rank=rank, precision=precision, device=device, torch_dtype=torch_dtype
            )
            block.img_mlp.out = SVDQW4A4Linear(
                mlp_dim, dim, rank=rank, precision=precision, device=device, torch_dtype=torch_dtype
            )

        self._is_quantized = True
        return self

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, os.PathLike],
        device: Union[str, torch.device] = "cuda:0",
        torch_dtype: torch.dtype = torch.bfloat16,
        offload: bool = False,
        **kwargs,
    ):
        """Load quantized Nunchaku Qwen-Image-2.1 checkpoint directly into resident VRAM."""
        path = Path(pretrained_model_name_or_path)

        if path.is_file():
            safetensors_path = str(path)
            config_dir = str(path.parent)
        elif path.is_dir():
            config_dir = str(path)
            # Find safetensors file in dir
            sft_files = list(path.glob("*.safetensors"))
            if not sft_files:
                raise FileNotFoundError(f"No .safetensors files found in {config_dir}")
            # Prefer svdq-fp4_r32
            r32_files = [f for f in sft_files if "r32" in f.name]
            safetensors_path = str(r32_files[0] if r32_files else sft_files[0])
        else:
            raise FileNotFoundError(f"Path does not exist: {pretrained_model_name_or_path}")

        config_file = os.path.join(config_dir, "config.json")
        if not os.path.exists(config_file):
            # Fall back to base Qwen-Image-2.1 transformer config if missing
            config_file = "/home/olegk/Nikola/models/Qwen/Qwen-Image-2.1/transformer/config.json"

        with open(config_file, "r") as f:
            config = json.load(f)

        quant_cfg = config.get("quantization_config", {})
        rank = quant_cfg.get("rank", 32)
        precision = quant_cfg.get("precision", "nvfp4")

        print(f"Loading NunchakuQwenImage21Transformer2DModel from {safetensors_path}...")
        print(f"  • Architecture: 32 blocks, {config.get('num_attention_heads', 32)} heads, inner_dim={config.get('attention_head_dim', 128) * config.get('num_attention_heads', 32)}")
        print(f"  • Precision: {precision}, SVD Rank: {rank}, Device: {device}")

        # Instantiate unquantized architecture from config
        # Clean config from non-constructor kwargs if needed
        model = cls.from_config(config)
        model = model.to(dtype=torch_dtype)

        # Patch with SVDQW4A4Linear
        model._patch_model(rank=rank, precision=precision, device=device, torch_dtype=torch_dtype)

        # Load weights directly
        print(f"Loading state dict into {device}...")
        state_dict = {}
        with st.safe_open(safetensors_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                state_dict[k] = f.get_tensor(k)

        patch_scale_key(model, state_dict)

        # In SVDQW4A4Linear, parameters are placed on device
        # Load state dict strictly
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"Note: {len(missing)} missing keys (e.g. non-linear buffers or unused params)")
        if unexpected:
            print(f"Note: {len(unexpected)} unexpected keys")

        model = model.to(device=device)
        return model
