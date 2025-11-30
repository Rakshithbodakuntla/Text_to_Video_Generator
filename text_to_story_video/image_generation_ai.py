# ==========================================================
# image_generation_ai.py
# Local Stable Diffusion Turbo (CPU)
# ==========================================================
import os
import torch
from diffusers import DiffusionPipeline

ASSETS_DIR = "assets/output"
os.makedirs(ASSETS_DIR, exist_ok=True)


def load_pipeline():
    """
    Loads stabilityai/sd-turbo locally.
    CPU-friendly version.
    """
    print("🧠 Loading Stable Diffusion Turbo (CPU)...")
    model_id = "stabilityai/sd-turbo"
    pipe = DiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
    )
    pipe = pipe.to("cpu")
    # helps a bit on low RAM
    pipe.enable_attention_slicing()
    print("✅ SD Turbo loaded on CPU")
    return pipe


def generate_cartoon_scene(prompt, idx, pipe=None, style="cartoon", size=1032):
    """
    Generates a single scene image.
    style: 'cartoon' | 'anime' | 'cinematic'
    """
    if pipe is None:
        pipe = load_pipeline()

    style_map = {
        "cartoon": "cartoon style, 2D illustration, cel shaded, soft background",
        "anime": "anime style, highly detailed lineart, anime key visual, colorful",
        "cinematic": "cinematic, dramatic lighting, depth of field, ultra detailed",
    }
    style_prompt = style_map.get(style.lower(), style_map["cartoon"])

    full_prompt = f"{style_prompt}, {prompt}"
    print(f"🎨 Generating ({style}) for Scene {idx+1} ...")
    image = pipe(
        full_prompt,
        height=size,
        width=size,
        num_inference_steps=6,  # turbo is trained for 6 steps
    ).images[0]

    out_path = os.path.join(ASSETS_DIR, f"scene_{idx}.png")
    image.save(out_path)
    print(f"✅ Saved → {out_path}")
    return out_path
