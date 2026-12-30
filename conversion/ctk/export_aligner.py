"""Export the standalone Nano word aligner (docs/model-contract.md, section 9)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ctk import common, recipes
from ctk.encoder import AudioEncoder

REPO = common.repo_id("nano")
REVISION = "bb5db01cc62986c11ea68c7e141ca95a262cc35b"
SUBSAMPLER_SCALE = 128.0
OUTPUT_SCALES = {"ff1.down": 4.0, "ff2.down": 4.0, "conv.pw2": 8.0, "att.o": 16.0}


def alignment_recipe(blocks: int) -> dict:
    """Keep small projection outputs above the Neural Engine's rounding noise.

    AudioEncoder undoes each power of two immediately after the projection.
    The speech decoder's encoder recipe is independent of this export.
    """
    options = recipes.encoder_recipe("nano", "fp16")
    options["sub_scale"] = SUBSAMPLER_SCALE
    options["layer_scales"] = {f"b{i}.{layer}": scale for i in range(blocks) for layer, scale in OUTPUT_SCALES.items()}
    return options


class WordAligner(nn.Module):
    """The shared encoder through the last block read by either head, with both heads."""

    def __init__(self, reference, frames: int = common.MAX_FEATURE_FRAMES):
        super().__init__()
        config = reference.config.alignment_head_config
        self.timestamp_layer = config.word_timestamp_layer
        self.boundary_layer = config.word_boundary_layer
        if (self.timestamp_layer, self.boundary_layer, config.vocab_size) != (8, 18, 14965):
            raise ValueError("expected Cohere Transcribe 2 Nano's two alignment heads")
        self.encoder = AudioEncoder(reference.model.encoder, feature_frames=frames, taps=True,
                                    **alignment_recipe(self.boundary_layer + 1))
        self.encoder.blocks = self.encoder.blocks[: self.boundary_layer + 1]
        self.head = reference.alignment_head
        self.frames = frames

    @staticmethod
    def normalize(x: Tensor, mask: Tensor, norm: nn.GroupNorm) -> Tensor:
        """One group. Reduce channels before time so the count fits in float16."""
        count = mask.sum(2, keepdim=True)
        mean = (x.mean(1, keepdim=True) * mask).sum(2, keepdim=True) / count
        centered = (x - mean) * mask
        # A projected sample can exceed 500 on the bundled clips. Its square and the sum
        # of the frame variances can both overflow fp16. Scale before either reduction.
        scaled = centered * (1.0 / 32.0)
        variance = (scaled * scaled).mean(1, keepdim=True).sum(2, keepdim=True) / count * 1024.0
        normalized = centered * torch.rsqrt(variance + norm.eps)
        return (normalized * norm.weight[None, :, None] + norm.bias[None, :, None]) * mask

    def forward(self, input_features: Tensor, feature_mask: Tensor) -> tuple[Tensor, Tensor]:
        # AudioEncoder returns (final norm, subsampler, block 0, ...). Only two taps survive tracing.
        taps = self.encoder(input_features, feature_mask)
        timestamp = self.head.word_timestamp_head[str(self.timestamp_layer)](taps[self.timestamp_layer + 2])
        projector = self.head.projector
        projected = projector.encoder_projection(taps[self.boundary_layer + 2])
        subframes = (projected[:, :, None] + projector.subframe_embeddings).flatten(1, 2)
        mask = feature_mask[:, None, :]
        mel = projector.mel_projection(input_features.transpose(1, 2) * mask)
        x = subframes[:, : self.frames].transpose(1, 2) + mel
        head = self.head.word_boundary_head
        for block in head.blocks:
            y = self.normalize(x, mask, block.norm)
            x = x + block.pointwise_conv(block.activation(block.conv(y)))
        return timestamp, (head.classifier(x) * mask).transpose(1, 2)


def convert(reference):
    import coremltools as ct

    frames = common.MAX_FEATURE_FRAMES
    model = WordAligner(reference).eval()
    example = (torch.zeros(1, frames, 128), (torch.arange(frames) < frames // 2).float()[None])
    with torch.no_grad():
        traced = torch.jit.trace(model, example, check_trace=False)
    # Keep the long dot product that maps the subsampler into the first
    # residual stream in float32. The other weights remain in float16.
    protected = set()

    def use_half(op):
        weight = op.inputs.get("weight")
        if weight is not None and weight.name.replace(".", "_") == "encoder_subsampler_linear_weight":
            protected.add(weight.name)
            return False
        return True

    package = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[
            ct.TensorType(name="input_features", shape=(1, frames, 128), dtype=np.float32),
            ct.TensorType(name="feature_mask", shape=(1, frames), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name=name, dtype=np.float32) for name in ("timestamp_logits", "boundary_logits")],
        compute_precision=ct.transform.FP16ComputePrecision(op_selector=use_half),
        minimum_deployment_target=ct.target.iOS18,
        skip_model_load=True,
    )
    if len(protected) != 1:
        raise RuntimeError("the export did not identify the Nano subsampler projection")
    recipes.set_model_properties(package, "Word aligner", "nano", "fp16", {
        "source_repo": REPO, "source_revision": REVISION, "coremltools": ct.__version__,
        "subsampler_projection": "fp32", "sub_scale": SUBSAMPLER_SCALE, "output_scales": OUTPUT_SCALES,
    })
    return package


def snapshot_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO, revision=REVISION, allow_patterns=[
        "model.safetensors", "*.json", "*.jinja", "alignment_tokenizer/*",
    ]))


def load_reference(snapshot: Path):
    from transformers import AutoModelForSpeechSeq2Seq

    return AutoModelForSpeechSeq2Seq.from_pretrained(
        snapshot, dtype=torch.float32, attn_implementation="eager"
    ).eval()


def release(source: Path, out: Path) -> dict:
    """The exported folder in the form the library downloads: the model compiled, the other files as they are, and a
    `manifest.json` like a variant's (`ctk.package`). `out` must be new; its name is the name apps ask a store for."""
    import json

    from ctk import package

    metadata = package.read_package_metadata(source / "WordAligner.mlpackage")
    out.mkdir(parents=True, exist_ok=False)
    package.compile_package(source / "WordAligner.mlpackage", out / "WordAligner.mlmodelc", out.parent / "tmp")
    for name in ("tokenizer.json", "alignment_tokenizer.json", "LICENSE", "NOTICE"):
        shutil.copyfile(source / name, out / name)
    files, _, _ = package.file_entries(out)
    manifest = {
        "format_version": package.MANIFEST_FORMAT,
        "variant": out.name,
        "source_repo": REPO,
        "source_revision": REVISION,
        "source_license": "apache-2.0",
        "precision": "fp16",
        "models": {"WordAligner": {"source_form": "mlpackage", **metadata}},
        "compiler": {"tool": "xcrun coremlcompiler", "version": package.compiler_version()},
        "total_size": sum(entry["size"] for entry in files),
        "files": files,
    }
    (out / package.MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    problems = package.verify_variant(out)
    if problems:
        raise RuntimeError("; ".join(problems))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="A new directory for the model and tokenizers")
    parser.add_argument("--release-of", type=Path, metavar="DIR",
                        help="write --out as the downloadable form of DIR, an earlier export, and export nothing")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new directory.")
    common.require_free_disk()
    if args.release_of:
        manifest = release(args.release_of, args.out)
        print(args.out, manifest["total_size"], "bytes")
        return
    snapshot = snapshot_dir()
    package = convert(load_reference(snapshot))
    args.out.mkdir(parents=True, exist_ok=False)
    package.save(str(args.out / "WordAligner.mlpackage"))
    shutil.copyfile(snapshot / "tokenizer.json", args.out / "tokenizer.json")
    shutil.copyfile(snapshot / "alignment_tokenizer/tokenizer.json", args.out / "alignment_tokenizer.json")
    shutil.copyfile(common.REPO_ROOT / "release/LICENSE-2.0.txt", args.out / "LICENSE")
    (args.out / "NOTICE").write_text(
        f"Unofficial TranscribeKit Core ML conversion of Cohere Transcribe 2 Nano by Cohere and Cohere Labs.\n"
        f"Source https://huggingface.co/{REPO}/tree/{REVISION}\n"
        "Apache License 2.0 (see LICENSE). No endorsement by Cohere.\n"
        "Retained the first 19 encoder blocks and both alignment heads. Converted to a fixed 35-second\n"
        "window with float16 weights except the float32 subsampler projection, rescaled projections\n"
        "and masked group normalization.\n"
        "The two tokenizer files are unchanged. No retraining.\n", encoding="utf-8"
    )
    print(args.out)


if __name__ == "__main__":
    main()
