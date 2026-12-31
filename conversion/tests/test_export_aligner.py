"""The two-head export, before conversion. Swift tests compare the converted model with Cohere's word times."""

import pytest
import torch

from ctk import recipes
from ctk.export_aligner import WordAligner, alignment_recipe


def test_alignment_scales_only_touch_the_first_nineteen_blocks():
    regular = recipes.encoder_recipe("nano", "fp16")
    options = alignment_recipe(19)
    scales = options["layer_scales"]
    assert {int(key.split(".")[0][1:]) for key in scales} == set(range(19))
    assert len(scales) == 19 * 4
    for value in [*scales.values(), options["sub_scale"]]:
        assert value >= 1 and int(value) == value and int(value) & (int(value) - 1) == 0
    assert regular == recipes.encoder_recipe("nano", "fp16")


@pytest.mark.parametrize("frames", [2, 173, 3500])
def test_masked_group_norm(frames):
    # Multiple channels, an outlier whose square would overflow half precision,
    # and invalid rows deliberately unlike the valid ones.
    x = torch.randn(1, 32, 3500, generator=torch.Generator().manual_seed(42)) * 25
    x[0, 0, 0] = 630
    x[:, :, frames:] = -401
    mask = (torch.arange(3500) < frames)[None, None].float()
    norm = torch.nn.GroupNorm(1, 32)
    with torch.no_grad():
        norm.weight.fill_(0.8)
        norm.bias.fill_(0.25)
        expected = norm(x[:, :, :frames])
        actual = WordAligner.normalize(x, mask, norm)
        torch.testing.assert_close(actual[:, :, :frames], expected, atol=1e-5, rtol=1e-5)
        assert torch.count_nonzero(actual[:, :, frames:]) == 0
        half = WordAligner.normalize(x.half(), mask.half(), norm.half())
        assert torch.isfinite(half).all()
        torch.testing.assert_close(half[:, :, :frames].float(), expected, atol=0.005, rtol=0.004)
