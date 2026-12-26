"""Check a pinned CloudFixer denoiser as a linear-path velocity. CPU only, no update."""
import contextlib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch

from cloudfixer_diffusion import verify_gamma


def load_prior(source, weights):
    spec = json.loads(Path("cfgs/cloudfixer_transfer_assets.json").read_text())
    head = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "-C", source, "diff", "--quiet", "HEAD", "--", "diffusion"], check=True)
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if head != spec["author_commit"] or digest != spec["diffusion_sha256"]:
        raise ValueError("Expected the registered CloudFixer source and ModelNet40 weights")
    sys.path.insert(0, str(source.resolve()))
    from diffusion.build_model import get_model
    opts = SimpleNamespace(model="transformer", probabilistic_model="diffusion", diffusion_steps=500,
                           diffusion_noise_schedule="polynomial_2", diffusion_noise_precision=1e-5,
                           diffusion_loss_type="l2")
    with contextlib.redirect_stdout(sys.stderr):
        net = get_model(opts, torch.device("cpu"))
    intended = net.gamma.gamma.detach().clone()
    net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
    return net.eval().requires_grad_(False), dict(author=head, sha256=digest,
                                                gamma=verify_gamma(net.gamma.gamma, intended))


@torch.no_grad()
def check_attention(d):
    """Isolate QKV layout and head count. This is not a WFM implementation."""
    # Replay the input seen by each attention module, including the time token.
    inputs = []
    blocks = d.backbone.resblocks
    hooks = [b.attn.register_forward_pre_hook(lambda m, args: inputs.append(args[0])) for b in blocks]
    d(torch.randn(1, 3, 1024), torch.tensor([80]))
    for hook in hooks:
        hook.remove()
    errors = {}
    for heads in (8, 4):
        alt = torch.nn.MultiheadAttention(512, heads, batch_first=True).eval()
        diffs = []
        for block, y in zip(blocks, inputs, strict=True):
            src = block.attn
            for target, packed in [(alt.in_proj_weight, src.c_qkv.weight), (alt.in_proj_bias, src.c_qkv.bias)]:
                # CloudFixer packs Q,K,V inside each head. PyTorch groups all heads by Q,K,V.
                target.copy_(packed.view(8, 3, 64, -1).transpose(0, 1).reshape_as(packed))
            alt.out_proj.load_state_dict(src.c_proj.state_dict())
            ref = src(y)
            delta = alt(y, y, y, need_weights=False)[0] - ref
            diffs.append((float(delta.abs().max()), float(delta.norm() / ref.norm())))
        absolute, relative = zip(*diffs)
        errors[str(heads)] = dict(max_abs=max(absolute), min_rel_l2=min(relative), max_rel_l2=max(relative))
    assert errors["8"]["max_rel_l2"] < 1e-5 < errors["4"]["min_rel_l2"]
    return errors


def check(net, n, tick, previous, backward):
    x, noise = torch.randn(2, 1, n, 3)
    mask = torch.ones_like(x[..., :1])

    def coeff(k):
        t = torch.tensor([[k / net.T]])
        assert int(t * net.T) == k
        g = net.gamma(t)
        a, b = net.alpha(g, x), net.sigma(g, x)
        return t, a, b, a / (a + b)

    t, a, b, s = coeff(tick)
    _, ap, bp, sp = coeff(previous)
    z = s*x + (1-s)*noise
    with torch.no_grad():
        state = a*x + b*noise
        eps = net.phi(state, t, mask)
        clean = (state - b*eps) / a
        expected = ap*clean + bp*eps
    with torch.set_grad_enabled(backward):
        velocity = (z - net.phi((a+b)*z, t, mask)) / s
        if backward:
            (velocity - (x-noise)).square().mean().backward()
    actual = (ap+bp)*(z + (sp-s)*velocity.detach())
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    return dict(points=n, ticks=[tick, previous], s=float(s), max_abs=float((actual-expected).abs().max()))


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(20261226)
    prior, report = load_prior(*map(Path, sys.argv[1:]))
    d = prior.dynamics
    for layer in [*d.backbone.resblocks[-2:], d.ln_post, d.output_proj]:
        layer.requires_grad_(True)
    report.update(torch=str(torch.__version__), seed=torch.initial_seed(),
                  counts={k: sum(p.numel() for p in m.parameters()) for k, m in d.named_children()},
                  trainable=sum(p.numel() for p in d.parameters() if p.requires_grad),
                  steps=[check(prior, 1024, 80, 70, False), check(prior, 2048, 40, 30, False),
                         check(prior, 1024, 250, 240, True)])
    for p in d.parameters():
        assert p.requires_grad == (p.grad is not None)
        if p.requires_grad:
            assert torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
    report.update(gradient_tensors=sum(p.grad is not None for p in d.parameters()),
                  network_parameters=sum(report["counts"].values()))
    report["attention_by_heads"] = check_attention(d)
    print(json.dumps(report, indent=2))
