"""Build only the repository's FPS and (for CF) Chamfer kernels."""
from pathlib import Path
import sys
import torch
from torch.utils.cpp_extension import load


def native(cf):
    base = Path('Pointnet2_PyTorch/pointnet2_ops_lib/pointnet2_ops/_ext-src').resolve()
    fps = load('drn_fps', [str(base/'src'/f) for f in ('sampling.cpp', 'sampling_gpu.cu', 'bindings.cpp')],
               extra_include_paths=[str(base/'include')], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'])
    sys.modules['pointnet2_ops._ext'] = fps
    if cf:
        src = Path('extensions/chamfer_dist')
        sys.modules['chamfer'] = load('chamfer', [str(src/f) for f in ('chamfer_cuda.cpp', 'chamfer.cu')])
    return fps.furthest_point_sampling


if __name__ == '__main__':
    assert torch.cuda.device_count() == 2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2))
    cf = sys.argv[1] == 'control'
    fps = native(cf)
    if sys.argv[1] == 'half':
        from knn_cuda import KNN
        from pointnet2_ops import pointnet2_utils
    for i in range(2):
        with torch.cuda.device(i):
            x = torch.randn(1, 64, 3, device='cuda', requires_grad=True)
            ids = fps(x.detach(), 16)
            assert ids.shape == (1, 16) and ids.unique().numel() == 16
            if cf:
                from extensions.chamfer_dist import ChamferFunction
                y = x.detach()[:, :16].contiguous()
                a, b = ChamferFunction.apply(x, y)
                torch.testing.assert_close(a, (x.detach()[:, :, None]-y[:, None]).square().sum(-1).amin(-1),
                                           atol=1.e-5, rtol=1.e-5)
                (a.mean()+b.mean()).backward()
                assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
            print('NATIVE_OK', i, torch.cuda.get_device_name(i), torch.cuda.mem_get_info(), flush=True)
