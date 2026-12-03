import numpy as np
import torch
from segment_gaussian.model import GaussianCloud, quaternion_matrix
from segment_gaussian.tools.train_surfels import depth_normals, initialize_disks


def test_depth_normals_plane_and_gradient():
    K=torch.tensor([[10.,0,3.5],[0,10.,3.5],[0,0,1]],dtype=torch.double)
    depth=torch.full((7,7,1),2.,dtype=torch.double,requires_grad=True)
    normal=depth_normals(depth,K)
    expected=torch.zeros_like(normal);expected[...,2]=-1
    torch.testing.assert_close(normal,expected)
    (normal[...,0]*torch.arange(5,dtype=torch.double)[None]).sum().backward()
    assert torch.isfinite(depth.grad).all() and depth.grad.abs().sum()>0


def test_pca_uses_seed_tangent_plane():
    x,y=np.meshgrid(np.linspace(-.1,.1,4),np.linspace(-.1,.1,4))
    xyz=np.stack((x.ravel(),y.ravel(),np.ones(16)),1).astype(np.float32)
    m=GaussianCloud(xyz,np.full_like(xyz,.5),'cpu');initialize_disks(m)
    R=quaternion_matrix(m.quats)
    torch.testing.assert_close(R[:,:,2].abs(),torch.tensor([[0.,0,1.]]).expand(16,-1))
    torch.testing.assert_close(torch.linalg.det(R),torch.ones(16))
    assert m.log_scales[:,2].exp().max()<.000101
