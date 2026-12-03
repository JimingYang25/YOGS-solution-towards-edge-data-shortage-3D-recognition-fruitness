import math
import numpy as np
import pytest
import torch
from segment_gaussian.model import GaussianCloud
from segment_gaussian.surfel_renderer import render_surfels, _batch, NEAR, FAR


def setup(device='cpu'):
    model = GaussianCloud(np.array([[0,0,2],[0,0,3]],np.float32),
                          np.array([[.8,.1,.2],[.1,.2,.9]],np.float32),device).double()
    with torch.no_grad():
        model.log_scales[:,:2] = math.log(.3)
        model.opacity_logits[:] = 0
    K = torch.tensor([[30.,0,16.5],[0,30.,16.5],[0,0,1]],dtype=torch.double,device=device)
    return model,torch.eye(4,dtype=torch.double,device=device),K


def test_center_compositing_depth_and_squared_distortion():
    m,T,K = setup()
    rgb,a,info = render_surfels(m,T,K,33,33)
    torch.testing.assert_close(rgb[16,16],m.color_logits.sigmoid()[0]*.5+m.color_logits.sigmoid()[1]*.25)
    assert a[16,16,0].item() == pytest.approx(.75)
    assert info['depth'][16,16,0].item() == pytest.approx(7/3)
    assert info['median_depth'][16,16,0].item() == pytest.approx(2)
    d = FAR/(FAR-NEAR)*NEAR*(1/2-1/3)
    assert info['distortion'][16,16,0].item() == pytest.approx(2*.5*.25*d*d)
    torch.testing.assert_close(info['normal'][16,16],torch.tensor([0.,0.,-.75],dtype=torch.double))


def test_tilted_plane_ray_intersection():
    m,T,K = setup()
    angle=.4
    with torch.no_grad():
        m.quats[0] = m.quats.new_tensor([math.cos(angle/2),0,math.sin(angle/2),0])
        m.opacity_logits[1]=-12
    _,a,info = render_surfels(m,T,K,33,33)
    # n=(sin(theta),0,cos(theta)); n dot (z*ray-[0,0,2])=0.
    expected=2*math.cos(angle)/(math.cos(angle)+math.sin(angle)*4/30)
    assert info['depth'][16,20,0].item() == pytest.approx(expected,rel=1e-9)
    assert a[16,20,0]>0


@pytest.mark.parametrize('recompute',[False,True])
def test_finite_difference_and_recompute(recompute):
    m,T,K=setup()
    with torch.no_grad():
        m.means[0,0]=.03
        m.quats[0,2]=.12
    def objective():
        rgb,a,info=render_surfels(m,T,K,33,33,recompute=recompute)
        return rgb[10:23,11:24].square().sum()+info['distortion'].sum()*100
    loss=objective();loss.backward()
    for name,axis in [('means',(0,0)),('log_scales',(0,0)),('quats',(0,2))]:
        p=getattr(m,name);actual=p.grad[axis].item();eps=1e-5
        with torch.no_grad(): p[axis]+=eps
        upper=objective().item()
        with torch.no_grad(): p[axis]-=2*eps
        lower=objective().item()
        with torch.no_grad(): p[axis]+=eps
        assert actual==pytest.approx((upper-lower)/(2*eps),rel=2e-4,abs=2e-5)
    assert m.log_scales.grad[:,2].abs().max()==0


def test_planner_matches_all_primitive_dense():
    m,T,K=setup()
    from segment_gaussian.model import quaternion_matrix
    with torch.no_grad(): m.quats[0,2]=.9; m.means[0,0]=.2
    rgb,a,info=render_surfels(m,T,K,70,45)
    R=quaternion_matrix(m.quats)
    H=K[None]@torch.cat((R[:,:,:2]*m.log_scales[:,:2].exp()[:,None],m.means[:,:,None]),-1)
    center=(m.means@K.T)[:,:2]/m.means[:,2:]
    yy,xx=torch.meshgrid(torch.arange(45,dtype=torch.double)+.5,torch.arange(70,dtype=torch.double)+.5,indexing='ij')
    pix=torch.stack((xx,yy),-1).reshape(1,-1,2)
    n=R[:,:,2];n=n*torch.where((n*m.means).sum(-1,keepdim=True)>0,-1.,1.)
    dense=_batch(H,center,n,m.opacity_logits.sigmoid(),m.color_logits.sigmoid(),torch.tensor([[0,1]]),pix,torch.ones((1,2),dtype=torch.bool)).reshape(45,70,10)
    torch.testing.assert_close(rgb,dense[...,:3])
    torch.testing.assert_close(a,dense[...,3:4])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_cuda_gradient_parity():
    cpu,T,K=setup();gpu,Tg,Kg=setup('cuda')
    outputs=[]
    for m,t,k in [(cpu,T,K),(gpu,Tg,Kg)]:
        rgb,a,info=render_surfels(m,t,k,33,33)
        (rgb.square().sum()+a.sum()*.1+info['depth'].sum()*.01).backward()
        assert info['means2d'].grad is not None
        outputs.append((rgb.detach().cpu(),[p.grad.cpu() for p in m.parameters()]))
    torch.testing.assert_close(outputs[0][0],outputs[1][0])
    for a,b in zip(outputs[0][1],outputs[1][1]): torch.testing.assert_close(a,b)


def test_clipped_scene():
    m,T,K=setup()
    with torch.no_grad():m.means[:,2]=-1
    rgb,a,info=render_surfels(m,T,K,33,33)
    assert rgb.count_nonzero()==a.count_nonzero()==0
    rgb.sum().backward()
    assert m.means.grad.count_nonzero()==0
