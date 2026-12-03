import numpy as np
import pytest
from segment_gaussian.tools.inspect_surfels import extract_depth_patch, leak_metrics


def test_depth_patch_plane_and_discontinuity(tmp_path):
    depth=np.ones((8,8));alpha=np.ones_like(depth);mask=np.ones_like(depth,dtype=bool)
    K=np.eye(3);T=np.eye(4);rgb=np.full((8,8,3),.5)
    report=extract_depth_patch(depth,alpha,mask,K,T,rgb,tmp_path/'plane.ply',stride=2)
    assert report['vertices']==16 and report['faces']==18
    depth[:,4:]=3
    report=extract_depth_patch(depth,alpha,mask,K,T,rgb,tmp_path/'step.ply',stride=2)
    assert report['faces']==12
    mask[:]=False
    report=extract_depth_patch(depth,alpha,mask,K,T,rgb,tmp_path/'empty.ply')
    assert report['vertices']==report['faces']==0


@pytest.mark.parametrize('gap', ['mask','alpha','depth_step','nonfinite_depth'])
def test_depth_patch_does_not_bridge_unsampled_gap(tmp_path,gap):
    depth=np.ones((8,8));alpha=np.ones_like(depth);mask=np.ones_like(depth,dtype=bool)
    if gap=='mask':mask[:,2:4]=False
    elif gap=='alpha':alpha[:,2:4]=0
    elif gap=='depth_step':depth[:,2:4]=3
    else:depth[:,2:4]=np.nan
    report=extract_depth_patch(depth,alpha,mask,np.eye(3),np.eye(4),np.zeros((8,8,3)),tmp_path/'gap.ply',stride=4)
    assert report['vertices']==4 and report['faces']==0


def test_leakage_uses_full_support():
    mask=np.zeros((40,40),bool);mask[15:25,15:25]=True
    alpha=mask.astype(float);support=np.ones_like(mask)
    clean,_=leak_metrics(alpha,mask,support)
    assert clean['exterior_opacity_mass']==0 and clean['alpha_iou_05']==1
    alpha[0:3,0:3]=1
    dirty,_=leak_metrics(alpha,mask,support)
    assert dirty['exterior_opacity_mass']>0 and dirty['alpha_iou_05']<1
