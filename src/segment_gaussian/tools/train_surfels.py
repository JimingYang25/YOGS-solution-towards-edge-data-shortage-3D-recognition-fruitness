"""Isolated surface-disk experiment; keeps the production 3DGS loop unchanged."""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from torch.nn import functional as F

from ..config import TrainConfig
from ..depth_prior import load_depth_priors, soft_depth_loss
from ..export import export_ply
from ..io import local_path, new_output, sha256, write_json
from ..losses import masked_mean, object_loss
from ..model import GaussianCloud
from ..surfel_renderer import render_surfels
from ..training import load_training_views, view_tensors


def depth_normals(depth, K):
    """Central-difference normals in camera coordinates, oriented toward camera."""
    h,w=depth.shape[:2]
    y,x=torch.meshgrid(torch.arange(h,device=depth.device,dtype=depth.dtype)+.5,
                       torch.arange(w,device=depth.device,dtype=depth.dtype)+.5,indexing='ij')
    rays=torch.stack((x,y,torch.ones_like(x)),-1)@torch.linalg.inv(K).T
    points=rays*depth
    dx=points[1:-1,2:]-points[1:-1,:-2]
    dy=points[2:,1:-1]-points[:-2,1:-1]
    normal=F.normalize(torch.linalg.cross(dx,dy,dim=-1),dim=-1,eps=1e-8)
    normal=normal*torch.where((normal*points[1:-1,1:-1]).sum(-1,keepdim=True)>0,-1.,1.)
    return normal


@torch.no_grad()
def initialize_disks(model):
    """Local PCA of training-only seeds; no evaluation depth or normal input."""
    xyz=model.means.detach().cpu().numpy()
    _,ids=cKDTree(xyz).query(xyz,k=min(12,len(xyz)))
    local=xyz[ids];local=local-local.mean(1,keepdims=True)
    _,vectors=np.linalg.eigh(np.einsum('nki,nkj->nij',local,local))
    normal=vectors[:,:,0];tangent=vectors[:,:,2]
    second=np.cross(normal,tangent)
    rotation=np.stack((tangent,second,normal),-1)
    xyzw=Rotation.from_matrix(rotation).as_quat()
    model.quats.copy_(torch.as_tensor(xyzw[:,[3,0,1,2]],device=model.means.device,dtype=model.means.dtype))
    model.log_scales[:,2]=math.log(1e-4)


def train_surfels(scene_path, output, config, *, device='cuda', normal_weight=.05, distortion_weight=1000., depth_prior=None, depth_weight=.05):
    if not np.isfinite([normal_weight,distortion_weight,depth_weight]).all() or min(normal_weight,distortion_weight,depth_weight)<0:
        raise ValueError('Geometry weights must be finite and nonnegative')
    config.validate()
    if config.max_gaussians>4096:raise ValueError('Surfel reference cap is 4096')
    scene_path=Path(scene_path).resolve()
    scene,views=load_training_views(scene_path,device)
    priors,prior_hashes=load_depth_priors(depth_prior,scene_path,views,device) if depth_prior is not None else (None,{})
    seed_rng=np.random.default_rng(config.seed)
    camera_rng=np.random.default_rng(np.random.SeedSequence([config.seed,1]))
    torch.manual_seed(config.seed)
    with np.load(local_path(scene_path.parent,scene['seeds']),allow_pickle=False) as seeds:
        xyz,rgb=seeds['xyz'],seeds['rgb']
    if len(xyz)>config.initial_max_gaussians:
        ids=seed_rng.choice(len(xyz),config.initial_max_gaussians,replace=False);xyz,rgb=xyz[ids],rgb[ids]
    model=GaussianCloud(xyz,rgb,device);initialize_disks(model)
    optimizer=model.optimizer(config.learning_rates)
    output=new_output(output)
    metadata={'renderer':'perspective_surfel_torch_v1','scene_sha256':sha256(scene_path),
              'normalization':scene['normalization'],'config':config.to_dict(),
              'normal_weight':normal_weight,'distortion_weight':distortion_weight,
              'normal_start':round(config.iterations*7000/30000),
              'distortion_start':round(config.iterations*3000/30000),
              'initialization':'12-neighbor training-seed PCA; same seed xyz/colors/scales as 3DGS',
              'limits':'Own reference implementation, not author CUDA reproduction; fixed RGB; conditional all-RGB SfM; third scale ignored',
              'code_sha256':{p.name:sha256(p) for p in [Path(__file__),Path(__file__).parents[1]/'surfel_renderer.py']}}
    if priors is not None:
        metadata['depth_prior']={'weight':depth_weight,'start':metadata['distortion_start'],'input_sha256':prior_hashes,
                                 'loss':'relative camera-Z SmoothL1 beta=.05; confidence weighted; detached alpha>.1; FG only'}
        metadata['code_sha256']['depth_prior.py']=sha256(Path(__file__).parents[1]/'depth_prior.py')
    write_json(output/'protocol.json',metadata)
    model.save(output/'initial.pt',metadata)
    counts={v['name']:0 for v in views};order=[]
    scores=torch.zeros(len(model),device=device);score_count=torch.zeros_like(scores)
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    fields=['step','view','loss','rgb_l1','normal','distortion','depth_prior','gaussians','elapsed_s']
    with (output/'training.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for step in range(1,config.iterations+1):
            if not order:order=camera_rng.permutation(len(views)).tolist()
            v=views[order.pop()];counts[v['name']]+=1
            target,fg,bg=view_tensors(v,device)
            optimizer.zero_grad(set_to_none=True)
            rgb,alpha,info=render_surfels(model,v['T'],v['intrinsics'],v['width'],v['height'])
            loss,parts=object_loss(rgb,alpha,target,fg,bg,config.background_alpha_weight,
                                   config.foreground_alpha_weight,dssim_weight=config.dssim_weight)
            normal_loss=rgb.sum()*0;dist_loss=masked_mean(info['distortion'],fg)
            if step>metadata['normal_start'] and normal_weight:
                surface=depth_normals(info['depth'],v['intrinsics'])
                reliable=fg&(alpha[...,0].detach()>.1)
                valid=F.avg_pool2d(reliable[None,None].float(),3,stride=1)[0,0]==1
                error=1-(info['normal'][1:-1,1:-1]*surface).sum(-1)
                normal_loss=masked_mean(error,valid)
            total=loss+config.scale_regularization*model.log_scales[:,:2].exp().mean()
            if step>metadata['distortion_start']:total=total+distortion_weight*dist_loss
            total=total+normal_weight*normal_loss
            depth_loss=rgb.sum()*0
            if priors is not None and depth_weight and step>metadata['distortion_start']:
                prior,confidence=priors[v['name']]
                depth_loss=soft_depth_loss(info['depth'],alpha,prior,confidence,fg)
                total=total+depth_weight*depth_loss
            if not torch.isfinite(total):raise RuntimeError(f'Nonfinite surfel loss at {step}')
            total.backward()
            for name,p in model.named_parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():raise RuntimeError(f'Nonfinite gradient {name} at {step}')
            g=info['means2d'].grad
            if g is not None:
                magnitude=(g[0].detach()*g.new_tensor([v['width']/2,v['height']/2])).norm(dim=-1)
                scores+=magnitude;score_count+=magnitude>0
            optimizer.step();model.constrain()
            with torch.no_grad():model.log_scales[:,2]=math.log(1e-4)
            if config.refine_start<=step<=config.refine_stop and step%config.refine_every==0:
                stats=model.refine(optimizer,scores/score_count.clamp_min(1),config.gradient_threshold,
                                   config.max_gaussians,config.max_splits_per_refinement)
                with torch.no_grad():model.log_scales[:,2]=math.log(1e-4)
                scores=torch.zeros(len(model),device=device);score_count=torch.zeros_like(scores)
                print(f'Refine {step}: {stats}',flush=True)
            if step==1 or step%config.log_every==0 or step==config.iterations:
                row=dict(step=step,view=v['name'],loss=float(total.detach()),rgb_l1=float(parts['rgb_l1'].detach()),
                         normal=float(normal_loss.detach()),distortion=float(dist_loss.detach()),depth_prior=float(depth_loss.detach()),gaussians=len(model),elapsed_s=time.perf_counter()-started)
                writer.writerow(row);stream.flush();print(row,flush=True)
            if step%config.save_every==0:model.save(output/f'step_{step:06d}.pt',dict(metadata,iteration=step))
    model.save(output/'final.pt',dict(metadata,iteration=config.iterations))
    export_ply(model,output/'thin_disk_viewer.ply')
    report=dict(metadata,completed=True,iterations=config.iterations,gaussians=len(model),training_steps_per_view=counts,
                elapsed_s=time.perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
                ply_limit='Thin 3D Gaussian viewer proxy, not mesh or native 2DGS format')
    write_json(output/'run_report.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--normal-weight',type=float,default=.05);p.add_argument('--distortion-weight',type=float,default=1000.)
    p.add_argument('--depth-prior',type=Path);p.add_argument('--depth-weight',type=float,default=.05)
    a=p.parse_args();train_surfels(a.scene,a.output,TrainConfig.load(a.config),normal_weight=a.normal_weight,distortion_weight=a.distortion_weight,depth_prior=a.depth_prior,depth_weight=a.depth_weight)

if __name__=='__main__':main()
