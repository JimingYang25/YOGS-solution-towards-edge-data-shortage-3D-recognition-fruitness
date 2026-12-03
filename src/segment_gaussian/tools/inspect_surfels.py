"""Inspect frozen surfel/3DGS models without optimization; export view-depth patches."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch

from ..evaluation import image_metrics
from ..inspection import color_image, title
from ..io import new_output, read_json, read_image, local_path, sha256, write_json, write_image
from ..model import GaussianCloud
from ..renderer import get_renderer
from ..surfel_renderer import render_surfels
from ..training import load_training_views, view_tensors
from .train_surfels import depth_normals


def extract_depth_patch(depth, alpha, mask, K, T, rgb, output, stride=4):
    """Separate camera patch, not a watertight/fused/metric-validated mesh."""
    h,w=depth.shape
    yy,xx=np.meshgrid(np.arange(0,h,stride),np.arange(0,w,stride),indexing='ij')
    z=depth[yy,xx]
    supported=mask&(alpha>=.5)&np.isfinite(depth)&(depth>0)
    keep=supported[yy,xx]
    ray=np.stack((xx+.5,yy+.5,np.ones_like(xx)),-1)@np.linalg.inv(K).T
    xyz=ray*z[...,None];xyz=(xyz-T[:3,3])@T[:3,:3]
    index=np.full(z.shape,-1,int);index[keep]=np.arange(keep.sum())
    faces=[]
    for row in range(z.shape[0]-1):
        for col in range(z.shape[1]-1):
            region=np.s_[yy[row,col]:yy[row+1,col]+1,xx[row,col]:xx[row,col+1]+1]
            if not supported[region].all():continue
            block=depth[region]
            if block.max()-block.min()>.02*np.median(block):continue
            for vertices in [((row,col),(row,col+1),(row+1,col)),((row+1,col),(row,col+1),(row+1,col+1))]:
                ids=[index[v] for v in vertices]
                if min(ids)<0:continue
                zs=np.array([z[v] for v in vertices])
                if zs.max()-zs.min()<=.02*np.median(zs):faces.append(ids)
    colors=(np.clip(rgb[yy,xx][keep],0,1)*255).astype(np.uint8)
    with output.open('w',encoding='ascii') as f:
        f.write(f'ply\nformat ascii 1.0\ncomment Independent view-depth patch; not a fused reconstruction\nelement vertex {keep.sum()}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        for p,c in zip(xyz[keep],colors):f.write(' '.join(map(str,[*p,*c]))+'\n')
        for ids in faces:f.write('3 '+' '.join(map(str,ids))+'\n')
    return {'vertices':int(keep.sum()),'faces':len(faces),'stride':stride,'maximum_relative_triangle_depth_jump':.02,
            'support_rule':'Every full-resolution pixel in each source cell must pass mask, alpha and finite-positive-depth gates; cell depth range <=2% of median.',
            'limitation':'Independent masked view-depth patch. No TSDF fusion, no watertightness or surface accuracy claim.'}


def leak_metrics(alpha, mask, support):
    dilated=cv2.dilate(mask.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))>0
    exterior=support&~dilated
    predicted=(alpha>=.5)&support;truth=mask&support
    return {'exterior_opacity_mass':float(alpha[exterior].sum()/max(alpha[support].sum(),1e-12)),
            'alpha_iou_05':float((predicted&truth).sum()/max((predicted|truth).sum(),1)),
            'exterior_alpha_gt_01_pixels':int(((alpha>.1)&exterior).sum())},exterior


@torch.no_grad()
def inspect_surfels(train_scene, evaluation_scene, checkpoint, baseline_checkpoint, calibration_path, output):
    output=new_output(output)
    model,metadata=GaussianCloud.load(checkpoint)
    baseline,_=GaussianCloud.load(baseline_checkpoint)
    if metadata['scene_sha256']!=sha256(train_scene):raise ValueError('Training scene hash changed')
    render3d=get_renderer('torch_tiled')
    calibration=read_json(calibration_path)
    K0=np.asarray(calibration['camera_matrix'],np.float64)
    D=np.asarray(calibration['distortion_coefficients'],np.float64)
    rows=[];panels=[];geometry_panels=[]
    for group,scene_path in [('train',train_scene),('reserved',evaluation_scene)]:
        scene,views=load_training_views(scene_path,'cuda',minimum_views=1)
        mp=(scene_path.parent/scene['prepared_manifest']).resolve();manifest=read_json(mp)
        entries={e['name']:e for e in manifest['frames']}
        for view in views:
            rgb,a,info=render_surfels(model,view['T'],view['intrinsics'],view['width'],view['height'])
            rgb3,a3,_=render3d(baseline,view['T'],view['intrinsics'],view['width'],view['height'])
            target,fg,bg=view_tensors(view,'cuda')
            mask=read_image(local_path(mp.parent,entries[view['name']]['mask']),True)>0
            mx,my=cv2.initUndistortRectifyMap(K0,D,None,K0,(view['width'],view['height']),cv2.CV_32FC1)
            support=(mx>=0)&(my>=0)&(mx<=view['width']-1)&(my<=view['height']-1)
            alpha=a[...,0].cpu().numpy();alpha3=a3[...,0].cpu().numpy()
            leak,exterior=leak_metrics(alpha,mask,support);leak3,_=leak_metrics(alpha3,mask,support)
            metrics=image_metrics(rgb,a,target,fg,bg);metrics3=image_metrics(rgb3,a3,target,fg,bg)
            depth=info['depth'][...,0].cpu().numpy()
            valid=mask&(alpha>.5)&np.isfinite(depth)&(depth>0)
            normals=depth_normals(info['depth'],view['intrinsics'])
            rn=torch.nn.functional.normalize(info['normal'][1:-1,1:-1],dim=-1,eps=1e-8)
            agreement=(rn*normals).sum(-1).cpu().numpy()
            reliable=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)[1:-1,1:-1]
            cosine=float(agreement[reliable].mean()) if reliable.any() else None
            prefix=group+'_'+Path(view['name']).stem
            patch=extract_depth_patch(depth,alpha,mask,np.asarray(view['K']),np.asarray(view['world_to_camera']),rgb.cpu().numpy(),output/(prefix+'_surface.ply'))
            row={'group':group,'name':view['name'],'surfel':dict(metrics,**leak),'baseline_3dgs':dict(metrics3,**leak3),
                 'depth_quantiles':np.quantile(depth[valid],[0,.05,.5,.95,1]).tolist() if valid.any() else None,
                 'normal_cosine_mean':cosine,'surface_patch':patch}
            rows.append(row)
            leakimage=color_image(rgb);leakimage[(alpha>.1)&exterior]=[0,0,255]
            images=[title(color_image(target*fg[...,None]),view['name']+' target'),title(color_image(rgb3),'3DGS frozen'),title(color_image(rgb),'2D disks'),title(cv2.cvtColor((alpha*255).astype(np.uint8),cv2.COLOR_GRAY2BGR),'2D alpha'),title(leakimage,'Red: outside YOLO+8px')]
            panel=np.hstack([cv2.resize(i,(320,240)) for i in images]);write_image(output/(prefix+'_comparison.png'),panel)
            if group=='reserved':panels.append(panel)
            lo,hi=np.quantile(depth[valid],[.02,.98]) if valid.any() else (0,1)
            scaled=np.clip((depth-lo)/max(hi-lo,1e-8),0,1)
            depthimage=cv2.applyColorMap((scaled*255).astype(np.uint8),cv2.COLORMAP_TURBO);depthimage[~valid]=0
            normalimage=color_image(torch.nn.functional.normalize(info['normal'],dim=-1,eps=1e-8)*.5+.5);normalimage[~valid]=0
            surfaceimage=np.zeros_like(normalimage);surfaceimage[1:-1,1:-1]=color_image(normals*.5+.5);surfaceimage[~valid]=0
            geom=np.hstack([cv2.resize(title(i,label),(320,240)) for i,label in [(depthimage,'Depth (per-view color range)'),(normalimage,'Rendered disk normals'),(surfaceimage,'Depth-derived normals')]])
            write_image(output/(prefix+'_geometry.png'),geom)
            if group=='reserved':geometry_panels.append(geom)
            np.savez_compressed(output/(prefix+'_geometry.npz'),depth=depth,alpha=alpha,normals=info['normal'].cpu().numpy(),K=np.asarray(view['K']),T=np.asarray(view['world_to_camera']))
    write_image(output/'reserved_comparison.png',np.vstack(panels));write_image(output/'reserved_geometry.png',np.vstack(geometry_panels))
    write_json(output/'report.json',{'protocol':'Frozen conditional render, same prepared RGB/masks/cameras; all-RGB SfM. No optimization at reserved views.',
                                   'checkpoint_sha256':sha256(checkpoint),'baseline_sha256':sha256(baseline_checkpoint),'rows':rows,
                                   'surface_limit':'Per-camera depth patches; no fused mesh or physical surface ground truth.'})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['train-scene','evaluation-scene','checkpoint','baseline-checkpoint','calibration','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();inspect_surfels(a.train_scene,a.evaluation_scene,a.checkpoint,a.baseline_checkpoint,a.calibration,a.output)

if __name__=='__main__':main()
