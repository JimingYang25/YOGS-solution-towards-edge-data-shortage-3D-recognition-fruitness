"""Experimental perspective disks, pure Torch; checkpointed first-order tiles.

Not the authors' CUDA pipeline: center ordering, per-ray plane depths, squared
normalized-depth distortion, degree-zero color. Third scale is ignored.
"""
import math
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from .model import quaternion_matrix

NEAR, FAR = .01, 1000.
TILE, PAIRS = 32, 262144


def _batch(H, center, normal, opacity, color, ids, pixels, valid):
    h = H[ids]
    x, y = pixels[..., 0, None], pixels[..., 1, None]
    hu = x[..., None] * h[:, None, :, 2] - h[:, None, :, 0]
    hv = y[..., None] * h[:, None, :, 2] - h[:, None, :, 1]
    cross = torch.linalg.cross(hu, hv, dim=-1)
    denom = cross[..., 2]
    safe = torch.where(denom.abs() > 1e-10, denom, torch.ones_like(denom))
    uv = cross[..., :2] / safe[..., None]
    depth = (uv * h[:, None, :, 2, :2]).sum(-1) + h[:, None, :, 2, 2]
    delta = pixels[:, :, None] - center[ids][:, None]
    power = torch.minimum(uv.square().sum(-1), 2 * delta.square().sum(-1))
    a = (opacity[ids][:, None] * torch.exp(-.5 * power)).clamp(max=.99)
    good = valid[:, None] & (denom.abs() > 1e-10) & (depth > NEAR) & (depth < FAR)
    a = torch.where(good & (a >= 1/255), a, torch.zeros_like(a))
    trans = torch.cumprod(torch.cat((torch.ones_like(a[..., :1]), 1-a), -1), -1)[..., :-1]
    weights = a * trans
    mass = weights.sum(-1, keepdim=True)
    rgb = weights @ color[ids]
    normals = weights @ normal[ids]
    z = torch.where(good, depth, torch.ones_like(depth))
    expected = (weights * z).sum(-1, keepdim=True)
    m = FAR / (FAR-NEAR) * (1-NEAR/z)
    # Translation-invariant moments avoid cancellation of nearly equal ~1s.
    m = m - m[..., :1]
    prefix = lambda t: t.cumsum(-1)-t
    distortion = (2*weights*(m.square()*prefix(weights) + prefix(weights*m.square())
                             - 2*m*prefix(weights*m))).sum(-1, keepdim=True).clamp_min(0)
    median_index = ((weights.cumsum(-1) < mass*.5).sum(-1)).clamp(max=weights.shape[-1]-1)
    median = z.gather(-1, median_index[..., None])
    median = torch.where(mass > 0, median, torch.zeros_like(median))
    return torch.cat((rgb, mass, expected, normals, median, distortion), -1)


@torch.no_grad()
def _plan(H, center, opacity, active, width, height):
    """Project support square, union lowpass; near crossing uses full image."""
    r = (2*torch.log((255*opacity).clamp_min(1))).sqrt()
    signs = H.new_tensor([[-1,-1], [-1,1], [1,-1], [1,1]])
    local = torch.cat((r[:,None,None]*signs[None], torch.ones_like(r[:,None,None]).expand(-1,4,1)), -1)
    corners = torch.einsum('nij,nkj->nki', H, local)
    crossing = (corners[...,2] <= NEAR).any(-1)
    projected = corners[...,:2]/corners[...,2:].clamp_min(NEAR)
    lo = torch.minimum(projected.amin(1), center-r[:,None]/math.sqrt(2))
    hi = torch.maximum(projected.amax(1), center+r[:,None]/math.sqrt(2))
    lo[crossing], hi[crossing] = H.new_tensor([0,0]), H.new_tensor([width,height])
    lo, hi = lo.cpu().numpy(), hi.cpu().numpy()
    active = active.cpu().numpy()
    groups = {}
    for y in range(0, height, TILE):
        for x in range(0, width, TILE):
            keep = np.flatnonzero(active & (hi[:,0] >= x) & (lo[:,0] <= x+TILE)
                                 & (hi[:,1] >= y) & (lo[:,1] <= y+TILE))
            if len(keep):
                size = 1 << (len(keep)-1).bit_length()
                groups.setdefault(size, []).append((x,y,keep))
    return groups


def render_surfels(model, world_to_camera, K, width, height, background=None, *, recompute=True):
    if not 0 < len(model) <= 4096 or width < 1 or height < 1:
        raise ValueError('Surfel reference requires 1..4096 disks and positive dimensions')
    means = model.means
    T, K = world_to_camera.to(means), K.to(means)
    if T.shape != (4,4) or K.shape != (3,3) or not torch.allclose(K[2], K.new_tensor([0,0,1])):
        raise ValueError('Expected rigid 4x4 camera and standard pinhole K')
    camera = means @ T[:3,:3].T + T[:3,3]
    z = camera[:,2]
    safe_z = torch.where(z.abs() > 1e-8, z, torch.ones_like(z))
    center = ((camera @ K.T)[:,:2]/safe_z[:,None])[None]
    if center.requires_grad:
        center.retain_grad()
    rotation = T[:3,:3][None] @ quaternion_matrix(model.quats)
    tangent = rotation[:,:,:2] * model.log_scales[:,:2].exp()[:,None]
    projected = K[None] @ tangent
    translation = torch.cat((center[0]*z[:,None], z[:,None]), -1)
    H = torch.cat((projected, translation[:,:,None]), -1)
    normal = rotation[:,:,2]
    normal = normal * torch.where((normal*camera).sum(-1,keepdim=True)>0, -1., 1.)
    opacity, color = model.opacity_logits.sigmoid(), model.color_logits.sigmoid()
    order = z.detach().argsort()
    H, normal, opacity, color = H[order], normal[order], opacity[order], color[order]
    ordered_center = center[0,order]
    active = (z[order] > NEAR) & (z[order] < FAR) & (opacity.detach() >= 1/255)
    groups = _plan(H, ordered_center, opacity, active, width, height)
    values, addresses = [], []
    oy, ox = torch.meshgrid(torch.arange(TILE,device=means.device), torch.arange(TILE,device=means.device), indexing='ij')
    offsets = torch.stack((ox.flatten(),oy.flatten()), -1)
    for size, tiles in groups.items():
        batch_size = max(1, PAIRS//(TILE*TILE*size))
        for start in range(0,len(tiles),batch_size):
            batch = tiles[start:start+batch_size]
            ids = torch.zeros((len(batch),size),device=means.device,dtype=torch.long)
            valid = torch.zeros_like(ids,dtype=torch.bool)
            for b, (_,_,keep) in enumerate(batch):
                ids[b,:len(keep)] = torch.as_tensor(keep,device=means.device)
                valid[b,:len(keep)] = True
            origins = means.new_tensor([[t[0],t[1]] for t in batch])
            pixels = offsets[None]+origins[:,None]+.5
            args = (H,ordered_center,normal,opacity,color,ids,pixels,valid)
            out = checkpoint(_batch,*args,use_reentrant=False) if recompute and torch.is_grad_enabled() else _batch(*args)
            xy = (pixels-.5).long()
            inside = (xy[...,0]<width)&(xy[...,1]<height)
            addresses.append((xy[...,1]*width+xy[...,0])[inside])
            values.append(out[inside])
    flat = means.new_zeros((width*height,10)) + means.sum()*0
    if values:
        flat = flat.index_copy(0,torch.cat(addresses),torch.cat(values))
    out = flat.reshape(height,width,10)
    rgb, alpha = out[...,:3], out[...,3:4]
    if background is not None:
        rgb = rgb + (1-alpha)*torch.as_tensor(background,device=means.device,dtype=means.dtype)
    depth = out[...,4:5]/alpha.clamp_min(1e-8)
    return rgb, alpha, {'means2d':center, 'depth':depth, 'normal':out[...,5:8],
                        'median_depth':out[...,8:9], 'distortion':out[...,9:10]}


render_surfels.max_gaussians = 4096
