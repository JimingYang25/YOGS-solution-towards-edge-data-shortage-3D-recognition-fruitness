"""Compare two inspected reconstructions on an identical calibrated scene."""
from pathlib import Path
import cv2
import numpy as np
from .io import new_output, read_json, sha256, write_image, write_json
from .training import load_training_views


def compare_reconstructions(scene_path, baseline_inspection, candidate_inspection, output):
    scene_path, baseline, candidate = map(Path, (scene_path, baseline_inspection, candidate_inspection))
    reports = [read_json(folder/'inspection_report.json') for folder in (baseline, candidate)]
    digest = sha256(scene_path)
    if any(report['scene_sha256'] != digest for report in reports):
        raise ValueError('Comparisons require identical scenes, poses and supervision')
    for report in reports:
        if sha256(Path(report['checkpoint'])) != report['checkpoint_sha256']:
            raise ValueError('An inspected checkpoint has changed')
    _, views = load_training_views(scene_path, 'cpu')
    lookup = [{row['name']: row for row in report['metrics']} for report in reports]
    expected = {view['name'] for view in views}
    if any(set(rows) != expected for rows in lookup):
        raise ValueError('Both inspections must cover every scene camera')
    output = new_output(Path(output))
    rows, metrics = [], []
    def panel(image, label):
        scale = min(384/image.shape[1], 384/image.shape[0])
        resized = cv2.resize(image, (max(1, round(image.shape[1]*scale)), max(1, round(image.shape[0]*scale))))
        canvas = np.zeros((412,384,3), dtype=np.uint8)
        top, left = 28+(384-resized.shape[0])//2, (384-resized.shape[1])//2
        canvas[top:top+resized.shape[0],left:left+resized.shape[1]] = resized
        cv2.putText(canvas,label,(5,19),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
        return canvas
    for view in sorted(views, key=lambda view: view['name']):
        name, fg = view['name'], view['foreground'].numpy()
        a, b = (table[name] for table in lookup)
        if a['foreground_pixels'] != b['foreground_pixels'] or a['foreground_pixels'] != int(fg.sum()):
            raise ValueError('Foreground supervision differs')
        x,y,w,h = cv2.boundingRect(fg.astype(np.uint8))
        x0,y0,x1,y1 = max(0,x-48),max(0,y-48),min(view['width'],x+w+48),min(view['height'],y+h+48)
        target = cv2.cvtColor((view['target'].numpy()*fg[...,None]*255).astype(np.uint8),cv2.COLOR_RGB2BGR)
        images = [target]
        for directory in (baseline,candidate):
            image = cv2.imread(str(directory/(Path(name).stem+'_rgb.png')))
            if image is None or image.shape != target.shape:
                raise ValueError('Missing or incorrectly sized inspection image: '+name)
            images.append(image)
        captions = [name+' reliable FG',
                    f"{reports[0]['gaussian_count']} GS; {a['final_fg_psnr_db']:.2f} dB",
                    f"{reports[1]['gaussian_count']} GS; {b['final_fg_psnr_db']:.2f} dB"]
        rows.append(np.hstack([panel(image[y0:y1,x0:x1],label) for image,label in zip(images,captions)]))
        metrics.append({'name':name,'baseline_fg_l1':a['final_fg_l1'],'candidate_fg_l1':b['final_fg_l1'],
            'baseline_fg_psnr_db':a['final_fg_psnr_db'],'candidate_fg_psnr_db':b['final_fg_psnr_db'],
            'baseline_bg_alpha':a['final_bg_alpha_mean'],'candidate_bg_alpha':b['final_bg_alpha_mean']})
    for page,offset in enumerate(range(0,len(rows),4),1):
        write_image(output/f'comparison_page_{page:02d}.png',np.vstack(rows[offset:offset+4]))
    summary = {}
    for key in metrics[0]:
        if key != 'name':
            values = [row[key] for row in metrics if row[key] is not None]
            summary[key] = float(np.mean(values)) if values else None
    summary.update({'frames':len(metrics),'baseline_gaussians':reports[0]['gaussian_count'],
        'candidate_gaussians':reports[1]['gaussian_count'],
        'views_with_lower_fg_l1':sum(row['candidate_fg_l1']<row['baseline_fg_l1'] for row in metrics),
        'scene_sha256':digest,'identical_pixel_grid_and_masks':True,'held_out_test':False,
        'baseline_checkpoint_sha256':reports[0]['checkpoint_sha256'],
        'candidate_checkpoint_sha256':reports[1]['checkpoint_sha256'],'per_frame':metrics})
    write_json(output/'comparison.json',summary)
    print('Saved identical-scene comparison:',output,flush=True)
    return summary
