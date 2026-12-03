"""Calibrate an OpenCV pinhole USB camera from a preserved checkerboard session."""
from pathlib import Path
import argparse
import hashlib
import json
import cv2
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def fit(objects, images, shape, flags):
    return cv2.calibrateCameraExtended(objects, images, shape, None, None, flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 150, 1e-9))


def heldout_error(obj, corners, K, dist):
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or tvec[2,0] <= 0:
        raise RuntimeError('Held-out board pose failed')
    projected = cv2.projectPoints(obj, rvec, tvec, K, dist)[0].reshape(-1,2)
    return float(np.sqrt(np.mean(np.sum((projected-corners.reshape(-1,2))**2,axis=1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--columns', type=int, default=9)
    parser.add_argument('--rows', type=int, default=6)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    session, output = args.session.resolve(), args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/'corners').mkdir()
    session_info = json.loads((session/'session.json').read_text())
    shape = tuple(session_info['image_size_px'])
    pattern = (args.columns,args.rows)
    obj = np.zeros((args.columns*args.rows,3),np.float32)
    obj[:,:2] = np.mgrid[:args.columns,:args.rows].T.reshape(-1,2)
    objects, images, names, sources, tiles = [], [], [], [], []
    all_points = []
    for path in sorted((session/'frames').glob('*.png')):
        image = cv2.imread(str(path))
        if image is None or image.shape[1::-1] != shape:
            raise ValueError(f'Invalid image size: {path}')
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCornersSB(gray,pattern,cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
        record = {'name':path.name,'sha256':digest(path),'detected':bool(ok)}
        if ok:
            corners = np.asarray(corners,np.float32).reshape(-1,1,2)
            objects.append(obj.copy());images.append(corners);names.append(path.name)
            record['corners_px'] = corners.reshape(-1,2).tolist()
            all_points.append(corners.reshape(-1,2))
            cv2.drawChessboardCorners(image,pattern,corners,ok)
        sources.append(record)
        cv2.putText(image,f'{path.name} {"DETECTED" if ok else "NOT DETECTED"}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0) if ok else (0,0,255),1)
        cv2.imwrite(str(output/'corners'/path.name),image)
        tiles.append(cv2.resize(image,(320,240)))
        print(path.name,'detected' if ok else 'failed',flush=True)
    save(output/'detections.json',{'session':str(session),'pattern_inner_corners':pattern,'frames':sources})
    if len(images)<10:
        raise RuntimeError(f'Only {len(images)} detected views; need at least10')
    while len(tiles)%4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(output/'corner_detection_sheet.png'),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
    models = [('radial2',cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3,2),
              ('radial2_tangential',cv2.CALIB_FIX_K3,4),('radial3_tangential',0,5)]
    candidates, results = [], {}
    # Chronological blocks reduce leakage from neighboring near-identical poses.
    folds = np.array_split(np.arange(len(images)),5)
    for name,flags,complexity in models:
        full = fit(objects,images,shape,flags)
        errors=[];fold_parameters=[]
        for fold in folds:
            train=[i for i in range(len(images)) if i not in fold]
            fitted=fit([objects[i] for i in train],[images[i] for i in train],shape,flags)
            K,d=fitted[1:3]
            errors.extend(heldout_error(objects[i],images[i],K,d) for i in fold)
            fold_parameters.append({'K':K.tolist(),'distortion':d.ravel().tolist()})
        score=float(np.sqrt(np.mean(np.square(errors))))
        entry={'model':name,'flags':flags,'distortion_parameter_count':complexity,'fit_rms_px':float(full[0]),
            'blocked_5fold_heldout_rms_px':score,'heldout_errors_px':errors,'camera_matrix':full[1].tolist(),
            'distortion_coefficients':full[2].ravel().tolist(),'fold_parameters':fold_parameters}
        candidates.append(entry);results[name]=full
        print(name,'fit RMS',full[0],'heldout RMS',score,flush=True)
    best=min(c['blocked_5fold_heldout_rms_px'] for c in candidates)
    # Select the simplest model within5% of the best held-out score.
    selected=min((c for c in candidates if c['blocked_5fold_heldout_rms_px']<=best*1.05),key=lambda c:c['distortion_parameter_count'])
    rms,K,dist,rvecs,tvecs,std_intrinsics,std_extrinsics,per_view=results[selected['model']]
    save(output/'model_comparison.json',{'validation':'Five chronological held-out blocks; fit intrinsics only on training blocks, then fit each held-out board pose',
        'selection_rule':'Simplest distortion model within5% of best blocked-heldout RMS','selected':selected['model'],'candidates':candidates})
    corners=np.vstack(all_points)
    coverage=np.zeros((shape[1],shape[0],3),np.uint8)
    for x,y in corners:
        cv2.circle(coverage,(round(float(x)),round(float(y))),2,(0,220,255),-1)
    cv2.imwrite(str(output/'corner_coverage.png'),coverage)
    normals=[]
    for rvec in rvecs:
        n=cv2.Rodrigues(rvec)[0][:,2]
        if n[2]<0:n=-n
        normals.append(n)
    normal_angles=np.degrees(np.arccos(np.clip(np.asarray(normals)@np.asarray(normals).T,-1,1)))
    std=std_intrinsics.ravel()
    report={'status':'calibrated_from_checkerboard_session_requires_coverage_review','source_session':str(session),
        'source_session_sha256':digest(session/'session.json'),'camera_index':session_info['camera_index'],
        'camera_backend':session_info['backend'],'image_size_px':list(shape),'checkerboard_inner_corners':list(pattern),
        'square_size_mm':None,'board_coordinate_unit':'one square; physical square size not supplied',
        'model':'OpenCV pinhole '+selected['model'],'camera_matrix':K.tolist(),
        'distortion_coefficient_order':['k1','k2','p1','p2','k3'],'distortion_coefficients':dist.ravel().tolist(),
        'source_frame_count':len(sources),'used_frame_count':len(images),'detection_failed':[s['name'] for s in sources if not s['detected']],
        'fit_reprojection_rms_px':float(rms),'blocked_5fold_heldout_rms_px':selected['blocked_5fold_heldout_rms_px'],
        'intrinsic_standard_deviation':{'fx_px':float(std[0]),'fy_px':float(std[1]),'cx_px':float(std[2]),'cy_px':float(std[3])},
        'corner_bounds_px':{'min':corners.min(axis=0).tolist(),'max':corners.max(axis=0).tolist()},
        'maximum_board_normal_separation_degrees':float(normal_angles.max()),
        'per_view':[{'name':name,'rms_px':float(error),'rotation_vector':r.ravel().tolist(),'translation_in_squares':t.ravel().tolist()} for name,error,r,t in zip(names,per_view.ravel(),rvecs,tvecs)],
        'image_processing':'Raw640x480; camera matrix uses OpenCV integer pixel centers; no geometric +0.5 shift here',
        'limitations':['Screen-displayed planar target; reflections or display distortion can bias corners','Physical square size unknown; intrinsic estimates remain in pixels','Focus/zoom stability not recorded by capture metadata','Accuracy outside observed corner coverage is not directly validated']}
    save(output/'calibration.json',report)
    # Keep original K and full resolution, consistent with the reconstruction pipeline.
    indices=[0,len(names)//2,len(names)-1]
    comparisons=[]
    for i in indices:
        raw=cv2.imread(str(session/'frames'/names[i]))
        corrected=cv2.undistort(raw,K,dist,None,K)
        for picture,label in ((raw,'RAW'),(corrected,'UNDISTORTED original K')):
            cv2.putText(picture,label,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),1)
        comparisons.append(np.hstack([raw,corrected]))
    cv2.imwrite(str(output/'undistortion_comparison.png'),np.vstack(comparisons))
    print('SAVED',output/'calibration.json',flush=True)
    print(json.dumps({k:v for k,v in report.items() if k not in ('per_view','limitations')},indent=2),flush=True)


if __name__=='__main__':
    main()
