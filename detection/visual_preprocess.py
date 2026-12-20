"""Native resolution multi-scale fill artifacts; descriptive evidence, not a classifier."""
import cv2
import numpy as np
from PIL import Image
VERSION='flat_fill_v3'

def analyze(path, overlay=False, details=False, threshold=5.0):
    with Image.open(path) as im:
        rgba=im.convert('RGBA'); bg=Image.new('RGBA',rgba.size,'white'); bg.alpha_composite(rgba); rgb=np.array(bg.convert('RGB'))
    h,w=rgb.shape[:2]; radius=max(2,min(8,round(min(h,w)/350)))
    lab=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
    L=lab[:,:,0]; chroma=np.linalg.norm(lab[:,:,1:],axis=2)
    k=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    # Estimate fill from smoothed color, not from the anomalous pixels themselves.
    smooth=cv2.medianBlur(lab,5); sl=smooth[:,:,0]; sc=np.linalg.norm(smooth[:,:,1:],axis=2)
    fill=((sl>25)&(sl<97)&((sc>5)|(sl<89))).astype(np.uint8)
    fill=cv2.morphologyEx(fill,cv2.MORPH_CLOSE,k(radius*2))
    # Strong structural edges (text, borders) are excluded; weak texture is retained.
    edge=(cv2.morphologyEx(sl,cv2.MORPH_GRADIENT,k(1))>16).astype(np.uint8)
    valid=cv2.erode(fill,k(radius)).astype(bool)&~cv2.dilate(edge,k(radius)).astype(bool)
    n,labels,stats,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8),8)
    keep=stats[:,4]>=max(100,round(h*w*.00008)); keep[0]=False; valid=keep[labels]
    residual=np.linalg.norm(lab-smooth,axis=2)
    bright=np.maximum(L-sl,0)
    for r in (radius, radius*3, radius*6):
        bright=np.maximum(bright,cv2.morphologyEx(L,cv2.MORPH_TOPHAT,k(r)))
    # White components are distinct from broad bright patches.
    white=((L>91)&(chroma<13)).astype(np.uint8)
    nw,wl,ws,_=cv2.connectedComponentsWithStats(white,8)
    specks=np.zeros((h,w),bool); boxes=[]
    for i in range(1,nw):
        x,y,bw,bh,a=map(int,ws[i]);
        if a>max(16,4*radius**2) or max(bw,bh)>radius*4:continue
        comp=wl[y:y+bh,x:x+bw]==i
        if np.all(valid[y:y+bh,x:x+bw][comp]) and np.mean(bright[y:y+bh,x:x+bw][comp])>=threshold:
            specks[y:y+bh,x:x+bw]|=comp; boxes.append((x,y,bw,bh))
    patch=valid&(bright>=threshold); abnormal=valid&((residual>=threshold)|patch)
    high=L-cv2.GaussianBlur(L,(0,0),1.2)
    variance=np.maximum(0,cv2.blur(L*L,(7,7))-cv2.blur(L,(7,7))**2)
    def summarize(m):
        count=int(m.sum()); v=residual[m]
        return dict(valid_pixels=count,bright_patch_ratio=float(patch[m].mean()) if count else None,abnormal_region_ratio=float(abnormal[m].mean()) if count else None,lab_residual_mean=float(v.mean()) if count else None,lab_residual_p95=float(np.percentile(v,95)) if count else None,high_frequency_energy=float(np.mean(high[m]**2)) if count else None,local_texture_variance=float(variance[m].mean()) if count else None)
    regions=[]
    for i in np.flatnonzero(keep):
        x,y,bw,bh,a=map(int,stats[i]); m=labels[y:y+bh,x:x+bw]==i
        ar=float(abnormal[y:y+bh,x:x+bw][m].mean()); rr=residual[y:y+bh,x:x+bw][m]
        regions.append(dict(box=[x,y,bw,bh],valid_pixels=a,abnormal_region_ratio=ar,lab_residual_mean=float(rr.mean()),lab_residual_p95=float(np.percentile(rr,95))))
    regions.sort(key=lambda r:r['valid_pixels'],reverse=True)
    count=int(valid.sum()); result=summarize(valid); result.update(version=VERSION,width=w,height=h,threshold=threshold,analysis_radius=radius,eligible_fill_pixels=count,eligible_fill_ratio=count/(h*w),valid_fill_coverage=count/(h*w),candidate_count=len(boxes),candidate_pixels=int(specks.sum()),candidate_pixel_ratio=float(specks.sum()/count) if count else None,candidates_per_megapixel_fill=len(boxes)*1e6/count if count else None,white_speck_density=len(boxes)*1e6/count if count else None,flat_fill_residual_mean=result['lab_residual_mean'],flat_fill_residual_p95=result['lab_residual_p95'],example_boxes_xywh=boxes[:30],region_count=len(regions),affected_region_ratio=sum(r['abnormal_region_ratio']>=.05 for r in regions)/len(regions) if regions else None,regions=regions[:20])
    if not (overlay or details):return result
    score=np.maximum(residual,bright)*valid
    heat=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(score/20,0,1)*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
    blend=rgb.copy(); blend[valid]=cv2.addWeighted(rgb,.45,heat,.55,0)[valid]
    marked=rgb.copy()
    for x,y,bw,bh in boxes:cv2.rectangle(marked,(max(0,x-2),max(0,y-2)),(x+bw+2,y+bh+2),(255,0,0),1)
    if details:return result,{'原图':rgb,'有效区域':valid.astype(np.uint8)*255,'残差图':np.uint8(np.clip(residual*valid/20,0,1)*255),'异常热力图':blend,'白点定位':marked,'异常掩膜':abnormal.astype(np.uint8)*255}
    return result,marked,specks.astype(np.uint8)*255
