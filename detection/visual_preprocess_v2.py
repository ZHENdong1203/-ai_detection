"""Native-resolution candidate evidence, not an AI classifier."""
import cv2
import numpy as np
from PIL import Image
VERSION='flat_fill_v2'

def analyze(path, overlay=False):
    with Image.open(path) as im:
        rgba=im.convert('RGBA'); bg=Image.new('RGBA',rgba.size,'white'); bg.alpha_composite(rgba)
        rgb=np.array(bg.convert('RGB'))
    h,w=rgb.shape[:2]
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
    lo=rgb.min(axis=2); hi=rgb.max(axis=2)
    white=(lo>=235)&((hi-lo)<=20)
    # Include neutral and pastel fills; near-white fills remain ambiguous.
    fill=(lo<235)&(hi>=60)
    radius=max(2,min(6,round(min(h,w)/500)))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    closed=cv2.morphologyEx(fill.astype(np.uint8),cv2.MORPH_CLOSE,kernel)
    interior=cv2.erode(closed,kernel).astype(bool)
    # Local robust background and color residual; exclude structural edges.
    smooth=cv2.medianBlur(rgb,5)
    smooth_lab=cv2.cvtColor(smooth,cv2.COLOR_RGB2LAB).astype(np.float32)
    residual=np.linalg.norm(lab-smooth_lab,axis=2)
    local_std=np.sqrt(np.maximum(0,cv2.blur(smooth_lab**2,(7,7))-cv2.blur(smooth_lab,(7,7))**2)).max(axis=2)
    stable=interior&(local_std<=7)
    candidate=white&stable&((lab[:,:,0]-smooth_lab[:,:,0])>=8)&(residual>=12)
    # Use complete white components to avoid counting fragments of lettering.
    n,labels,stats,_=cv2.connectedComponentsWithStats(white.astype(np.uint8),connectivity=8)
    mask=np.zeros((h,w),bool); points=[]
    for i in range(1,n):
        x,y,bw,bh,area=map(int,stats[i]); limit=2*radius+1
        if area>limit**2//2 or max(bw,bh)>limit or x<radius or y<radius or x+bw+radius>w or y+bh+radius>h:continue
        comp=labels[y:y+bh,x:x+bw]==i
        if not candidate[y:y+bh,x:x+bw][comp].all():continue
        ring=fill[y-radius:y+bh+radius,x-radius:x+bw+radius]
        if ring.mean()<.65:continue
        pixels=lab[y-radius:y+bh+radius,x-radius:x+bw+radius][ring]
        if pixels.std(axis=0).max()>9:continue
        mask[y:y+bh,x:x+bw]|=comp;points.append((x,y,bw,bh))
    eligible=int(stable.sum()); count=int(mask.sum()); values=residual[stable&~mask]
    result={'version':VERSION,'width':w,'height':h,'eligible_fill_pixels':eligible,'eligible_fill_ratio':eligible/(h*w),'candidate_count':len(points),'candidate_pixels':count,'candidate_pixel_ratio':count/eligible if eligible else None,'candidates_per_megapixel_fill':len(points)*1e6/eligible if eligible else None,'flat_fill_residual_mean':float(values.mean()) if values.size else None,'flat_fill_residual_p95':float(np.percentile(values,95)) if values.size else None,'analysis_radius':radius,'example_boxes_xywh':points[:30]}
    if overlay:
        for x,y,bw,bh in points:cv2.rectangle(rgb,(max(0,x-3),max(0,y-3)),(x+bw+3,y+bh+3),(255,0,0),1)
        return result,rgb,mask.astype(np.uint8)*255
    return result
