"""Action registry: optional pixel tools for V8. Only selected tools are executed.
All operate on pixels, never file names, labels, generator, caption or paper IDs.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

VERSION='v8_pixel_tools_v1'
TOOL_FIELDS={
    'color':('flat_interior_ratio','flat_residual_p95'),
    'texture':('high_frequency_ratio','texture_tile_p90'),
    'structure':('axis_line_ratio','long_line_coverage'),
}
DESCRIPTIONS={
    'color':'Inspect flat-color interiors and local residuals; gradients/compression can affect these.',
    'texture':'Inspect high-frequency content and tile-level texture heterogeneity; detail and compression can affect these.',
    'structure':'Measure axis alignment and long straight-line coverage; normal diagram layout can affect these.',
}
TOOL_NAMES=tuple(TOOL_FIELDS)
FIXED_TOOLS=('texture','structure')

def gray_rgb(path):
    with Image.open(path) as im:
        im=im.convert('RGBA')
        canvas=Image.new('RGBA',im.size,'white');canvas.alpha_composite(im)
        im=canvas.convert('RGB')
        # Preserve ratio; resize long edge to 768, no padding/metadata.
        factor=768/max(im.size)
        size=tuple(max(1,round(x*factor)) for x in im.size)
        im=im.resize(size,Image.Resampling.LANCZOS)
        rgb=np.asarray(im)
    return rgb,np.asarray(im.convert('L'),dtype=np.float64)/255.

def _color(rgb,g):
    smooth=ndi.gaussian_filter(g,sigma=1.,mode="reflect")
    # Compare normalized channel variation in flat, non-near-white interiors.
    channel_spread=(rgb.max(axis=2).astype(float)-rgb.min(axis=2))/255.
    edge=np.abs(ndi.laplace(smooth,mode="reflect"))
    interior=(g<.97)&(edge<.035)
    flat=interior&(np.abs(g-smooth)<.025)
    ratio=float(flat.sum()/interior.sum()) if interior.any() else None
    residual=float(np.percentile(np.maximum(np.abs(g-smooth),channel_spread*.05)[flat],95)) if flat.any() else None
    return {'flat_interior_ratio':ratio,'flat_residual_p95':residual}

def _texture(rgb,g):
    win=np.outer(np.hanning(g.shape[0]),np.hanning(g.shape[1]))
    power=np.abs(np.fft.rfft2((g-g.mean())*win))**2
    freq=np.hypot(np.fft.fftfreq(g.shape[0])[:,None],np.fft.rfftfreq(g.shape[1])[None,:])
    total=power[freq>0].sum()
    local=np.abs(g-ndi.gaussian_filter(g,sigma=.65,mode="reflect"))
    ys=np.array_split(local,min(6,g.shape[0]),axis=0)
    tiles=[float(tile.mean()) for y in ys for tile in np.array_split(y,min(6,g.shape[1]),axis=1)]
    return {'high_frequency_ratio':float(power[freq>=.25].sum()/total) if total>1e-12 else None,
            'texture_tile_p90':float(np.percentile(tiles,90)) if tiles else None}

def _structure(rgb,g):
    # Sobel gradient orientation and contiguous straight edge runs. The tool
    # measures axis-oriented structures, not a ground-truth line detector.
    gx=ndi.sobel(g,axis=1,mode='reflect')/8.;gy=ndi.sobel(g,axis=0,mode='reflect')/8.
    mag=np.hypot(gx,gy)
    edge=mag>.06
    if not edge.any():return {'axis_line_ratio':None,'long_line_coverage':0.}
    ratio=float((np.minimum(abs(gx),abs(gy))[edge]/mag[edge]<=.10).mean())
    # Normal direction is vertical for horizontal lines and vice versa.
    horizontal=edge&(abs(gx)<=.25*abs(gy));vertical=edge&(abs(gy)<=.25*abs(gx))
    length=max(4,int(np.hypot(*g.shape)*.035))
    def mark_runs(mask):
        marked=np.zeros(mask.shape,bool)
        for i,line in enumerate(mask):
            transitions=np.diff(np.r_[False,line,False].astype(np.int8))
            for a,b in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)):
                if b-a>=length:marked[i,a:b]=True
        return marked
    long=mark_runs(horizontal)|mark_runs(vertical.T).T
    return {'axis_line_ratio':ratio,'long_line_coverage':float(long.mean())}

def validate(tool,values):
    if tool not in TOOL_FIELDS or set(values)!=set(TOOL_FIELDS[tool]):
        raise ValueError('V8 量化工具输出字段不匹配')
    for val in values.values():
        if val is not None and (isinstance(val,bool) or not isinstance(val,(int,float)) or not np.isfinite(val) or not 0<=val<=1.000000001):
            raise ValueError('V8 量化工具数值非法')
    return {k:None if v is None else float(min(v,1.)) for k,v in values.items()}

def execute(tool,path):
    if tool not in TOOL_NAMES:raise ValueError('未注册工具: '+str(tool))
    rgb,g=gray_rgb(Path(path))
    result={'color':_color,'texture':_texture,'structure':_structure}[tool](rgb,g)
    return validate(tool,result)
