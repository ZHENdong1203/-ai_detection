"""V7 fresh-image extraction. Purely local evidence, never read label/metadata."""
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
from .v7 import NATIVE, CONTROLLED

def normalized_image(path):
    # Fully standardized pixel canvas, lossless intermediate. Intentionally
    # distort aspect ratio for controlled sensitivity test; not a training default.
    with Image.open(path) as image:
        rgba=image.convert('RGBA')
        white=Image.new('RGBA',rgba.size,'white');white.alpha_composite(rgba)
        return white.convert('RGB').resize((768,768),Image.Resampling.LANCZOS)

def additional_features(image):
    """Scale-controlled edge/frequency and tile-level visual evidence."""
    g=np.asarray(image.convert('L'),dtype=np.float64)/255.
    dx=np.diff(g,axis=1,append=g[:,-1:]);dy=np.diff(g,axis=0,append=g[-1:,:])
    edge=np.hypot(dx,dy)>.08
    # Exclude DC; quantify high-frequency spectral power. Window to limit edge artifacts.
    win=np.outer(np.hanning(g.shape[0]),np.hanning(g.shape[1]))
    signal=(g-g.mean())*win
    power=np.abs(np.fft.rfft2(signal))**2
    fy=np.fft.fftfreq(g.shape[0])[:,None];fx=np.fft.rfftfreq(g.shape[1])[None,:]
    radius=np.hypot(fx,fy)
    total=power[radius>0].sum()
    tiles=edge.reshape(6,128,6,128).mean(axis=(1,3))
    return {'edge_density':float(edge.mean()),'high_frequency_ratio':float(power[radius>=.25].sum()/total) if total>0 else None,
            'local_edge_p90':float(np.percentile(tiles,90))}

def extract(path,schema):
    # Same native algorithm as V6 logs: crucial for train/test compatibility.
    from .visual_preprocess_v2 import analyze
    if schema==NATIVE:return analyze(path)
    if schema!=CONTROLLED:raise ValueError('Unknown feature schema')
    im=normalized_image(path)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'normalized.png';im.save(p,format='PNG')
        raw=analyze(p)
    return {**raw,**additional_features(im),'version':CONTROLLED}
