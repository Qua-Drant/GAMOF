"""Experimental splitting of narrow mask connections, without reference labels."""
import numpy as np
from scipy import ndimage as ndi

def split_necks(mask, radius):
    if radius < 1:
        return mask.copy()
    components,n = ndi.label(mask)
    output=mask.copy()
    for i,sl in enumerate(ndi.find_objects(components),1):
        if sl is None:continue
        component=components[sl]==i
        # Padding ensures erosion treats the crop boundary as background.
        padded=np.pad(component,radius+1)
        distance=ndi.distance_transform_edt(padded)
        seeds,k=ndi.label(distance>radius)
        counts=np.bincount(seeds.ravel())
        keep=np.flatnonzero(counts>=64);keep=keep[keep!=0]
        if len(keep)<2:continue
        markers=np.zeros_like(seeds)
        for j,seed in enumerate(keep,1):markers[seeds==seed]=j
        costs=np.asarray(254*(1-distance/max(float(distance.max()),1)),dtype=np.uint8)
        costs[~padded]=255
        labels=ndi.watershed_ift(costs,markers.astype(np.int32))
        boundaries=np.zeros_like(padded)
        boundaries[:-1] |= labels[:-1]!=labels[1:]
        boundaries[:,:-1] |= labels[:,:-1]!=labels[:,1:]
        labels[~padded|boundaries]=0
        core=labels[radius+1:-radius-1,radius+1:-radius-1]>0
        output[sl] &= ~component | core
    return output
