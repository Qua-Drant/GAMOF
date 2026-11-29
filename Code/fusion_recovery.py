"""Restore partitioned parent coverage when a child fails downstream."""
import json
import pandas as pd
import geopandas as gpd
from shapely import wkb
from shapely.ops import unary_union

def restore_failed_partitions(final, initial):
    if '_fusion_cuts' not in initial:
        return final
    result=final.copy();by_id={str(r.building_id):r.geometry for r in final.itertuples()}
    additions=[]
    for _,row in initial.iterrows():
        raw=row.get('_fusion_cuts')
        if not isinstance(raw,str) or not raw:continue
        cuts=json.loads(raw)
        failed=[c for c in cuts if c['child_id'] not in by_id]
        if not failed:continue
        # Roll back the partition transaction in the original coordinate frame.
        restored=unary_union([row.geometry]+[wkb.loads(c['geometry_wkb'],hex=True) for c in cuts])
        survivors=[by_id[c['child_id']] for c in cuts if c['child_id'] in by_id]
        if survivors:restored=restored.difference(unary_union(survivors))
        if restored.is_empty or not restored.is_valid or restored.geom_type not in ('Polygon','MultiPolygon'):
            raise ValueError('Invalid partition rollback; refusing silent coverage loss')
        replacement=row.copy();replacement['geometry']=restored
        replacement['refinement_status']='partition_rollback'
        replacement['fusion_recovery_reason']='child_removed'
        replacement['fusion_failed_children']=json.dumps([c['child_id'] for c in failed])
        result=result.loc[~result.building_id.astype(str).eq(str(row.building_id))]
        additions.append(replacement)
    if additions:
        result=gpd.GeoDataFrame(pd.concat([result,gpd.GeoDataFrame(additions,crs=initial.crs)],ignore_index=True),crs=initial.crs)
    return result
