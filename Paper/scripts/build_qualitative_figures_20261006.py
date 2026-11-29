"""Rebuild the current bilingual result figures from saved formal evidence only.

No inference, geometry optimisation, evaluation, matching, selection manifest or
intermediate output is run or written. Global TP/FP/FN labels are read unchanged.
All figure outputs replace existing publication assets.

Public release usage (no licence-restricted data required for Figs. 5, 6, 8, 9, 11):
    python Paper/scripts/build_qualitative_figures_20261006.py --en-svg         --data-root <GAMOF_public_data_v1.0> --output <figure_dir> [--paper-tables <tables_dir>]
Figs. 7 and 10 need the licence-restricted orthophotos and reference annotations
(--restricted-root); without them they are skipped with a notice.
"""
import argparse
import sys
from pathlib import Path
import json
import math
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds, bounds as window_bounds, Window
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
from matplotlib.patheffects import Normal
from shapely.geometry import box
from shapely.geometry.polygon import orient

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / 'Paper/GAMOF_Builiding'
_PARSER = argparse.ArgumentParser(add_help=False)
_PARSER.add_argument('--data-root', type=Path, help='Unpacked GAMOF_public_data_v1.0 directory')
_PARSER.add_argument('--output', type=Path, help='Directory for the generated SVG/PDF figures')
_PARSER.add_argument('--paper-tables', type=Path, help='Optional manuscript tables/ directory for value cross-checks')
_PARSER.add_argument('--restricted-root', type=Path, help='Optional root holding licence-restricted orthophotos and references')
_CLI, _PARTS = _PARSER.parse_known_args()
DATA_ROOT = _CLI.data_root.resolve() if _CLI.data_root else None
FORMAL = DATA_ROOT / 'formal_v1' if DATA_ROOT else ROOT / 'results/20261018_sam3_formal_v1'
PAPER_TABLES = _CLI.paper_tables.resolve() if _CLI.paper_tables else PAPER / 'tables'
TABLE_CHECKS = PAPER_TABLES.is_dir()
RESTRICTED = _CLI.restricted_root.resolve() if _CLI.restricted_root else ROOT
RESTRICTED_FIGURES = {'correction', 'qualitative', 'initialisation', 'correction_compact', 'qualitative_multi'}


def restricted_available():
    return all((RESTRICTED / f'results/study_20260929/truth/{region}/truth.gpkg').is_file()
               and (RESTRICTED / f'Archive/Data/{region}/Ortho/orthophoto.tif').is_file()
               for region in ('Brooklyn', 'DanDong', 'GuangZhou'))
METHODS = ['raw_osm', 'append', 'sam3_native', 'he2023_reproduction', 'guarded_overlap']
REGIONS = ['Brooklyn', 'DanDong', 'GuangZhou']
REGION_NAMES = {'en':['Brooklyn','Dandong','Guangzhou'], 'zh':['布鲁克林','丹东','广州']}
# Comparison methods in greyscale; GAMOF is the single accent colour.
COLORS = ['#CFCFCF','#A6A6A6','#7A7A7A','#4A4A4A','#1868A8']
# The 16 regional comparison methods (ablations and descriptive variants excluded).
RANK_METHODS = {'raw_osm':('Raw OSM','原始 OSM'), 'append':('OSM + SAM 3','OSM + SAM 3'),
                'osm_plus_rsbuilding':('OSM + RSBuilding','OSM + RSBuilding'), 'sam3_native':('SAM 3','SAM 3'),
                'rsbuilding':('RSBuilding','RSBuilding'), 'skysense_o':('SkySense-O','SkySense-O'),
                'cbrnet':('CBR-Net','CBR-Net'), 'hdnet':('HD-Net','HD-Net'), 'hisup':('HiSup','HiSup'),
                'deeplabv3plus':('DeepLabV3+','DeepLabV3+'), 'unet':('U-Net','U-Net'), 'ffl':('FFL','FFL'),
                'polyworld':('PolyWorld','PolyWorld'), 'he2023_reproduction':('He et al.','He 等'),
                'vargas2019_reproduction':('Vargas-Muñoz et al.','Vargas-Muñoz 等'), 'guarded_overlap':('GAMOF','GAMOF')}
NAMES = {'en':['Raw OSM','OSM + SAM 3','SAM 3','He et al.','GAMOF'],
         'zh':['原始 OSM','OSM + SAM 3','SAM 3','He 等','GAMOF']}
METRICS = ['area_f1','object_f1','boundary_f1']
METRIC_NAMES = {'en':['Area F1','Object F1','Boundary F1'], 'zh':['面积 F1','对象 F1','边界 F1']}
ZH = {
    # Fig. 7 merges the former regional Figs. 7-9 (one row per region).
    7:PAPER/'figs/diagnostics_v2_20261005/native_initialisation_zh.pdf',
    5:PAPER/'figs/final_20261001/regional_f1_zh.pdf',
    6:PAPER/'figs/final_20261001/correction_cases_zh.pdf',
    15:PAPER/'figs/diagnostics_20261005/population_detection_zh.pdf',
    10:PAPER/'figs/extraction_diagnostics_20261004/qualitative_brooklyn_zh.pdf',
    11:PAPER/'figs/extraction_diagnostics_20261004/qualitative_dandong_zh.pdf',
    12:PAPER/'figs/extraction_diagnostics_20261004/qualitative_guangzhou_zh.pdf',
}
plt.rcParams.update({'font.size':8, 'font.family':'Times New Roman', 'pdf.fonttype':42,
                     'ps.fonttype':42, 'axes.linewidth':.55, 'xtick.major.width':.5,
                     'ytick.major.width':.5, 'axes.spines.top':False, 'axes.spines.right':False,
                     'savefig.facecolor':'white'})
REGISTRY = pd.read_csv(FORMAL/'case_registry.csv')
SUMMARY = pd.read_csv(FORMAL/'summary/primary_single_instance.csv')
_CACHE = {}

def local_path(value):
    value = str(value)
    if value.startswith('/'):  # absolute POSIX path recorded on another machine
        value = value[value.index('results/'):] if '/results/' in value else value
    path = Path(value)
    return path if path.is_absolute() else (DATA_ROOT or ROOT)/path

def configure(lang):
    plt.rcParams['font.family'] = ['SimSun','Times New Roman'] if lang=='zh' else ['Times New Roman']

ZH3_OUTPUT = None
ZH3_FORMAT = 'pdf'
ZH3_NUMBERS = {5:5, 'rank':6, 6:7, 15:8, 7:9, 10:10, 11:11, 12:12}

def save(fig, number, lang):
    if ZH3_OUTPUT is not None:
        path = ZH3_OUTPUT / f'fig{ZH3_NUMBERS[number]:02}.{ZH3_FORMAT}'
        artists = tuple(fig.legends) + tuple(fig.texts) + tuple(fig.artists)
        fig.savefig(path, dpi=330, bbox_inches='tight', pad_inches=.10,
                    bbox_extra_artists=artists, metadata={'Title':f'GAMOF | Figure {ZH3_NUMBERS[number]}'})
        plt.close(fig)
        print('SAVED', path, flush=True)
        return
    if number == 'rank':
        path = PAPER/'figures/rank_heatmap.pdf' if lang=='en' else PAPER/'figs/final_20261001/rank_heatmap_zh.pdf'
    else:
        path = PAPER/f'figures/fig{number}.pdf' if lang=='en' else ZH[number]
    if not path.is_file() and number not in (7, 'rank'):
        raise FileNotFoundError('Only existing assets may be replaced: '+str(path))
    fig.savefig(path, dpi=330, metadata={'Title':'GAMOF saved-output analysis','Creator':'GAMOF'}, bbox_inches='tight', pad_inches=.035)
    plt.close(fig)
    print('SAVED '+str(path), flush=True)

def regional_f1(lang):
    configure(lang)
    paired = pd.read_csv(FORMAL/'statistics_v1/paired_spatial_f1.csv')
    fig = plt.figure(figsize=(7.15,6.15))
    gs = fig.add_gridspec(2,3,height_ratios=[1,1.18],hspace=.48,wspace=.36)
    x = np.arange(3)
    for ri,region in enumerate(REGIONS):
        ax = fig.add_subplot(gs[0,ri])
        for mi,method in enumerate(METHODS):
            row = SUMMARY.query('region==@region and method==@method').iloc[0]
            vals = [100*row[m] for m in METRICS]
            ax.bar(x+(mi-2)*.145, vals, width=.137, color=COLORS[mi],zorder=3)
            if method == 'guarded_overlap':
                for xi,v in zip(x,vals):
                    ax.text(xi+(mi-2)*.145, v+1.5, f'{v:.1f}', ha='center', va='bottom', fontsize=5.6, color=COLORS[mi], rotation=90)
        ax.set(ylim=(0,102), yticks=[0,25,50,75,100], xticks=x)
        ax.set_xticklabels(['Area','Object','Boundary'] if lang=='en' else ['面积','对象','边界'], fontsize=7)
        ax.set_title(REGION_NAMES[lang][ri], fontsize=10)
        ax.set_ylabel('F1 (%)' if ri==0 else '',fontsize=8)
        ax.grid(axis='y',color='#E8E8E8',linewidth=.5,zorder=0)
    for mm,metric in enumerate(METRICS):
        ax = fig.add_subplot(gs[1,mm])
        for ri,region in enumerate(REGIONS):
            for ci,method in enumerate(['append','sam3_native','he2023_reproduction']):
                row = paired.query('region==@region and comparator==@method and metric==@metric').iloc[0]
                y = 8-(ri*3+ci)
                c = COLORS[METHODS.index(method)]
                if pd.notna(row.ci_low_pp):
                    ax.errorbar(row.delta_pp,y,xerr=[[row.delta_pp-row.ci_low_pp],[row.ci_high_pp-row.delta_pp]],fmt='o',color=c,ms=3.5,capsize=2,lw=.9)
                else:
                    ax.plot(row.delta_pp,y,'o',color=c,ms=3.5)
                ax.annotate(f'{row.delta_pp:+.2f}',(row.delta_pp,y),xytext=(2,5),textcoords='offset points',fontsize=7,color='#252525')
        labels = [f'{r}: {n}' for r in REGION_NAMES[lang] for n in [NAMES[lang][1],NAMES[lang][2],NAMES[lang][3]]]
        ax.set_yticks(range(8,-1,-1),labels if mm==0 else ['']*9,fontsize=6.3)
        ax.set_ylim(-.65,8.85)
        ax.axvline(0,color='#555555',lw=.65,zorder=0)
        ax.set_title(METRIC_NAMES[lang][mm], fontsize=9)
        ax.set_xlabel('GAMOF - comparator (pp)' if lang=='en' else 'GAMOF - 对比方法（百分点）',fontsize=7)
        ax.grid(axis='x',color='#E8E8E8',lw=.5)
    fig.legend([Patch(color=c) for c in COLORS],NAMES[lang],loc='upper center',bbox_to_anchor=(.52,1),ncol=5,frameon=False,fontsize=7.4,columnspacing=1.1)
    fig.text(.01,.916,'(a) Regional point estimates' if lang=='en' else '(a) 区域点估计',fontsize=8)
    fig.text(.01,.475,'(b) Paired differences' if lang=='en' else '(b) 相对各对照的配对差值',fontsize=8)
    gs.update(hspace=.70)
    fig.subplots_adjust(top=.85,left=.19,right=.97,bottom=.075)
    # Clear the zero line only where it passes through a printed value.
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes[3:]:
        zero_x = ax.transData.transform((0, 0))[0]
        for label in ax.texts:
            bounds = label.get_window_extent(renderer)
            if bounds.x0 < zero_x < bounds.x1:
                offset = (zero_x - bounds.x0) * 72 / fig.dpi
                label.set_x(label.get_position()[0] + offset + 2)
    save(fig,5,lang)

def rank_heatmap(lang):
    """Descriptive ranks of the 16 methods in each region-metric cell; ties take the better rank."""
    configure(lang)
    methods = list(RANK_METHODS)
    cols, ranks = [], np.zeros((len(methods), 9), dtype=int)
    for ri,region in enumerate(REGIONS):
        sub = SUMMARY.query('region==@region').set_index('method').loc[methods]
        for mi,metric in enumerate(METRICS):
            v = sub[metric].to_numpy()
            ranks[:,ri*3+mi] = [1+int((v > x+1e-12).sum()) for x in v]
            cols.append(METRIC_NAMES[lang][mi].replace(' F1','').replace('F1',''))
    order = np.argsort(ranks.mean(axis=1), kind='stable')
    ranks = ranks[order]; names = [RANK_METHODS[methods[i]][0 if lang=='en' else 1] for i in order]
    gamof = int(np.where(np.array(methods)[order]=='guarded_overlap')[0][0])
    fig, ax = plt.subplots(figsize=(7.15,4.1))
    if ZH3_FORMAT == 'svg':
        ax.pcolormesh(np.arange(10)-.5, np.arange(len(names)+1)-.5, ranks,
                      cmap='Greys_r', vmin=-3, vmax=17, shading='flat')
    else:
        ax.imshow(ranks, cmap='Greys_r', vmin=-3, vmax=17, aspect='auto')
    for i in range(ranks.shape[0]):
        for j in range(9):
            ax.text(j, i, str(ranks[i,j]), ha='center', va='center', fontsize=6.8,
                    color='white' if ranks[i,j] <= 6 else 'black', fontweight='bold' if i==gamof else 'normal')
    ax.set_xticks(range(9), cols, fontsize=7)
    ax.set_yticks(range(len(names)), [f'{n} ({m:.2f})' for n,m in zip(names, ranks.mean(axis=1))], fontsize=7)
    ax.get_yticklabels()[gamof].set_fontweight('bold')
    for k in (2.5, 5.5): ax.axvline(k, color='white', lw=2.2)
    for ri in range(3):
        ax.text(ri*3+1, -1.05, REGION_NAMES[lang][ri], ha='center', va='center', fontsize=8.5,clip_on=False)
    ax.tick_params(length=0); ax.spines[:].set_visible(False)
    ax.set_ylim(len(names)-.5, -1.9)
    fig.subplots_adjust(left=.2, right=.99, top=.97, bottom=.055)
    save(fig,'rank',lang)

def population(lang, compact=False):
    configure(lang)
    cohorts = pd.read_csv(FORMAL/'statistics_v1/cohort_metrics.csv')
    cover = pd.read_csv(FORMAL/'statistics_v1/coverage_detection.csv')
    fig,axes=plt.subplots(3,4,figsize=(7.15,4.45 if compact else 5.55))
    for ri,region in enumerate(REGIONS):
        for pi in range(4):
            ax=axes[ri,pi]
            vals=[]
            for method in METHODS:
                t=cohorts.query('region==@region and method==@method and table=="T5"')
                p1=int(t.loc[t.metric.eq('detected_any_source_n'),'value'].iloc[0])
                c=cover.query('region==@region and method==@method').set_index('coverage_bin')
                counts=[p1,int(c.loc['strong_ge_050','detected_n'])-p1,int(c.loc['weak_010_to_lt_050','detected_n']),int(c.loc['missing_lt_010','detected_n'])]
                if pi == 0:
                    expected = int(SUMMARY.query('region==@region and method==@method').iloc[0].n_matched)
                    if sum(counts) != expected:
                        raise ValueError('Population counts do not sum to frozen regional TP')
                vals.append(counts[pi])
            t=cohorts.query('region==@region and method=="raw_osm" and table=="T5"')
            p1n=int(t.loc[t.metric.eq('fixed_initial_reference_n'),'value'].iloc[0])
            c=cover.query('region==@region and method=="raw_osm"').set_index('coverage_bin')
            ns=[p1n,int(c.loc['strong_ge_050','reference_n'])-p1n,int(c.loc['weak_010_to_lt_050','reference_n']),int(c.loc['missing_lt_010','reference_n'])]
            if compact:
                assert all(0 <= v <= ns[pi] for v in vals)
                frame(ax,box=False)
                fills=['#D5D8DC','#ABB2B9','#7B8D8E','#4D5656',NAVY]
                edges=['#566573','#4D5656','#4D5656','#393F3F','#10324A']
                ax.barh(range(5),vals,color=fills,edgecolor=edges,lw=.5,height=.60,zorder=3)
                for yi,v in enumerate(vals):
                    endpoint(ax,v,yi,f'{v} ({100*v/ns[pi]:.0f}%)' if ns[pi] else str(v))
                ax.set_xlim(0,max(2,max(vals)*1.2))
                from matplotlib.ticker import MaxNLocator
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3,integer=True))
                ax.set_ylim(4.65,-1.42)
                ax.set_yticks(range(5),NAMES[lang] if pi==0 else ['']*5)
                ax.tick_params(axis='y',length=0,pad=2)
                ax.text(.98,.99,f'n = {ns[pi]}',ha='right',va='top',transform=ax.transAxes,
                        fontsize=7,color='#444444')
                if ri==0:
                    headers=(['P₁  Initial match','P₂  ≥50% unmatched','P₃  10%–<50%','P₄  Missing (<10%)']
                             if lang=='en' else ['P₁  初始匹配','P₂  ≥50% 未匹配','P₃  10%–<50%','P₄  缺失（<10%）'])
                    ax.set_title(headers[pi],fontsize=8.5)
                if pi==0:
                    region_label(ax,lang,ri,2,54)
                continue
            ax.barh(range(5),vals,color=COLORS,height=.62,zorder=3)
            for yi,v in enumerate(vals):
                ax.text(v+max(vals+[1])*.025,yi,str(v),va='center',fontsize=7.2)
            from matplotlib.ticker import MaxNLocator
            ax.set_xlim(0,max(vals+[1])*1.28)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
            if not any(vals):
                ax.set_xlim(0,2)
                ax.set_xticks([0,1,2])
            ax.set_ylim(4.7,-.7)
            ax.set_yticks(range(5),NAMES[lang] if pi==0 else ['']*5,fontsize=7.5)
            ax.set_title(f'{REGION_NAMES[lang][ri]}: P{pi+1} (n={ns[pi]})',fontsize=8)
            ax.tick_params(axis='x',labelsize=6.4)
            ax.grid(axis='x',color='#E8E8E8',lw=.45,zorder=0)
            if ri==2 and not compact:ax.set_xlabel('Detected references' if lang=='en' else '检出参考对象数',fontsize=7)
    fig.subplots_adjust(left=.14,right=.99,top=.94,bottom=.075,wspace=.3,hspace=.38)
    if compact:
        fig.subplots_adjust(left=.17,right=.99,top=.93,bottom=.06,wspace=.15,hspace=.28)
        fit_value_labels(fig,axes.flat)
        main_svg(fig,'fig09_cohorts')
    else:
        save(fig,15,lang)

def load_region(region):
    if region in _CACHE:return _CACHE[region]
    truth=gpd.read_file(RESTRICTED/f'results/study_20260929/truth/{region}/truth.gpkg',layer='T_auto')
    truth['building_id']=truth.building_id.astype(str)
    frames={}
    matches={}
    for method in METHODS:
        rec=REGISTRY.query('region==@region and method==@method').iloc[0]
        path=local_path(rec.vector_path)
        layer=None if pd.isna(rec.vector_layer) else rec.vector_layer
        f=gpd.read_file(path,layer=layer)
        f['display_id']=f[str(rec.prediction_id_field)].astype(str)
        if f.crs != truth.crs:raise ValueError('CRS mismatch')
        m=pd.read_csv(FORMAL/f'evaluation/{region}/{method}/T_auto/single_instance/matches.csv',dtype={'prediction_id':str,'gt_id':str})
        status=m.loc[m.object_status.isin(['TP','FP'])].set_index('prediction_id').object_status.to_dict()
        f['display_status']=f.display_id.map(status)
        f=f.loc[f.display_status.notna()].copy()
        expected = int(SUMMARY.query('region==@region and method==@method').iloc[0].n_final_unique)
        if len(f) != expected or f.display_id.duplicated().any():
            raise ValueError('Saved canonical prediction population mismatch')
        frames[method]=f
        matches[method]=m
    canonical_ids=set(matches['guarded_overlap'].gt_id.dropna())
    truth=truth.loc[truth.building_id.isin(canonical_ids)].copy()
    _CACHE[region]=(frames,truth,matches)
    return _CACHE[region]

_RASTER_SETTINGS={}
def ortho(region,crs,bounds):
    path=RESTRICTED/f'Archive/Data/{region}/Ortho/orthophoto.tif'
    with rasterio.open(path) as source:
        if region not in _RASTER_SETTINGS:
            interp=[i.name for i in source.colorinterp]
            bands=[interp.index(i)+1 for i in ['red','green','blue']] if all(i in interp for i in ['red','green','blue']) else [1]
            sample=source.read(bands,out_shape=(len(bands),768,768),masked=True,resampling=Resampling.nearest)
            limits=[]
            for band in sample:
                low,high=np.percentile(band.compressed(),[2,98]);limits.append((low,high if high>low else low+1))
            _RASTER_SETTINGS[region]=(bands,limits)
        bands,limits=_RASTER_SETTINGS[region]
        view=source if source.crs==crs else WarpedVRT(source,crs=crs,resampling=Resampling.bilinear)
        try:
            w=from_bounds(*bounds,transform=view.transform)
            w=Window(math.floor(w.col_off),math.floor(w.row_off),math.ceil(w.width)+2,math.ceil(w.height)+2)
            raw=view.read(bands,window=w,masked=True)
            data=np.stack([np.clip((raw[k].filled(low)-low)/(high-low),0,1) for k,(low,high) in enumerate(limits)])
            pix=np.repeat(data[0,...,None],3,axis=2) if len(bands)==1 else data.transpose(1,2,0)
            pix=np.dstack([pix,(~np.any(np.ma.getmaskarray(raw),axis=0)).astype(float)])
            return pix,window_bounds(w,view.transform)
        finally:
            if view is not source:view.close()

def shape_patch(poly,color,lw=.65,fill=.1,dashed=False):
    poly=orient(poly,sign=1)
    verts=[];codes=[]
    for ring in [poly.exterior,*poly.interiors]:
        xy=np.asarray(ring.coords)[:,:2]
        verts.extend(xy);codes.extend([MPath.MOVETO]+[MPath.LINETO]*(len(xy)-2)+[MPath.CLOSEPOLY])
    return PathPatch(MPath(np.asarray(verts),codes),facecolor=matplotlib.colors.to_rgba(color,fill),edgecolor=color,lw=lw,ls='--' if dashed else '-',joinstyle='round')

def draw_geoms(ax,geoms,color,lw=.65,fill=.1,dashed=False):
    for geom in geoms:
        if geom is None or geom.is_empty:continue
        for p in ([geom] if geom.geom_type=='Polygon' else list(geom.geoms)):
            if p.geom_type=='Polygon':ax.add_patch(shape_patch(p,color,lw,fill,dashed))

def select(frame,bounds):
    return frame.loc[frame.geometry.intersects(box(*bounds))]

def setup_map(ax,pixels,extent,bounds):
    ax.imshow(pixels,extent=[extent[0],extent[2],extent[1],extent[3]],origin='upper',interpolation='nearest',rasterized=True)
    ax.set(xlim=(bounds[0],bounds[2]),ylim=(bounds[1],bounds[3]),aspect='equal',xticks=[],yticks=[])
    for s in ax.spines.values():s.set_visible(True);s.set_linewidth(.4);s.set_color('#777777')

# Colour-blind-safe status colours shared by the qualitative figures.
TP,FP,FN='#0072B2','#E69F00','#111111'
INSTANCE_COLOURS=['#0072B2','#E69F00','#009E73','#CC79A7','#56B4E9','#D55E00','#F0E442']
# Display window side (m): about six median building widths per region.
WINDOW_SIDE={'Brooklyn':90.0,'DanDong':100.0,'GuangZhou':130.0}

def grey_background(pixels):
    """Greyscale image lightened by a 38% white overlay; no-data shown in neutral grey."""
    rgb=pixels[...,:3]; valid=pixels[...,3]>0
    grey=rgb.mean(axis=2) if rgb.shape[2]==3 else rgb[...,0]
    nodata=(~valid)|(rgb.max(axis=2)<=1e-6)
    out=.62*grey+.38
    out[nodata]=.80
    return np.repeat(out[...,None],3,axis=2)

def outline(ax,geoms,color,dashed=False,fill=0.0,lw=1.3,halo_lw=2.3):
    """Coloured outline over a thin white halo."""
    draw_geoms(ax,geoms,'#FFFFFF',lw=halo_lw,fill=0)
    draw_geoms(ax,geoms,color,lw=lw,fill=fill,dashed=dashed)

def scalebar(ax,bounds,length=20,compact=False):
    x0,y0=bounds[0]+.05*(bounds[2]-bounds[0]),bounds[1]+.06*(bounds[3]-bounds[1])
    ax.plot([x0,x0+length],[y0,y0],color='white',lw=2.0 if compact else 3.2,solid_capstyle='butt')
    ax.plot([x0,x0+length],[y0,y0],color='black',lw=1.0 if compact else 1.6,solid_capstyle='butt')
    ax.text(x0+length/2,y0+.025*(bounds[3]-bounds[1]),f'{length} m',ha='center',va='bottom',
            fontsize=5.2 if compact else 5.6,
            bbox={'facecolor':'white','edgecolor':'none','alpha':.8,'pad':.35 if compact else .4})

def status_panel(ax,frame,truth,matches,pixels,extent,bounds,reference=False,compact=False):
    setup_map(ax,pixels,extent,bounds)
    if reference:
        outline(ax,select(truth,bounds).geometry,'#333333',
                lw=.60 if compact else 1.3,halo_lw=1.05 if compact else 2.3)
    else:
        # Thin black reference outlines underneath every prediction panel.
        draw_geoms(ax,select(truth,bounds).geometry,'#000000',lw=.30 if compact else .45,fill=0)
        cut=select(frame,bounds)
        lw_p,halo_p=(.62,1.05) if compact else (1.3,2.3)
        lw_fn,halo_fn=(.56,.95) if compact else (1.3,2.3)
        fa=.08 if compact else .10
        outline(ax,cut.loc[cut.display_status.eq('FP')].geometry,FP,fill=fa,lw=lw_p,halo_lw=halo_p)
        outline(ax,cut.loc[cut.display_status.eq('TP')].geometry,TP,fill=fa,lw=lw_p,halo_lw=halo_p)
        missing=set(matches.loc[matches.object_status.eq('FN'),'gt_id'])
        outline(ax,select(truth.loc[truth.building_id.isin(missing)],bounds).geometry,FN,dashed=True,lw=lw_fn,halo_lw=halo_fn)

def select_windows(region,n=3,rescue=False):
    """Deterministic display-window selection from saved outputs only (no new matching).

    Candidate centres are GAMOF TP footprints. A window scores 2 per substantial fixed-pair
    gain, 1 per GAMOF TP, -1 per GAMOF FP and -3 per substantial loss; it must lie inside the
    evaluation ROI, contain at least four references and have <3% no-data pixels. Windows are
    taken greedily from distinct ownership tiles without overlap. Selection is illustrative.
    With rescue=True, centres are OSM identities that are FP in Raw OSM but TP after GAMOF;
    each scores +3, and identities turned from TP to FP score -3.
    """
    frames,truth,matches=load_region(region)
    side=WINDOW_SIDE[region]; half=side/2
    roi=gpd.read_file(FORMAL/f'inputs/{region}/evaluation_roi.gpkg').to_crs(truth.crs).union_all()
    owner=gpd.read_file(RESTRICTED/f'Dataset/regions/{region}/ownership.gpkg').to_crs(truth.crs)
    pairs=pd.read_csv(FORMAL/f'evaluation/{region}/guarded_overlap/T_auto/single_instance/fixed_prior_pairs.csv',dtype={'gt_id':str})
    ref_pt=truth.set_index('building_id').geometry.representative_point()
    gains=ref_pt.reindex(pairs.loc[pairs.iou_delta.ge(.05),'gt_id']).dropna()
    losses=ref_pt.reindex(pairs.loc[pairs.iou_delta.le(-.05),'gt_id']).dropna()
    g=frames['guarded_overlap']; g_points=g.geometry.representative_point()
    tp=g_points[g.display_status.eq('TP')]; fp=g_points[g.display_status.eq('FP')]
    def count(points,b):
        return int(((points.x>=b[0])&(points.x<=b[2])&(points.y>=b[1])&(points.y<=b[3])).sum())
    rescued=damaged=g_points.iloc[:0]
    if rescue:
        raw=frames['raw_osm'].set_index('display_id').display_status
        gst=g.set_index('display_id').display_status.reindex(raw.index)
        g_point_id=pd.Series(g_points.values,index=g.display_id.values)
        rescued=gpd.GeoSeries(g_point_id.reindex(raw.index[(raw=='FP')&(gst=='TP')]).dropna().values,crs=g.crs)
        damaged=gpd.GeoSeries(g_point_id.reindex(raw.index[(raw=='TP')&(gst=='FP')]).dropna().values,crs=g.crs)
    cands=[]
    for c in (rescued if rescue else tp):
        b=[round(c.x-half,1),round(c.y-half,1),round(c.x+half,1),round(c.y+half,1)]
        if not roi.contains(box(*b)):continue
        nref=count(ref_pt,b)
        if nref<4:continue
        score=2*count(gains,b)+count(tp,b)-count(fp,b)-3*count(losses,b)
        if rescue:score+=3*count(rescued,b)-3*count(damaged,b)
        cands.append((score,b,nref))
    cands.sort(key=lambda t:(-t[0],t[1][0],t[1][1]))
    chosen,tiles=[],set()
    for score,b,nref in cands:
        if len(chosen)==n:break
        if any(box(*b).intersects(box(*c['bounds'])) for c in chosen):continue
        centre=box(*b).centroid
        hit=owner.loc[owner.contains(centre),'tile_id']
        tile=str(hit.iloc[0]) if len(hit) else 'NA'
        if tile in tiles:continue
        pixels,_=ortho(region,truth.crs,b)
        rgb=pixels[...,:3]; nodata=float(((pixels[...,3]<=0)|(rgb.max(axis=2)<=1e-6)).mean())
        if nodata>=.03:continue
        tiles.add(tile)
        chosen.append({'bounds':b,'tile':tile,'score':score,'references':nref,
                       'gains':count(gains,b),'losses':count(losses,b),'tp':count(tp,b),'fp':count(fp,b),
                       'rescued':count(rescued,b),'damaged':count(damaged,b),'nodata':round(nodata,4)})
    return chosen

_WINDOWS={}
def windows(region,rescue=False):
    key=(region,rescue)
    if key not in _WINDOWS:
        _WINDOWS[key]=select_windows(region,rescue=rescue)
        for w in _WINDOWS[key]:print('WINDOW',region,'rescue' if rescue else 'default',w,flush=True)
    return _WINDOWS[key]

def qualitative(lang):
    configure(lang)
    for ri,region in enumerate(REGIONS):
        frames,truth,matches=load_region(region)
        fig,axes=plt.subplots(3,6,figsize=(7.18,4.05))
        # Brooklyn shows Raw OSM mismatches corrected to TP by GAMOF; the other regions keep the default rule.
        for row,case in enumerate(windows(region,rescue=(region=='Brooklyn'))):
            bounds=case['bounds'];pixels,extent=ortho(region,truth.crs,bounds);pixels=grey_background(pixels)
            for col,method in enumerate(['reference',*METHODS]):
                ax=axes[row,col]
                if method=='reference':
                    status_panel(ax,None,truth,None,pixels,extent,bounds,reference=True)
                else:status_panel(ax,frames[method],truth,matches[method],pixels,extent,bounds)
                if row==0:ax.set_title(('Reference' if lang=='en' else '参考') if method=='reference' else NAMES[lang][METHODS.index(method)],fontsize=7.5,pad=4)
                scalebar(ax,bounds)
                if col==0:
                    ax.text(.03,.97,f'({chr(97+row)})',transform=ax.transAxes,ha='left',va='top',fontsize=6.5,bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':.8})
        names=['TP','FP','FN (reference)'] if lang=='en' else ['真阳性 TP','假阳性 FP','漏检参考 FN']
        handles=[Line2D([],[],color=TP,lw=1.3),Line2D([],[],color=FP,lw=1.3),Line2D([],[],color=FN,lw=1.3,ls='--')]
        fig.legend(handles,names,loc='lower center',ncol=3,frameon=False,fontsize=7.3,bbox_to_anchor=(.52,.002))
        fig.subplots_adjust(left=.005,right=.995,top=.94,bottom=.095,hspace=.04,wspace=.025)
        save(fig,10+ri,lang)

def correction(lang):
    configure(lang)
    selected=[]
    for region,kind in [('Brooklyn','gain'),('Brooklyn','loss'),('DanDong','gain'),('GuangZhou','gain')]:
        pairs=pd.read_csv(FORMAL/f'evaluation/{region}/guarded_overlap/T_auto/single_instance/fixed_prior_pairs.csv')
        q=pairs.loc[pairs.iou_delta.ge(.05) if kind=='gain' else pairs.iou_delta.le(-.05)].sort_values(['iou_delta','osm_id'])
        # Illustrations only: the median saved signed material change, not an
        # optimisation or a configuration decision; include one adverse case.
        rec=q.iloc[len(q)//2]
        selected.append((region,kind,rec))
    fig,axes=plt.subplots(4,3,figsize=(6.35,7.45))
    for row,(region,kind,rec) in enumerate(selected):
        frames,truth,matches=load_region(region)
        raw=frames['raw_osm'].loc[frames['raw_osm'].display_id.eq(rec.osm_id)]
        final=frames['guarded_overlap'].loc[frames['guarded_overlap'].display_id.eq(rec.osm_id)]
        ref=truth.loc[truth.building_id.eq(rec.gt_id)]
        if len(raw)!=1 or len(final)!=1 or len(ref)!=1:raise ValueError('Fixed-pair illustration identity missing')
        coords=np.array([*raw.total_bounds,*final.total_bounds,*ref.total_bounds]).reshape(3,4)
        x0,y0=coords[:,:2].min(axis=0);x1,y1=coords[:,2:].max(axis=0)
        side=max(x1-x0,y1-y0)*1.45+6;cx=(x0+x1)/2;cy=(y0+y1)/2
        bounds=[cx-side/2,cy-side/2,cx+side/2,cy+side/2]
        pixels,extent=ortho(region,truth.crs,bounds)
        pixels=grey_background(pixels)
        for col,ax in enumerate(axes[row]):
            setup_map(ax,pixels,extent,bounds)
            draw_geoms(ax,ref.geometry,'#FFFFFF',lw=1.5,fill=0)
            draw_geoms(ax,ref.geometry,'#17944A',lw=.95,fill=0)
            if col in [0,2]:draw_geoms(ax,raw.geometry,'#D68120',lw=1,fill=.05,dashed=True)
            if col in [1,2]:draw_geoms(ax,final.geometry,'#0068B3',lw=1.05,fill=.05)
            if col<2:
                iou=rec.original_iou if col==0 else rec.final_identity_iou
                ax.text(.02,.02,f'IoU = {iou:.3f}',transform=ax.transAxes,fontsize=7,bbox={'facecolor':'white','alpha':.92,'edgecolor':'none','pad':1})
            if row==0:ax.set_title((['Raw OSM','GAMOF','Fixed-pair overlay'] if lang=='en' else ['Raw OSM','GAMOF','固定配对叠加'])[col],fontsize=9)
            if col==0:
                title=REGION_NAMES[lang][REGIONS.index(region)]
                ax.text(.02,.98,f'({chr(97+row)}) {title}',transform=ax.transAxes,va='top',fontsize=7,bbox={'facecolor':'white','alpha':.94,'edgecolor':'none','pad':1})
            if col==2:
                # Map coordinates are projected metres; scale each case independently.
                length=next(v for v in [20,10,5,2,1] if v<side*.35)
                scalebar(ax,bounds,length)
        if lang=='en':print(f'CORRECTION {region} {kind}: {rec.osm_id} -> {rec.gt_id}; {rec.original_iou:.12f} -> {rec.final_identity_iou:.12f}; median signed material-change example',flush=True)
    labels=['Reference','Raw OSM','GAMOF'] if lang=='en' else ['参考','Raw OSM','GAMOF']
    fig.legend([Line2D([],[],color=c,lw=1,ls='--' if j==1 else '-') for j,c in enumerate(['#17944A','#D68120','#0068B3'])],labels,ncol=3,loc='lower center',frameon=False,fontsize=8)
    fig.subplots_adjust(left=.005,right=.995,top=.955,bottom=.04,hspace=.045,wspace=.025)
    save(fig,6,lang)

def initialisation(lang):
    """Display saved native instances and immutable zero-overlap additions.

    Instance colours distinguish IDs only; they are not scores or TP classes.
    No probability map, raster mask, native inference or new mapping is used.
    Each row uses the first selected display window of its region (select_windows).
    """
    configure(lang)
    fig,axes=plt.subplots(3,3,figsize=(6.85,6.85))
    for ri,region in enumerate(REGIONS):
        frames,truth,matches=load_region(region)
        prior=gpd.read_file(FORMAL/f'inputs/{region}/prior.gpkg')
        native=gpd.read_file(FORMAL/f'inputs/{region}/common_native.gpkg')
        append=gpd.read_file(FORMAL/f'inputs/{region}/append.gpkg')
        prior_ids=set(prior.building_id.astype(str))
        additions=append.loc[~append.building_id.astype(str).isin(prior_ids)].copy()
        palette={value:INSTANCE_COLOURS[i%len(INSTANCE_COLOURS)] for i,value in enumerate(sorted(native.building_id.astype(str)))}
        case=windows(region)[0]
        bounds=case['bounds'];pixels,extent=ortho(region,truth.crs,bounds);pixels=grey_background(pixels)
        for col,ax in enumerate(axes[ri]):
            setup_map(ax,pixels,extent,bounds)
            if col==1:
                for _,rec in select(native,bounds).iterrows():
                    outline(ax,[rec.geometry],palette[str(rec.building_id)],fill=.18)
            elif col==2:
                outline(ax,select(prior,bounds).geometry,'#0072B2',fill=.08)
                outline(ax,select(additions,bounds).geometry,'#E69F00',fill=.14)
            if ri==0:
                ax.set_title((['Optical image','Ground-mapped SAM 3 instances','OSM prior + additions'] if lang=='en' else ['光学影像','地面映射 SAM 3 实例','Raw OSM + 零重叠新增'])[col],fontsize=8.5,pad=5)
            scalebar(ax,bounds)
            if col==0:
                ax.text(.02,.98,f'({chr(97+ri)}) {REGION_NAMES[lang][ri]}',transform=ax.transAxes,va='top',fontsize=7.5,bbox={'facecolor':'white','alpha':.94,'edgecolor':'none','pad':1})
    # Outline only the math run: its script A is a private-use glyph in SVG text.
    text_style = {'size': 8}
    addition = 'Zero-overlap additions' if lang == 'en' else '零重叠新增'
    symbol = TextArea(r'$\mathcal{A}_0$', textprops={
        **text_style, 'path_effects': [Normal()], 'gid': 'zero-overlap-symbol'})
    addition_label = HPacker(align='baseline', pad=0, sep=0, children=[
        TextArea(addition + ' (', textprops=text_style), symbol, TextArea(')', textprops=text_style)])
    entries = []
    for color, label in [('#0072B2', TextArea('Raw OSM', textprops=text_style)),
                         ('#E69F00', addition_label)]:
        swatch = DrawingArea(16, 6)
        swatch.add_artist(Rectangle((0, 0), 16, 6, edgecolor=color,
                                    facecolor=matplotlib.colors.to_rgba(color, .2)))
        entries.append(HPacker(align='baseline', pad=0, sep=6, children=[swatch, label]))
    legend = AnchoredOffsetbox(loc='lower center', prop=text_style, frameon=False,
                               bbox_to_anchor=(.5, .003), bbox_transform=fig.transFigure,
                               child=HPacker(align='baseline', pad=0, sep=16, children=entries))
    fig.add_artist(legend)
    fig.subplots_adjust(left=.005,right=.995,top=.955,bottom=.045,hspace=.025,wspace=.025)
    save(fig,7,lang)



CORE = ['no_consensus', 'no_overlap_alternative', 'no_contour_deformation', 'no_dsm_score']
POLICIES = ['native_boundary_descriptive', 'single_prior_evidence_descriptive']
ABLATION_NAMES = {
    'en': ['Without consensus', 'Without overlap replacement', 'Without contour refinement',
           'Without DSM score', 'SAM 3 boundary processing', 'Variant A'],
    'zh': ['移除邻域共识', '移除重叠替换', '移除轮廓细化', '移除 DSM 评分', 'SAM 3 边界处理', '变体 A'],
}


def main_svg(fig, stem):
    fig.savefig(ZH3_OUTPUT / (stem + '.svg'), format='svg', bbox_inches='tight', pad_inches=.045, dpi=300)
    plt.close(fig)


def check_table_values(cell, values):
    """Compare at each printed number's own precision, including tiny effects."""
    tokens = re.findall(r'[-+]?\d+\.\d+', cell)
    assert len(tokens) == len(values), (cell, values)
    for token, value in zip(tokens, values):
        digits = len(token.split('.')[1])
        assert float(token) == float(f'{value:.{digits}f}'), (cell, value)


def frame(ax, box=True):
    for side, spine in ax.spines.items():
        spine.set_visible(box or side in ('left', 'bottom'))
        spine.set_color('#262626')
        spine.set_linewidth(.65)
    ax.tick_params(labelsize=7.3, direction='out', length=2.8, width=.6, color='#262626')
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#DCDCDC', lw=.45, ls=':')


NAVY, BRICK = '#1B4F72', '#A93226'


def region_label(ax, lang, index, y, offset):
    ax.annotate(REGION_NAMES[lang][index], (0, y), xycoords=ax.get_yaxis_transform(),
                xytext=(-offset, 0), textcoords='offset points', ha='center', va='center',
                rotation=90, weight='bold', fontsize=8.3, annotation_clip=False)


def fit_value_labels(fig, axes):
    """Reserve just enough headroom for the labels at the plotted endpoints."""
    axes = list(axes)
    for _ in range(5):
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        for ax in axes:
            labels = [t for t in ax.texts if t.get_label() == 'endpoint']
            if labels:
                overflow = max(t.get_window_extent(renderer).x1 for t in labels) - ax.bbox.x1 + 3
                if overflow > 0:
                    left, right = ax.get_xlim()
                    ax.set_xlim(left, right + (right-left)*overflow/ax.bbox.width*1.5)


def endpoint(ax, x, y, label):
    ax.annotate(label, (x, y), xytext=(3.5, 0), textcoords='offset points',
                va='center', fontsize=6.7, label='endpoint',
                bbox=dict(facecolor='white', edgecolor='none', pad=.15))


def paired_plot(lang, ablation=False):
    configure(lang)
    en = lang == 'en'
    methods = CORE + POLICIES if ablation else METHODS[1:4]
    if ablation:
        labels = (['No consensus', 'No overlap repl.', 'No contour ref.', 'No DSM score',
                   'SAM 3 line-fit', 'Variant A'] if en else ABLATION_NAMES['zh'])
    else:
        labels = ['OSM+SAM 3', *NAMES[lang][2:4]]
    paired = pd.read_csv(FORMAL/'statistics_v1/paired_spatial_f1.csv').set_index(['region','comparator','metric'])
    if ablation and TABLE_CHECKS:
        table = PAPER_TABLES/'review_revision_20261007_v2/ablation_components_en.tex'
        rows = [line.rstrip(chr(92)).split(' & ') for line in table.read_text('utf8').splitlines()
                if line.startswith(('Brooklyn &','Dandong &','Guangzhou &'))]
        assert len(rows) == 21
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 4.45 if ablation else 2.78))
    fig.subplots_adjust(left=.17, right=.99, bottom=.06 if ablation else .11,
                        top=.84 if ablation else .80, wspace=.15)
    count = len(methods)
    for mi, (metric, ax) in enumerate(zip(METRICS, axes)):
        frame(ax)
        ax.axvline(0, ls='--', lw=.7, color='#444444')
        for ri, region in enumerate(REGIONS):
            start = ri*count
            if ri:
                ax.axhline(start-.5, color='#BBBBBB', lw=.5)
            if mi == 0:
                region_label(ax, lang, ri, start+(count-1)/2, 60 if ablation else 53)
            if ablation:
                ax.axhline(start+3.5, color='#BBBBBB', lw=.5, ls=':')
            full = SUMMARY.query('region==@region and method=="guarded_overlap"').iloc[0][metric]*100
            for ci, method in enumerate(methods):
                rec = paired.loc[region,method,metric]
                delta, low, high = rec[['delta_pp','ci_low_pp','ci_high_pp']]
                variant = SUMMARY.query('region==@region and method==@method').iloc[0][metric]*100
                assert np.isclose(full-variant, delta, atol=1e-8)
                assert (low <= delta <= high) if ri<2 else (pd.isna(low) and pd.isna(high))
                if ablation:
                    delta,low,high = -delta,-high,-low
                if ablation and TABLE_CHECKS:
                    check_table_values(rows[ri*7][mi+2],[full])
                    cell = rows[ri*7+1+ci]
                    assert cell[0]==REGION_NAMES['en'][ri] and cell[1].startswith(ABLATION_NAMES['en'][ci])
                    check_table_values(cell[mi+2], [delta,low,high] if ri<2 else [delta])
                y = start+ci
                color = BRICK if (ablation and ci>=4) or (not ablation and ri==2) else NAVY
                if ri<2:
                    ax.errorbar(delta,y,xerr=[[delta-low],[high-delta]],fmt='o',color=color,
                                lw=1.1,ms=3.8,capsize=2.2,capthick=.8)
                else:
                    ax.plot(delta,y,'D',ms=4.2,mec=color,mew=1,mfc='white')
                digits = 4 if ablation and method==POLICIES[0] and mi==0 else (3 if ablation and 0<abs(delta)<.005 else 2)
                endpoint(ax, high if ri<2 else delta, y, f'{delta:+.{digits}f}' if abs(delta)>1e-10 else '0.00')
        ax.set_ylim(3*count-.48,-.52)
        ax.set_yticks(range(3*count), labels*3 if mi==0 else ['']*(3*count))
        ax.tick_params(axis='y', length=0, pad=3)
        ax.set_title(METRIC_NAMES[lang][mi], fontsize=8.8)
    fit_value_labels(fig, axes)
    handles = [Line2D([],[],color=NAVY if not ablation else '#393939',marker='o',ms=4,lw=1),
               Line2D([],[],color=BRICK if not ablation else '#393939',marker='D',mfc='white',ms=4,ls='')]
    legend = (['Brooklyn & Dandong (95% spatial CI)', 'Guangzhou (point estimate)'] if en else
              ['Brooklyn、丹东（95% 空间区间）', '广州（点估计）'])
    if ablation:
        handles += [Line2D([],[],color=c,lw=1.6) for c in (NAVY,BRICK)]
        legend += ['Core ablations','Descriptive variants'] if en else ['核心消融','描述性变体']
    fig.legend(handles,legend,loc='upper center',bbox_to_anchor=(.58,.96),ncol=2,borderpad=0,
               frameon=False,fontsize=7.5,handlelength=1.6,columnspacing=1.5)
    main_svg(fig,'fig11_ablation_forest' if ablation else 'fig05_delta')


def exact_heatmap(lang):
    configure(lang)
    methods=list(RANK_METHODS)
    vals=np.column_stack([SUMMARY.query('region==@region').set_index('method').loc[methods,m]
                          for region in REGIONS for m in METRICS])*100
    ranks=np.array([1+(vals>row+1e-10).sum(axis=0) for row in vals])
    assert vals.shape==(16,9) and np.isfinite(vals).all()
    for col in range(9):
        assert np.array_equal(pd.Series(vals[:,col].round(8)).rank(ascending=False,method='min'),ranks[:,col])
    order=ranks.mean(axis=1).argsort(kind='stable')
    fig,ax=plt.subplots(figsize=(7.15,4.15))
    fig.subplots_adjust(left=.19,right=.96,top=.95,bottom=.07)
    cmap=matplotlib.colors.LinearSegmentedColormap.from_list('rank',
        ['#1F6E65','#449384','#7DB9A8','#C0E1D3','#F5FAF7'])
    im=ax.pcolormesh(np.arange(10)-.5,np.arange(17)-.5,ranks[order],cmap=cmap,
                     vmin=1,vmax=16,edgecolors='white',lw=.65)
    for x in (2.5,5.5):
        ax.axvline(x,color='white',lw=2)
    for i,idx in enumerate(order):
        gamof=methods[idx]=='guarded_overlap'
        for j,r in enumerate(ranks[idx]):
            ax.text(j,i,f'{vals[idx,j]:.1f}',ha='center',va='center',fontsize=7.0,
                    color='white' if r<=3 else '#171717',weight='bold' if r==1 or gamof else 'normal')
        if gamof:
            ax.add_patch(Rectangle((-.5,i-.5),9,1,fill=False,ec='#1A1A1A',lw=1.2,zorder=4,clip_on=False))
    ax.set_yticks(range(16),[f'{RANK_METHODS[methods[i]][lang=="zh"]} ({ranks[i].mean():.2f})' for i in order],fontsize=7.4)
    ax.get_yticklabels()[list(np.array(methods)[order]).index('guarded_overlap')].set_weight('bold')
    for j,r in enumerate(REGION_NAMES[lang]):
        ax.text(3*j+1,-1.0,r,ha='center',fontsize=8.6,weight='bold')
    ax.set_xticks(range(9),[a.split()[0] for a in METRIC_NAMES[lang]]*3,fontsize=7.3)
    ax.set_ylim(15.5,-.5)
    ax.tick_params(length=0,pad=4)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(.65)
        sp.set_color('#262626')
    ax.text(-.59,-1,'Method (mean rank)' if lang=='en' else '方法（平均名次）',ha='right',fontsize=8)
    cb=fig.colorbar(im,ax=ax,pad=.018,fraction=.022,aspect=36,ticks=[1,4,8,12,16])
    cb.ax.invert_yaxis()
    cb.set_label('Rank' if lang=='en' else '名次',fontsize=8)
    cb.ax.tick_params(labelsize=7.3,length=2.8,width=.6)
    main_svg(fig,'fig06_heatmap')


def boundary_errors(lang):
    configure(lang)
    data=pd.read_csv(FORMAL/'statistics_v1/geometry_metrics.csv').query('method=="guarded_overlap"')
    tables=PAPER_TABLES/'structure_revision_20261008'
    def table_rows(stem):
        return [line.rstrip('\\').split(' & ') for line in (tables/(stem+'_en.tex')).read_text('utf8').splitlines()
                if line.startswith(('Brooklyn &','Dandong &','Guangzhou &'))]
    fixed,joint=(table_rows('fixed_boundary'),table_rows('geometry_panel')) if TABLE_CHECKS else (None,None)
    fig,axes=plt.subplots(2,3,figsize=(7.15,4.35),gridspec_kw={'height_ratios':[3,6]})
    fig.subplots_adjust(left=.225,right=.992,top=.81,bottom=.09,wspace=.12,hspace=.75)
    for panel,comparators in enumerate([['raw_osm'],['sam3_native','rsbuilding']]):
        for mi,metric in enumerate(['directed_boundary_rmse_m','ahd_sum_m','polis_m']):
            ax=axes[panel,mi];labels=[]
            frame(ax)
            for ri,region in enumerate(REGIONS):
                for ci,comp in enumerate(comparators):
                    y=len(labels);sub=data.query('region==@region and comparator==@comp and metric==@metric').set_index('endpoint')
                    base=sub.loc[comp,'value'];final=sub.loc['guarded_overlap','value'];n=int(sub.loc[comp,'denominator'])
                    r=REGION_NAMES[lang][ri];name=RANK_METHODS[comp][0]
                    if not TABLE_CHECKS:
                        pass
                    elif panel:
                        for k,value in enumerate([final,base]):
                            cells=joint[y*2+k]
                            assert cells[:4]==[REGION_NAMES['en'][ri],name,str(n),[ 'GAMOF',name][k]]
                            check_table_values(cells[4+mi],[value])
                    else:
                        assert fixed[y][:2]==[REGION_NAMES['en'][ri],str(n)]
                        check_table_values(fixed[y][2+mi],[base,final])
                    labels.append((f'{r} ' if ci==0 else '')+f'vs. {name} ({n})' if panel else f'{r} ({n})')
                    color = NAVY if final<base else BRICK
                    ax.plot([base,final],[y,y],color=color,lw=1.5,solid_capstyle='butt')
                    marker = {'raw_osm':'o','sam3_native':'s','rsbuilding':'^'}[comp]
                    fill = {'raw_osm':'white','sam3_native':'#616A6B','rsbuilding':'#7F8C8D'}[comp]
                    ax.plot(base,y,marker,mfc=fill,mec='#4D5656',ms=4.2,mew=.8)
                    ax.plot(final,y,'o',ms=4.3,color=NAVY)
                    digits = 3 if panel else 2
                    endpoint(ax,max(base,final),y,f'{base:.{digits}f}→{final:.{digits}f}')
            if panel:
                for y in [1.5,3.5]:
                    ax.axhline(y,color='#CCCCCC',lw=.5)
            ax.set_yticks(range(len(labels)),labels if mi==0 else ['']*len(labels))
            ax.set_ylim(len(labels)-.45,-.55)
            ax.tick_params(axis='y',length=0,pad=3)
            ax.set_title(['RMSE (m)','AHD (m)','PoLiS (m)'][mi],fontsize=8.7)
    fit_value_labels(fig,axes.flat)
    titles = (['(a) Fixed pre-update matched pairs (N)','(b) Jointly detected reference buildings (N)']
              if lang=='en' else ['(a) 更新前固定匹配对（N）','(b) 共同检出的参考建筑（N）'])
    for row,title in enumerate(titles):
        pos=axes[row,0].get_position()
        fig.text(.03,pos.y1+.079,title,fontsize=8.7,weight='bold')
    handles=[Line2D([],[],ls='',marker=m,mfc=c,mec=edge,ms=4.3)
             for m,c,edge in [('o','white','#4D5656'),('s','#616A6B','#4D5656'),
                              ('^','#7F8C8D','#4D5656'),('o',NAVY,NAVY)]]
    handles += [Line2D([],[],color=c,lw=1.5) for c in (NAVY,BRICK)]
    names = ['Raw OSM','SAM 3','RSBuilding','GAMOF'] + (
        ['GAMOF lower','Comparator lower'] if lang=='en' else ['GAMOF 误差更低','对照误差更低'])
    fig.legend(handles,names,loc='upper center',ncol=6,frameon=False,fontsize=7.3,columnspacing=1.35)
    main_svg(fig,'fig08_boundary_errors')


# Verified per-row callout boxes (normalised [x0, y0, x1, y1] in window coordinates)
# spotlighting the clearest GAMOF geometric correction or missing-building completion.
QUAL_FOCUS = {
    ('Brooklyn', 0):  (0.33, 0.30, 0.98, 0.67),  # rescued centre FP->TP + right-hand +0.22/+0.17 alignment
    ('Brooklyn', 1):  (0.43, 0.27, 0.87, 0.63),  # GAMOF-only rescued centre building + right-hand +0.18/+0.27
    ('Brooklyn', 2):  (0.39, 0.39, 0.95, 0.89),  # rescued centre building + large L-block (+0.12 vs SAM3 FN / He drop)
    ('DanDong', 0):   (0.04, 0.38, 0.68, 0.80),  # 7-building unmapped completion cluster (FN in Raw OSM & He)
    ('DanDong', 1):   (0.29, 0.39, 0.96, 0.75),  # crisp completion of two long unmapped blocks (IoU 0.87 & 0.71)
    ('DanDong', 2):   (0.09, 0.37, 0.75, 0.89),  # clean completion of two main complexes (IoU 0.67 & 0.75, zero FP)
    ('GuangZhou', 0): (0.28, 0.01, 0.93, 0.34),  # +0.11 alignment (0.89) + two buildings preserved vs SAM3/He failure
    ('GuangZhou', 1): (0.37, 0.43, 0.98, 0.95),  # rescued top FP->TP + two middle-right +0.09 alignments
    ('GuangZhou', 2): (0.30, 0.43, 0.80, 0.89),  # joint +0.24 alignment (0.56->0.81) + unmapped completion (0.70)
}
FOCUS_COLOR = '#C0392B'


def draw_focus_box(ax, bounds, norm_box):
    rx0, ry0, rx1, ry1 = norm_box
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    bx, by, bw, bh = x0 + rx0 * w, y0 + ry0 * h, (rx1 - rx0) * w, (ry1 - ry0) * h
    ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec='#FFFFFF', lw=1.5, alpha=.85, zorder=9))
    ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec=FOCUS_COLOR, lw=.88, ls=(0, (3.0, 1.6)), zorder=10))


def qualitative_master(lang):
    """Render the nine original study windows tightly at full text width (1:1 metric scale)."""
    configure(lang)
    # Match axes slot aspect ratio (1.20:1) exactly so all 6 columns sit edge-to-edge across \textwidth.
    aspect_x = 1.20
    fig = plt.figure(figsize=(7.05, 9.19))
    left, right, bottom, top = .034, .997, .038, .980
    grid = fig.add_gridspec(11, 6, left=left, right=right, bottom=bottom, top=top,
                            height_ratios=[1, 1, 1, .09, 1, 1, 1, .09, 1, 1, 1],
                            hspace=.015, wspace=.015)
    for ri,region in enumerate(REGIONS):
        frames,truth,matches=load_region(region)
        cases=windows(region,rescue=region=='Brooklyn')
        assert len(cases)==3
        first = None
        for wi,case in enumerate(cases):
            orig_bounds=case['bounds']
            w0=orig_bounds[2]-orig_bounds[0]
            pad_x=0.5*(aspect_x-1.0)*w0
            bounds=[round(orig_bounds[0]-pad_x,1),orig_bounds[1],
                    round(orig_bounds[2]+pad_x,1),orig_bounds[3]]
            pixels,extent=ortho(region,truth.crs,bounds)
            pixels=grey_background(pixels)
            focus=QUAL_FOCUS[(region, wi)]
            for ci,method in enumerate(['reference',*METHODS]):
                ax=fig.add_subplot(grid[4*ri+wi,ci])
                if not ci:
                    status_panel(ax,None,truth,None,pixels,extent,bounds,reference=True,compact=True)
                    ax.text(.028,.965,f'({chr(97+ri)}{wi+1})',transform=ax.transAxes,va='top',
                            fontsize=6.5,bbox=dict(facecolor='white',edgecolor='none',pad=.9),zorder=12)
                    if wi==0:
                        first=ax
                    elif wi==2:
                        upper,lower=first.get_position(),ax.get_position()
                        x=lower.x0-.007
                        fig.add_artist(Line2D([x,x],[lower.y0,upper.y1],transform=fig.transFigure,
                                              lw=.55,color='#444444'))
                        fig.text(x-.014,(upper.y1+lower.y0)/2,REGION_NAMES[lang][ri],rotation=90,
                                 ha='center',va='center',fontsize=8.3,weight='bold')
                    scalebar(ax,bounds,compact=True)
                else:
                    status_panel(ax,frames[method],truth,matches[method],pixels,extent,bounds,compact=True)
                draw_focus_box(ax, orig_bounds, focus)
                if ri==wi==0:
                    title=(('Reference' if lang=='en' else '参考') if ci==0 else NAMES[lang][ci-1])
                    ax.set_title(title,fontsize=8.0,pad=3)
    handles=[Line2D([],[],color=TP,lw=1.0,ls='-'),
             Line2D([],[],color=FP,lw=1.0,ls='-'),
             Line2D([],[],color=FN,lw=1.0,ls='--'),
             Line2D([],[],color=FOCUS_COLOR,lw=1.0,ls=(0,(3.0,1.6)))]
    names=(['TP','FP','FN (reference)','Focus region'] if lang=='en'
           else ['真阳性 TP','假阳性 FP','漏检参考 FN','重点对比区'])
    fig.legend(handles,names,loc='lower center',bbox_to_anchor=(.515,.006),ncol=4,
               frameon=False,fontsize=7.3,columnspacing=1.45)
    main_svg(fig,'fig10_qualitative_multi')


def correction_compact(lang):
    """Render the two Brooklyn fixed-pair cases (gain & loss) as one compact full-width 1x6 strip."""
    configure(lang)
    region = 'Brooklyn'
    frames, truth, _ = load_region(region)
    pairs = pd.read_csv(FORMAL/f'evaluation/{region}/guarded_overlap/T_auto/single_instance/fixed_prior_pairs.csv')
    cases = []
    for kind in ('gain', 'loss'):
        q = pairs.loc[pairs.iou_delta.ge(.05) if kind == 'gain' else pairs.iou_delta.le(-.05)].sort_values(['iou_delta', 'osm_id'])
        cases.append((kind, q.iloc[len(q)//2]))
    fig = plt.figure(figsize=(7.15, 1.82))
    grid = fig.add_gridspec(1, 7, left=.005, right=.995, top=.76, bottom=.12,
                            width_ratios=[1, 1, 1, .13, 1, 1, 1], wspace=.024)
    col_titles = (['Raw OSM', 'GAMOF', 'Overlay'] if lang == 'en'
                  else ['Raw OSM', 'GAMOF', '固定配对叠加'])
    group_titles = (['(a) Brooklyn — substantial gain', '(b) Brooklyn — substantial loss'] if lang == 'en'
                    else ['(a) Brooklyn（实质改善中位例）', '(b) Brooklyn（实质退化中位例）'])
    for gi, (kind, rec) in enumerate(cases):
        raw = frames['raw_osm'].loc[frames['raw_osm'].display_id.eq(rec.osm_id)]
        final = frames['guarded_overlap'].loc[frames['guarded_overlap'].display_id.eq(rec.osm_id)]
        ref = truth.loc[truth.building_id.eq(rec.gt_id)]
        if len(raw) != 1 or len(final) != 1 or len(ref) != 1:
            raise ValueError('Fixed-pair illustration identity missing')
        coords = np.array([*raw.total_bounds, *final.total_bounds, *ref.total_bounds]).reshape(3, 4)
        x0, y0 = coords[:, :2].min(axis=0)
        x1, y1 = coords[:, 2:].max(axis=0)
        side = max(x1 - x0, y1 - y0) * 1.45 + 6
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bounds = [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]
        pixels, extent = ortho(region, truth.crs, bounds)
        pixels = grey_background(pixels)
        group_axes = []
        for col in range(3):
            ax = fig.add_subplot(grid[0, gi * 4 + col])
            group_axes.append(ax)
            setup_map(ax, pixels, extent, bounds)
            draw_geoms(ax, ref.geometry, '#FFFFFF', lw=1.25, fill=0)
            draw_geoms(ax, ref.geometry, '#17944A', lw=.80, fill=0)
            if col in (0, 2):
                draw_geoms(ax, raw.geometry, '#D68120', lw=.85, fill=.05, dashed=True)
            if col in (1, 2):
                draw_geoms(ax, final.geometry, '#0068B3', lw=.90, fill=.05)
            if col < 2:
                iou = rec.original_iou if col == 0 else rec.final_identity_iou
                ax.text(.03, .03, f'IoU = {iou:.3f}', transform=ax.transAxes, fontsize=6.6,
                        bbox={'facecolor': 'white', 'alpha': .92, 'edgecolor': 'none', 'pad': .9})
            else:
                length = next(v for v in [20, 10, 5, 2, 1] if v < side * .35)
                scalebar(ax, bounds, length, compact=True)
            ax.set_title(col_titles[col], fontsize=7.6, pad=3)
        p0, p2 = group_axes[0].get_position(), group_axes[2].get_position()
        y_rule = p0.y1 + .105
        fig.add_artist(Line2D([p0.x0, p2.x1], [y_rule, y_rule], transform=fig.transFigure,
                              lw=.55, color='#444444'))
        fig.text((p0.x0 + p2.x1) / 2, y_rule + .022, group_titles[gi],
                 ha='center', va='bottom', fontsize=8.1, weight='bold')
    labels = ['Reference', 'Raw OSM', 'GAMOF'] if lang == 'en' else ['参考', 'Raw OSM', 'GAMOF']
    handles = [Line2D([], [], color=c, lw=1.0, ls='--' if j == 1 else '-')
               for j, c in enumerate(['#17944A', '#D68120', '#0068B3'])]
    fig.legend(handles, labels, ncol=3, loc='lower center', bbox_to_anchor=(.5, .005),
               frameon=False, fontsize=7.4, columnspacing=1.6)
    main_svg(fig, 'fig07_correction_compact')


def published_panels(lang, compact=False):
    """Reuse the locked plate rows, including their original imagery and vector overlays."""
    if not compact:
        return qualitative_master(lang)
    return correction_compact(lang)


def main(parts=None):
    global ZH3_OUTPUT, ZH3_FORMAT
    langs = ['en', 'zh']
    if parts and ('--zh3' in parts or '--zh3-svg' in parts):
        ZH3_FORMAT = 'svg' if '--zh3-svg' in parts else 'pdf'
        if ZH3_FORMAT == 'svg':
            plt.rcParams['svg.fonttype'] = 'none'
        parts=[p for p in parts if p not in ('--zh3','--zh3-svg')]
        ZH3_OUTPUT=_CLI.output or PAPER/'figures/ZH3'
        ZH3_OUTPUT.mkdir(parents=True,exist_ok=True)
        REGION_NAMES['zh'][0]='Brooklyn'
        NAMES['zh'][0]='Raw OSM'
        RANK_METHODS['raw_osm']=('Raw OSM','Raw OSM')
        RANK_METHODS['cbrnet']=('CBR-Net','CBR-Net')
        langs = ['zh']
    elif parts and ('--en' in parts or '--en-svg' in parts):
        ZH3_FORMAT = 'svg' if '--en-svg' in parts else 'pdf'
        if ZH3_FORMAT == 'svg':
            plt.rcParams['svg.fonttype'] = 'none'
        parts=[p for p in parts if p not in ('--en','--en-svg')]
        ZH3_OUTPUT=_CLI.output or PAPER/'figures/EN'
        ZH3_OUTPUT.mkdir(parents=True,exist_ok=True)
        RANK_METHODS['raw_osm']=('Raw OSM','Raw OSM')
        RANK_METHODS['cbrnet']=('CBR-Net','CBR-Net')
        langs = ['en']
    # Optional figure subset, e.g. `python build_qualitative_figures_20261006.py qualitative initialisation`.
    builders={'regional_f1':regional_f1,'rank_heatmap':rank_heatmap,'population':population,'correction':correction,
              'qualitative':qualitative,'initialisation':initialisation}
    main_builders = {'delta':paired_plot, 'heatmap':exact_heatmap,
                     'correction_compact':lambda lang: published_panels(lang,compact=True),
                     'boundary_errors':boundary_errors, 'cohorts':lambda lang: population(lang,compact=True),
                     'qualitative_multi':qualitative_master, 'ablation_forest':lambda lang:paired_plot(lang,ablation=True)}
    if ZH3_FORMAT=='svg':
        builders.update(main_builders)
        parts=parts or list(main_builders)
    if not TABLE_CHECKS:
        print('NOTE: manuscript tables not found; printed-value cross-checks are skipped.', flush=True)
    for lang in langs:
        for name in (parts or builders):
            if name in RESTRICTED_FIGURES and not restricted_available():
                print(f'SKIPPED {name}: requires licence-restricted orthophotos and reference annotations '
                      '(not redistributable; see README).', flush=True)
                continue
            builders[name](lang)

if __name__=='__main__':
    main(_PARTS or None)
