"""Aggregate per-tile GAMOF runs by experiment and split: regional mean metrics and pooled-confusion overall metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def aggregate(directories,output):
    # 初始化区域指标、实例指标和已处理区域身份集合
    records=[]; instances=[]; region_tables=[]; stage_tables=[]; source_tables=[]; state_rows=[]; identities=set()
    # 逐个读取实验运行目录
    for directory in directories:
        # 将字符串目录转换为路径对象
        directory=Path(directory)
        # 读取运行状态记录
        run=json.loads((directory/'run.json').read_text(encoding='utf8'))
        # 聚合时拒绝失败或未完成的运行结果
        if run['status']!='success': raise ValueError('Cannot aggregate failed runs')
        # 读取当前区域的指标结果
        r=json.loads((directory/'metrics.json').read_text(encoding='utf8'))
        # 使用实验、区域、切片和数据划分组成唯一身份，允许同一区域包含多个瓦片。
        key=(r['experiment_id'],r['region'],r.get('split','development'),r.get('tile_id','scene'))
        # 重复切片会导致聚合结果被重复计数
        if key in identities: raise ValueError('Repeated tile in aggregate; combine blocks before aggregation')
        # 登记当前切片并保存其指标记录
        identities.add(key); records.append(r)
        region_tables.append(pd.read_csv(directory/'region_metrics.csv'))
        for filename, collection in (('stage_metrics.csv', stage_tables), ('source_metrics.csv', source_tables)):
            path = directory/filename
            if path.is_file():
                collection.append(pd.read_csv(path))
        state_path = directory/'processing_state_counts.json'
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding='utf8'))
            for category, values in state.items():
                if isinstance(values, dict):
                    for status, count in values.items():
                        state_rows.append({
                            'experiment_id': r['experiment_id'], 'region': r['region'],
                            'tile_id': r.get('tile_id', 'scene'), 'category': category,
                            'status': status, 'count': int(count)
                        })
        # 读取当前区域的逐实例指标表
        instances.append(pd.read_csv(directory/'instance_metrics.csv'))
    # 初始化跨区域汇总结果列表
    rows=[]
    # 按实验和数据划分对区域指标进行分组
    for (experiment,split),group in pd.DataFrame(records).groupby(['experiment_id','split']):
        # 将每组的评价配置序列化，便于检查协议是否完全一致
        configurations=[json.dumps(v,sort_keys=True) for v in group.evaluation]
        # 不允许混合不同评价协议的结果
        if len(set(configurations))>1: raise ValueError('Cannot aggregate differing evaluation protocols')
        # 初始化当前实验和划分的汇总记录
        row={'experiment_id': experiment,'split': split,'n_regions': len(group)}
        # 计算常用指标的宏平均及有效区域数量
        for k in ['area_precision','area_recall','area_f1','global_iou','object_precision','object_recall','object_f1']:
            # 将指标转换为数值，无法转换的值记为缺失
            values=pd.to_numeric(group[k],errors='coerce')
            # 记录有效值的均值和数量
            row['macro_'+k]=float(values.mean()) if values.notna().any() else None
            row['macro_'+k+'_n_regions']=int(values.notna().sum())
        # 汇总面积和目标级别的混淆统计量
        for k in ('tp_area','fp_area','fn_area','n_matched','n_fp','n_fn'): row[k]=float(group[k].sum())
        # 定义分母为零时返回空值的安全除法函数
        ratio=lambda x,y: x/y if y else None
        # 分别计算面积级和目标级的微平均精确率、召回率和 F1
        for prefix,tp,fp,fn in [('area',row['tp_area'],row['fp_area'],row['fn_area']),('object',row['n_matched'],row['n_fp'],row['n_fn'])]:
            row['micro_'+prefix+'_precision']=ratio(tp,tp+fp)
            row['micro_'+prefix+'_recall']=ratio(tp,tp+fn)
            row['micro_'+prefix+'_f1']=ratio(2*tp,2*tp+fp+fn)
        # 计算所有区域合并后的面积级 IoU
        row['micro_global_iou']=ratio(row['tp_area'],row['tp_area']+row['fp_area']+row['fn_area'])
        # 汇总几何匹配指标的宏平均
        for name in ('match_iou','boundary_rmse','ahd','polis','centroid_distance','orientation_error_deg'):
            # 只保留存在均值的区域指标
            means=[g[name]['mean'] for g in group.geometry if g[name]['mean'] is not None]
            # 记录几何指标宏平均，若无有效值则记录空值
            row['macro_'+name]=float(np.mean(means)) if means else None
        # 汇总匹配建筑的屋顶支持高程误差；缺失高程不进入分母。
        height_records = [v for v in group.get('height', []) if isinstance(v, dict)]
        row['n_height'] = int(sum(v.get('n', 0) or 0 for v in height_records))
        for name in ('mae', 'rmse', 'bias', 'p95_abs'):
            values = [v[name] for v in height_records if v.get(name) is not None]
            row['macro_height_' + name] = float(np.mean(values)) if values else None
        # 保存当前分组的汇总记录
        rows.append(row)
    # 将输出路径转换为路径对象并创建新目录
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    # 写出跨区域指标表
    pd.DataFrame(rows).to_csv(output/'cross_region_metrics.csv',index=False)
    # 合并并写出所有区域的逐实例指标表
    pd.concat(instances,ignore_index=True).to_csv(output/'paired_instance_pool.csv',index=False)
    pd.concat(region_tables,ignore_index=True).to_csv(output/'region_metrics_pool.csv',index=False)
    if stage_tables:
        pd.concat(stage_tables,ignore_index=True).to_csv(output/'stage_metrics_pool.csv',index=False)
    if source_tables:
        pd.concat(source_tables,ignore_index=True).to_csv(output/'source_metrics_pool.csv',index=False)
    if state_rows:
        pd.DataFrame(state_rows).to_csv(output/'processing_state_pool.csv',index=False)
    # 返回汇总结果，供调用方继续处理
    return pd.DataFrame(rows)


if __name__=='__main__':
    # 创建命令行参数解析器并声明输入运行目录列表
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--runs',nargs='+',required=True,help='Completed run directories to aggregate');p.add_argument('--output',required=True,help='New output directory for the aggregate tables')
    # 解析命令行参数并执行跨区域聚合
    args=p.parse_args(); aggregate(args.runs,args.output)
