"""Evaluate predicted footprints against reference footprints over a common extent (optional roof-height error)."""

import argparse

# 导入 JSON 模块，用于读取运行记录和写出指标结果
import json

# 导入系统模块，用于加入项目根目录到导入路径
import sys

# 导入路径对象，用于跨平台处理输入输出路径
from pathlib import Path

# 将项目根目录加入模块搜索路径
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# 导入 GeoPandas，用于读取建筑矢量数据
# 导入警告模块，以过滤已知的兼容性提示
import warnings

import geopandas as gpd

from Code.evaluation import evaluate, write_evaluation

# 导入面积指标和完整建筑评价函数
from Code.metrics import area_metrics

# 忽略 GeoSeries.notna 产生的无关用户警告
warnings.filterwarnings('ignore', 'GeoSeries.notna', UserWarning)


def main(argv=None):
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description=__doc__)
    # 声明预测建筑面输入文件
    parser.add_argument(
        "--prediction",
        required=True,
        help="Predicted building polygons, e.g. buildings.gpkg inside a run directory",
    )
    # 声明真值建筑面输入文件
    parser.add_argument(
        "--truth", required=True, help="Reference building polygons over the same ROI, with an explicit CRS"
    )
    # 声明可选的有效评价范围文件
    parser.add_argument("--coverage", help="Valid evaluation extent polygons; area outside is not scored")
    # 声明评价所使用的米制投影 CRS
    parser.add_argument("--crs", help="Metric projected CRS for evaluation; geographic CRSs must be reprojected explicitly")
    # 声明高度误差匹配使用的建筑 ID 字段
    parser.add_argument("--id-field", help="Building ID field used to match roof-height errors")
    # 声明预测数据中的屋顶高度字段
    parser.add_argument("--prediction-height-field", help="Predicted roof-height field, e.g. roof_z")
    # 声明真值数据中的屋顶高度字段
    parser.add_argument("--truth-height-field", help="Reference roof-height field, e.g. Elevation")
    # 声明可选的统一实验配置文件
    parser.add_argument('--config', help='Optional unified experiment YAML')
    # 声明可选的匹配 IoU 阈值覆盖参数
    parser.add_argument('--matching-iou', type=float)
    # 声明评价结果输出目录
    parser.add_argument('--output', help='Evaluation output directory')
    # 解析命令行参数
    args = parser.parse_args(argv)
    # 外部预测可无运行记录；本项目产物则必须来自成功运行
    # 根据预测文件位置推断运行记录文件路径
    record_path = Path(args.prediction).with_name("run.json")
    # 拒绝对失败或未完成实验的部分输出进行评价
    if (
        record_path.exists()
        and json.loads(record_path.read_text(encoding="utf8"))["status"] != "success"
    ):
        raise ValueError(
            "Refusing to evaluate partial output from a failed or unfinished experiment"
        )
    # 读取预测建筑矢量数据
    pred = gpd.read_file(args.prediction)
    # 读取真值建筑矢量数据
    truth = gpd.read_file(args.truth)
    # 按需读取评价覆盖范围
    coverage = gpd.read_file(args.coverage) if args.coverage else None
    # 初始化统一实验配置
    configuration = {}
    # 显式提供配置文件时加载该配置
    if args.config:
        # 延迟导入配置加载函数
        from Code.pipeline import load_config
        # 读取统一实验配置
        configuration = load_config(args.config)
    elif record_path.exists():
        # 从已有运行记录中读取保存的配置
        saved = json.loads(record_path.read_text(encoding='utf8')).get('config', {})
        # 只有期刊实验配置才参与冻结协议校验
        if 'experiment' in saved:
            configuration = saved
    # 命令行未显式传入范围时，复用实验配置中的覆盖文件。
    if configuration and coverage is None:
        coverage_path = configuration.get('experiment', {}).get('coverage')
        if coverage_path:
            coverage = gpd.read_file(coverage_path)
    # 读取配置中的评价参数
    evaluation = dict(configuration.get('evaluation', {}))
    # 若命令行显式给出 IoU，则覆盖默认评价参数
    if args.matching_iou is not None:
        # 冻结划分不允许改变匹配阈值
        if configuration.get('experiment', {}).get('split') in ('test','robustness') and args.matching_iou != evaluation.get('matching_iou',0.5):
            raise ValueError('Cannot override frozen matching threshold')
        # 保存命令行指定的匹配阈值
        evaluation['matching_iou'] = args.matching_iou
    # 没有建筑 ID 时关闭预测 ID 字段匹配，使用几何匹配逻辑
    if 'building_id' not in pred and 'prediction_id_field' not in evaluation:
        evaluation['prediction_id_field'] = None
    # 提取实验元数据，用于写入评价结果
    meta = configuration.get('experiment', {})
    # 执行建筑面、目标匹配和几何指标评价
    metrics, instances = evaluate(pred, truth, crs=args.crs or configuration.get('crs') or pred.crs,
        coverage=coverage, config=evaluation, experiment_id=meta.get('experiment_id',''),
        region=meta.get('region',''))
    # 计算可选的屋顶高程误差指标
    height_metrics = area_metrics(
        pred,
        truth,
        crs=args.crs or configuration.get('crs') or pred.crs,
        coverage=coverage,
        prediction_height_field=args.prediction_height_field,
        truth_height_field=args.truth_height_field,
        id_field=args.id_field,
    )
    # 将高度相关指标合并到主评价结果中
    metrics.update({k:v for k,v in height_metrics.items() if k.startswith('height_')})
    # 写出标准评价结果和逐实例结果
    write_evaluation(args.output or Path(args.prediction).parent, metrics, instances)
    # 允许重新评估并覆盖同一预测目录中的旧指标
    # 允许重新评价并覆盖预测目录中的旧指标文件
    with (Path(args.output or Path(args.prediction).parent) / "metrics.json").open(
        "w", encoding="utf8"
    ) as stream:
        # 以 JSON 格式写出完整指标，并禁止 NaN 破坏标准格式
        json.dump(metrics, stream, ensure_ascii=False, indent=2, allow_nan=False)
    # 在控制台输出完整指标，方便脚本调用方获取结果
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
