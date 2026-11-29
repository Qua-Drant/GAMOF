"""GAMOF command-line entry point. Use `python run.py evaluate --help` to re-evaluate saved predictions."""

import argparse
import sys
from pathlib import Path

# 将项目根目录加入模块搜索路径，确保可以导入 Code 包
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "evaluate":
        from Code.evaluate import main as evaluate_main
        return evaluate_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Execution YAML/JSON configuration (the SAM 3 paper protocol is run through Code.experiments.sam3_backbone; see README)")
    parser.add_argument("--output", help="New, versioned output directory for results and run.json")
    parser.add_argument("--tile", help="Dataset tile ID; required for multi-tile experiment configurations")
    parser.add_argument("--check-config", action="store_true", help="Only validate the configuration, tile inputs and region binding; run nothing and write nothing")
    args = parser.parse_args(argv)
    from Code.pipeline import load_config, run
    config = load_config(args.config)
    if args.check_config:
        import json

        from Code.experiment import dataset_tile
        resolved, metadata = dataset_tile(config, args.tile)
        model = resolved['inputs'].get('model')
        if model and not Path(model).is_file():
            raise FileNotFoundError(model)
        print(json.dumps({'status': 'configuration_ready', 'region': metadata['region'],
                          'tile_id': metadata['tile_id'], 'crs': resolved['crs'],
                          'backbone': resolved['dl'].get('backbone', 'rsbuilding_onnx'),
                          'inputs': resolved['inputs']}, ensure_ascii=False, indent=2))
        return resolved
    if not args.output:
        parser.error('--output is required for execution')
    
    # 含有 experiment 配置时，转交实验调度入口
    if 'experiment' in config:
        from Code.journal import execute
        return execute(config, args.output, tile_id=args.tile)
    else:
        if args.tile:
            parser.error("--tile requires an 'experiment' section in the configuration")
        return run(config, args.output)


if __name__ == "__main__":
    main()
