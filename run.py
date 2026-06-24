import argparse
import importlib
import inspect
import os
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CALL_CWD = Path.cwd().resolve()


@dataclass(frozen=True)
class Task:
    branch: str
    module: str
    function: str


TASKS = {
    'los-train': Task('NN_LOS', 'TrainModel_LOS_Block', 'train_rssnet_dense_block'),
    'los-perf': Task('NN_LOS', 'Perf_Los_Block', 'perf_los_block'),
    'ref-train': Task('NN_REF', 'TrainModel_FV_Block_Plus', 'train_refnet_dense_block_plus'),
    'ref-perf': Task('NN_REF', 'Perf_FV_Block', 'pref_block'),
    'scatter-train': Task('NN_SCATTER', 'TrainModel_Scatter_FV_Block', 'train_scatter_from_fv'),
    'scatter-perf': Task('NN_SCATTER', 'Perf_Scatter_FV_Block', 'perf_scatter_fv_block'),
}


PATH_KEYS = {
    'data_path',
    'los_data_path',
    'pretrain_path',
    'height_pretrain_path',
    'block_checkpoint_path',
    'scatter_pretrain_path',
    'scatter_checkpoint_path',
    'train_result_mat',
    'test_result_mat',
    'export_dir',
    'output_dir',
    'save_prefix',
    'scatter_save_prefix',
}


BRANCH_MODULES = {
    'ModelConv',
    'DealDataSet',
    'DealDataSet_Scatter',
    'TrainModel_LOS_Block',
    'Perf_Los_Block',
    'TrainModel_FV_Block',
    'TrainModel_FV_Block_Plus',
    'Perf_FV_Block',
    'TrainModel_Scatter_FV_Block',
    'Perf_Scatter_FV_Block',
}


def _optional_float(value):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {'none', 'null', 'nan'}:
        return None
    return float(value)


def _resolve_user_path(value):
    if value is None or not isinstance(value, str) or value == '':
        return value
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((CALL_CWD / path).resolve())


def _clean_kwargs(args, func):
    signature = inspect.signature(func)
    kwargs = {}
    for key, value in vars(args).items():
        if key in {'command'} or value is None or key not in signature.parameters:
            continue
        if key in PATH_KEYS:
            value = _resolve_user_path(value)
        if isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return kwargs


def _clear_branch_modules():
    for module_name in BRANCH_MODULES:
        sys.modules.pop(module_name, None)


def _run_task(command, args):
    task = TASKS[command]
    branch_dir = ROOT / task.branch
    if not branch_dir.is_dir():
        raise FileNotFoundError(f'Cannot find branch directory: {branch_dir}')

    old_cwd = Path.cwd()
    old_sys_path = list(sys.path)
    try:
        _clear_branch_modules()
        os.chdir(branch_dir)
        sys.path.insert(0, str(branch_dir))
        module = importlib.import_module(task.module)
        func = getattr(module, task.function)
        kwargs = _clean_kwargs(args, func)

        print(f'Running {command}: {task.branch}/{task.module}.{task.function}')
        if kwargs:
            print('Arguments:')
            for key in sorted(kwargs):
                print(f'  {key}: {kwargs[key]}')
        return func(**kwargs)
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_sys_path


def _add_common_model_args(parser):
    parser.add_argument('--model-type', default=None, choices=['dense_m', 'm', 'dense'])
    parser.add_argument('--block-layout', default=None, choices=['simple4', 'manual9', 'default', 'manual', 'block9', '9', 'compact4', 'block4', 'merged4', '4'])
    parser.add_argument('--data-path', default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--device', default=None, help="Example: cuda:0 or cpu.")


def _add_train_args(parser, include_fraction=True, include_lr=True):
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--save-every', type=int, default=None)
    parser.add_argument('--save-prefix', default=None)
    if include_fraction:
        parser.add_argument('--fraction', type=float, default=None)
    if include_lr:
        parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--scheduler-gamma', type=float, default=None)
    parser.add_argument('--scheduler-step', type=int, default=None)


def _add_checkpoint_args(parser, include_pretrain=True, include_height=True, include_block=True):
    if include_pretrain:
        parser.add_argument('--pretrain-path', default=None)
    if include_height:
        parser.add_argument('--height-pretrain-path', default=None)
    if include_block:
        parser.add_argument('--block-checkpoint-path', default=None)


def _add_eval_args(parser):
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--output-mat', default=None)
    parser.add_argument('--tx-idx', type=int, default=None)
    parser.add_argument('--beam-idx', type=int, default=None)
    parser.add_argument('--clip-threshold', type=_optional_float, default=None)
    parser.add_argument('--show', action='store_true', default=None)


def _add_reflection_args(parser):
    parser.add_argument('--height-mask-mode', default=None, choices=['legacy', 'block', 'city', 'all'])
    parser.add_argument('--theta-init-source', default=None, choices=['manual', 'random', 'citymap'])
    parser.add_argument('--theta-random-seed', type=int, default=None)
    parser.add_argument('--use-soft-reflection-mask', action='store_true', default=None)


def build_parser():
    parser = argparse.ArgumentParser(
        description='Unified CLI for LOS, REF, and SCATTER experiments.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    p = subparsers.add_parser('los-train', help='Train the LOS block model.')
    _add_common_model_args(p)
    _add_train_args(p)
    _add_checkpoint_args(p, include_pretrain=True, include_height=False, include_block=False)
    p.add_argument('--los-data-path', default=None)
    p.add_argument('--los-fraction', type=float, default=None)
    p.add_argument('--height-lr', type=float, default=None)
    p.add_argument('--free-height-lr', type=float, default=None)
    p.add_argument('--loss-mode', default=None, choices=['hybrid', 'mse'])
    p.add_argument('--height-init', default=None, choices=['ones', 'zeros', 'random'])
    p.add_argument('--init-height-value', type=float, default=None)
    p.add_argument('--no-train-los-only', dest='train_los_only', action='store_false', default=None)

    p = subparsers.add_parser('los-perf', help='Evaluate the LOS block model.')
    _add_common_model_args(p)
    _add_checkpoint_args(p, include_pretrain=False, include_height=False, include_block=True)
    _add_eval_args(p)
    p.add_argument('--init-height-value', type=float, default=None)

    p = subparsers.add_parser('ref-train', help='Train the REF block-plus model.')
    _add_common_model_args(p)
    _add_train_args(p, include_fraction=True, include_lr=False)
    _add_checkpoint_args(p, include_pretrain=True, include_height=True, include_block=False)
    _add_reflection_args(p)
    p.add_argument('--los-data-path', default=None)
    p.add_argument('--los-fraction', type=float, default=None)
    p.add_argument('--obs-modes', nargs='+', default=None, choices=['obs1', 'obs2'])
    p.add_argument('--theta-lr', type=float, default=None)
    p.add_argument('--height-lr', type=float, default=None)
    p.add_argument('--free-height-lr', type=float, default=None)
    p.add_argument('--alpha-lr', type=float, default=None)
    p.add_argument('--los-lr', type=float, default=None)
    p.add_argument('--loss-mode', default=None, choices=['hybrid', 'mse'])
    p.add_argument('--no-set-block-height-to-max', dest='set_block_height_to_max', action='store_false', default=None)
    p.add_argument('--no-train-los-branch', dest='train_los_branch', action='store_false', default=None)
    p.add_argument('--no-train-los-only-dataset', dest='train_los_only_dataset', action='store_false', default=None)

    p = subparsers.add_parser('ref-perf', help='Evaluate the REF block model.')
    _add_common_model_args(p)
    _add_checkpoint_args(p)
    _add_eval_args(p)
    _add_reflection_args(p)

    p = subparsers.add_parser('scatter-train', help='Export FV predictions and train the residual SCATTER model.')
    _add_common_model_args(p)
    _add_train_args(p, include_fraction=False, include_lr=True)
    _add_checkpoint_args(p)
    _add_reflection_args(p)
    p.add_argument('--scatter-pretrain-path', default=None)
    p.add_argument('--export-dir', default=None)
    p.add_argument('--train-result-mat', default=None)
    p.add_argument('--test-result-mat', default=None)
    p.add_argument('--overwrite-export', action='store_true', default=None)
    p.add_argument('--no-export-first', dest='export_first', action='store_false', default=None)
    p.add_argument('--scatter-fraction', type=float, default=None)
    p.add_argument('--scatter-seed', type=int, default=None)

    p = subparsers.add_parser('scatter-perf', help='Evaluate the residual SCATTER model.')
    _add_common_model_args(p)
    _add_checkpoint_args(p)
    _add_eval_args(p)
    _add_reflection_args(p)
    p.add_argument('--scatter-checkpoint-path', default=None)
    p.add_argument('--scatter-save-prefix', default=None)
    p.add_argument('--export-dir', default=None)
    p.add_argument('--train-result-mat', default=None)
    p.add_argument('--test-result-mat', default=None)
    p.add_argument('--phase', default=None, choices=['train', 'test'])
    p.add_argument('--overwrite-export', action='store_true', default=None)
    p.add_argument('--train-fraction', type=float, default=None)
    p.add_argument('--train-seed', type=int, default=None)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    _run_task(args.command, args)


if __name__ == '__main__':
    main()
