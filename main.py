"""
ST-SL论文对比实验主入口
运行Section 3.3.1和3.3.2的对比实验

时序预测版本：用过去60秒预测下一秒
支持合成数据和DARPA SC2真实数据集
"""
import os
import sys
import argparse
import torch

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiments.section_3_3_1 import CrossRegionExperiment
from experiments.section_3_3_2 import CrossPeriodExperiment


def run_section_3_3_1(args):
    """运行Section 3.3.1跨区域泛化实验"""
    print("\n" + "="*70)
    print("Running Section 3.3.1: Cross-Region Generalization Experiment")
    print(f"Data Mode: {args.data}")
    print("Time-Series Prediction: 60s -> next 1s")
    print("="*70)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Using device: {device}")

    # 确定数据模式
    data_mode = args.data
    sc2_data_path = args.sc2_data_path if data_mode == 'sc2' else None

    # SC2模式下调整结果目录
    results_subdir = 'section_3_3_1'
    if data_mode == 'sc2':
        results_subdir = 'section_3_3_1_sc2'

    # 创建实验
    experiment = CrossRegionExperiment(
        num_clients=args.num_clients,
        num_rounds=args.num_rounds,
        local_epochs=args.local_epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        device=device,
        results_dir=os.path.join(args.results_dir, results_subdir),
        time_window=args.time_window,
        data_mode=data_mode,
        sc2_data_path=sc2_data_path,
        model_name=args.model,
        val_ratio=args.val_ratio,
        max_batches_per_client=args.max_batches,
        eval_interval=args.eval_interval,
        legacy_behavior=args.legacy_behavior,
        seed=args.seed,
    )

    # 运行实验
    results, histories = experiment.run_all()

    print("\n" + "="*70)
    print("Section 3.3.1 Experiment Completed!")
    print("="*70)

    return results, histories


def run_section_3_3_2(args):
    """运行Section 3.3.2跨周期泛化实验"""
    print("\n" + "="*70)
    print("Running Section 3.3.2: Cross-Period Generalization Experiment")
    print("Time-Series Prediction: 60s -> next 1s")
    print("="*70)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Using device: {device}")

    # 创建实验
    experiment = CrossPeriodExperiment(
        num_clients=args.num_clients,
        num_rounds=args.num_rounds,
        local_epochs=args.local_epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        device=device,
        results_dir=os.path.join(args.results_dir, 'section_3_3_2'),
        switch_round=args.switch_round,
        time_window=args.time_window
    )

    # 运行实验
    results, histories = experiment.run_all()

    print("\n" + "="*70)
    print("Section 3.3.2 Experiment Completed!")
    print("="*70)

    return results, histories


def run_all_experiments(args):
    """运行所有实验"""
    print("\n" + "="*70)
    print("ST-SL Paper Reproduction: Running All Experiments")
    print(f"Data Mode: {args.data}")
    print("Time-Series Prediction: 60s -> next 1s")
    print("="*70)

    # Section 3.3.1
    results_3_3_1, histories_3_3_1 = run_section_3_3_1(args)

    # Section 3.3.2 (仅支持合成数据)
    if args.data == 'synthetic':
        results_3_3_2, histories_3_3_2 = run_section_3_3_2(args)
    else:
        print("\n[INFO] Section 3.3.2 (Cross-Period) only supports synthetic data, skipping.")
        results_3_3_2, histories_3_3_2 = {}, {}

    print("\n" + "="*70)
    print("All Experiments Completed!")
    print("="*70)
    print(f"\nResults saved to: {args.results_dir}")

    return {
        'section_3_3_1': (results_3_3_1, histories_3_3_1),
        'section_3_3_2': (results_3_3_2, histories_3_3_2)
    }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='ST-SL Paper Reproduction - Section 3.3.1 and 3.3.2 Experiments'
    )

    # 实验选择
    parser.add_argument('--experiment', type=str, default='all',
                       choices=['all', '3.3.1', '3.3.2'],
                       help='Which experiment to run (default: all)')

    # 数据模式
    parser.add_argument('--data', type=str, default='synthetic',
                       choices=['synthetic', 'sc2'],
                       help='Data mode: synthetic (default) or sc2 (DARPA SC2 real dataset)')
    parser.add_argument('--sc2_data_path', type=str, default=None,
                       help='Path to SC2 dataset pickle file (used when --data sc2)')
    parser.add_argument('--legacy_behavior', action='store_true',
                       help='复现旧行为：迁移同时改写 test，且各算法共享同一个被改写的 loader')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子（团队口径：42/43/44）')
    parser.add_argument('--model', type=str, default='CNN2DSmall',
                       choices=['CNN2D', 'CNN2DSmall'],
                       help='CPU fallback default: CNN2DSmall; use --model CNN2D on GPU')
    parser.add_argument('--max_batches', type=int, default=None,
                       help='每客户端每轮最大 batch 数；默认 None 表示完整 epoch')
    parser.add_argument('--eval_interval', type=int, default=1,
                       help='周期评估间隔（默认每轮）')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                       help='训练集内部按时间切给 validation 的比例')

    # 实验参数
    parser.add_argument('--num_clients', type=int, default=50,
                       help='Number of clients (default: 50)')
    parser.add_argument('--num_rounds', type=int, default=30,
                       help='Maximum training rounds (default: 30)')
    parser.add_argument('--local_epochs', type=int, default=2,
                       help='Number of local epochs (default: 2)')
    parser.add_argument('--learning_rate', type=float, default=0.01,
                       help='Learning rate (default: 0.01)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--switch_round', type=int, default=25,
                       help='Period switch round for 3.3.2 (default: 25)')
    parser.add_argument('--time_window', type=int, default=60,
                       help='Time window for time-series prediction (default: 60)')

    # 设备参数
    parser.add_argument('--cpu', action='store_true',
                       help='Force use CPU even if CUDA is available')

    # 输出参数
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Results directory (default: results)')

    args = parser.parse_args()

    # 运行实验
    if args.experiment == 'all':
        run_all_experiments(args)
    elif args.experiment == '3.3.1':
        run_section_3_3_1(args)
    elif args.experiment == '3.3.2':
        run_section_3_3_2(args)


if __name__ == '__main__':
    main()
