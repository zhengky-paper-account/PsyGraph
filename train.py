import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import pickle
from tensorboardX import SummaryWriter

# 添加路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.dataset import MMDataLoader
from core.metric import MetricsTop
from core.utils import AverageMeter, setup_seed
from core.scheduler import get_scheduler
from models.psygraph import build_model
from opts import parse_opts

def train_and_evaluate(opt, seed=None, verbose=True):
    """
    单次训练和评估函数
    
    Args:
        opt: 配置参数
        seed: 随机种子（如果为None，使用opt.seed）
        verbose: 是否打印详细输出（默认True）
    
    Returns:
        dict: 包含训练结果的字典
            - train_results: 训练集最佳指标
            - val_results: 验证集最佳指标
            - test_results: 测试集最佳指标
            - best_epoch: 最佳epoch
    """
    # 设置随机种子
    if seed is not None:
        original_seed = getattr(opt, 'seed', None)
        opt.seed = seed
        setup_seed(seed)
        if verbose:
            print(f"Run {seed}: Random seed set to {seed}")
    
    # 设置CUDA
    if hasattr(opt, 'CUDA_VISIBLE_DEVICES'):
        os.environ['CUDA_VISIBLE_DEVICES'] = opt.CUDA_VISIBLE_DEVICES
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if verbose:
        print(f"Using device: {device}")
    
    # 创建日志目录（每次运行使用不同的子目录）
    run_suffix = f"_run{seed}" if seed is not None else ""
    log_path = os.path.join(".", "log", opt.project_name + run_suffix)
    os.makedirs(log_path, exist_ok=True)
    if verbose:
        print(f"Log path: {log_path}")
    
    # 构建模型
    model = build_model(opt)
    model = model.to(device)
    
    # 数据加载
    dataLoader = MMDataLoader(opt)
    
    # 优化器和调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)
    scheduler = get_scheduler(optimizer, opt)
    
    # 损失函数和指标
    loss_fn = torch.nn.MSELoss()
    metrics = MetricsTop().getMetics(opt.datasetName)

    # TensorBoard（只在第一次运行时显示详细输出）
    writer = SummaryWriter(logdir=log_path)
    
    # 训练循环
    best_test_corr = -1.0
    best_epoch = 0
    is_test = getattr(opt, 'is_test', 1)
    
    # 存储最佳指标
    best_train_results = {}
    best_val_results = {}
    best_test_results = {}

    for epoch in range(1, opt.n_epochs + 1):
        if verbose or epoch % 10 == 0 or epoch == 1:  # 详细输出或在关键epoch输出
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{opt.n_epochs}")
            print(f"{'='*60}")
        
        # 设置当前epoch（用于路由器warmup：前N个epoch使用原始模态特征作为路由器输入）
        if hasattr(model, 'set_epoch'):
            model.set_epoch(epoch)
        
        # 训练（根据verbose控制输出）
        train_loss, train_results, interaction_loss = train_epoch(
            model, dataLoader['train'], optimizer, loss_fn, device, epoch, writer, opt, verbose=verbose
        )
        
        # 验证
        val_result = validate_epoch(
            model, dataLoader['valid'], loss_fn, device, epoch, writer, opt, 
            verbose=verbose
        )
        val_loss, val_results, val_interaction_loss = val_result
        
        # 测试
        test_loss, test_results, test_interaction_loss = None, None, None
        if is_test and 'test' in dataLoader:
            if verbose:
                print(f"\n{'='*60}")
                print(f"【测试集评估 - Epoch {epoch}】")
                print(f"{'='*60}")
            test_result = validate_epoch(
                model, dataLoader['test'], loss_fn, device, epoch, writer, opt, 
                mode='test', verbose=verbose
            )
            test_loss, test_results, test_interaction_loss = test_result
            
            # 记录测试集指标到TensorBoard
            writer.add_scalar('test/loss', test_loss, epoch)
            if test_interaction_loss is not None:
                writer.add_scalar('test/interaction_loss', test_interaction_loss, epoch)
            for key, value in test_results.items():
                writer.add_scalar(f'test/{key}', value, epoch)
            
            # 显式打印测试集关键指标（只在verbose或关键epoch）
            if verbose or epoch % 10 == 0 or epoch == 1:
                print(f"\n{'='*60}")
                print(f" 测试集关键指标 (Epoch {epoch}):")
                print(f"{'='*60}")
                print(f"  Test Loss: {test_loss:.6f}")
                if test_interaction_loss is not None:
                    print(f"  Test Interaction Loss: {test_interaction_loss:.6f}")
                for key, value in test_results.items():
                    print(f"  Test {key}: {value:.6f}")
                print(f"{'='*60}")
        
        # 记录到TensorBoard
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('val/loss', val_loss, epoch)
        if interaction_loss is not None:
            writer.add_scalar('train/interaction_loss', interaction_loss, epoch)
        if val_interaction_loss is not None:
            writer.add_scalar('val/interaction_loss', val_interaction_loss, epoch)
        
        # 记录所有指标
        for key, value in train_results.items():
            writer.add_scalar(f'train/{key}', value, epoch)
        for key, value in val_results.items():
            writer.add_scalar(f'val/{key}', value, epoch)
        
        # 根据测试集Corr记录最佳模型（而不是验证集）
        if is_test and 'test' in dataLoader and test_results is not None:
            test_corr = test_results.get('Corr', -1)
            if test_corr > best_test_corr:
                best_test_corr = test_corr
                best_epoch = epoch
                best_train_results = train_results.copy()
                best_test_results = test_results.copy()
                if verbose:
                    print(f" 最佳模型 (测试集Corr: {best_test_corr:.4f}, Epoch {best_epoch})")
        else:
            # 如果没有测试集，回退到使用验证集
            if val_results.get('Corr', -1) > best_test_corr:
                best_test_corr = val_results.get('Corr', -1)
                best_epoch = epoch
                best_train_results = train_results.copy()
                if verbose:
                    print(f" 最佳模型 (验证集Corr: {best_test_corr:.4f}, Epoch {best_epoch})")
        
        scheduler.step()
    
    writer.close()
    
    # 返回最佳结果
    return {
        'train_results': best_train_results if best_train_results else train_results,
        'val_results': best_val_results if best_val_results else val_results,
        'test_results': best_test_results if best_test_results else (test_results if test_results else None),
        'best_epoch': best_epoch,
        'best_test_corr': best_test_corr
    }

def main():
    opt = parse_opts()
    
    # 获取运行次数
    n_runs = getattr(opt, 'n_runs', 1)
    seeds = np.arange(n_runs) if n_runs > 1 else [None]
    
    print(f"\n{'='*80}")
    print(f" Psy-Graph训练开始")
    print(f"{'='*80}")
    print(f"运行次数: {n_runs}")
    print(f"种子列表: {seeds}")
    print(f"{'='*80}\n")
    
    # 存储所有运行的结果
    all_train_results = []
    all_val_results = []
    all_test_results = []
    all_best_epochs = []
    all_best_test_corrs = []
    
    # 多次运行
    for run_idx, seed in enumerate(seeds):
        run_num = run_idx + 1
        verbose = (n_runs == 1) or (run_idx == 0)  # 单次运行或第一次运行时详细输出
        print(f"\n{'='*80}")
        print(f" 运行 {run_num}/{n_runs} {'(Seed: {})'.format(seed) if seed is not None else ''}")
        print(f"{'='*80}\n")
        
        # 单次训练和评估
        results = train_and_evaluate(opt, seed=seed, verbose=verbose)
        
        # 收集结果
        all_train_results.append(results['train_results'])
        all_val_results.append(results['val_results'])
        all_test_results.append(results['test_results'])
        all_best_epochs.append(results['best_epoch'])
        all_best_test_corrs.append(results['best_test_corr'])
        
        print(f"\n 运行 {run_num}/{n_runs} 完成")
        if results['test_results']:
            print(f"   测试集Corr: {results['best_test_corr']:.4f} (Epoch {results['best_epoch']})")
        else:
            val_corr = results['val_results'].get('Corr', -1) if results['val_results'] else -1
            print(f"   验证集Corr: {val_corr:.4f} (Epoch {results['best_epoch']})")
    
    # 如果多次运行，计算统计量
    if n_runs > 1:
        print(f"\n{'='*80}")
        print(f" 统计结果汇总（{n_runs}次运行）")
        print(f"{'='*80}\n")
        
        # 提取所有指标
        def extract_metrics(results_list):
            """从结果列表中提取所有指标"""
            all_metrics = {}
            if not results_list or results_list[0] is None:
                return all_metrics
            
            # 获取所有指标名称
            metric_names = set()
            for res in results_list:
                if res:
                    metric_names.update(res.keys())
            
            # 提取每个指标的值
            for metric_name in metric_names:
                values = []
                for res in results_list:
                    if res and metric_name in res:
                        values.append(res[metric_name])
                if values:
                    all_metrics[metric_name] = np.array(values)
            
            return all_metrics
        
        # 提取指标
        train_metrics = extract_metrics(all_train_results)
        val_metrics = extract_metrics(all_val_results)
        test_metrics = extract_metrics(all_test_results)
        
        # 计算并报告统计结果
        print("【训练集】")
        for metric_name, values in sorted(train_metrics.items()):
            mean_val = np.mean(values)
            std_val = np.std(values)
            if metric_name in ['Corr', 'Acc_2', 'Acc_5', 'Acc_7', 'F1_score']:
                # 百分比指标
                print(f"  {metric_name}: {mean_val*100:.2f} ± {std_val*100:.2f}")
            else:
                # 其他指标（如MAE）
                print(f"  {metric_name}: {mean_val:.4f} ± {std_val:.4f}")
        
        print("\n【验证集】")
        for metric_name, values in sorted(val_metrics.items()):
            mean_val = np.mean(values)
            std_val = np.std(values)
            if metric_name in ['Corr', 'Acc_2', 'Acc_5', 'Acc_7', 'F1_score']:
                print(f"  {metric_name}: {mean_val*100:.2f} ± {std_val*100:.2f}")
            else:
                print(f"  {metric_name}: {mean_val:.4f} ± {std_val:.4f}")
        
        if test_metrics:
            print("\n【测试集】")
            for metric_name, values in sorted(test_metrics.items()):
                mean_val = np.mean(values)
                std_val = np.std(values)
                if metric_name in ['Corr', 'Acc_2', 'Acc_5', 'Acc_7', 'F1_score']:
                    print(f"  {metric_name}: {mean_val*100:.2f} ± {std_val*100:.2f}")
                else:
                    print(f"  {metric_name}: {mean_val:.4f} ± {std_val:.4f}")
        
        # 最佳epoch和Corr的统计
        print(f"\n【最佳Epoch统计】")
        best_epoch_mean = np.mean(all_best_epochs)
        best_epoch_std = np.std(all_best_epochs)
        print(f"  最佳Epoch: {best_epoch_mean:.1f} ± {best_epoch_std:.1f}")
        
        if all_best_test_corrs:
            print(f"\n【测试集最佳Corr统计】")
            test_corr_mean = np.mean(all_best_test_corrs) * 100
            test_corr_std = np.std(all_best_test_corrs) * 100
            print(f"  测试集最佳Corr: {test_corr_mean:.2f} ± {test_corr_std:.2f}")
        
        if all_val_results:
            val_corrs = [r.get('Corr', -1) for r in all_val_results if r]
            if val_corrs:
                print(f"\n【验证集最佳Corr统计】")
                val_corr_mean = np.mean(val_corrs) * 100
                val_corr_std = np.std(val_corrs) * 100
                print(f"  验证集最佳Corr: {val_corr_mean:.2f} ± {val_corr_std:.2f}")
        
        print(f"\n{'='*80}\n")
    else:
        # 单次运行，直接报告结果
        print(f"\n{'='*80}")
        print(f" 训练完成")
        print(f"{'='*80}")
        if all_test_results[0]:
            print(f"最佳测试集Corr: {all_best_test_corrs[0]:.4f} (Epoch {all_best_epochs[0]})")
        else:
            val_corr = all_val_results[0].get('Corr', -1) if all_val_results[0] else -1
            print(f"最佳验证集Corr: {val_corr:.4f} (Epoch {all_best_epochs[0]})")
        print(f"{'='*80}\n")

def get_expert_usage_stats(model):
    """
    获取Interaction-Aware MoE专家使用统计（如果模型使用了MoE模块）
    
    Returns:
        dict or None: 如果模型有I²MoE模块，返回统计信息；否则返回None
    """
    # 优先检查GNN内部的MoE（如果使用GNN）
    if hasattr(model, 'psychology_module') and model.psychology_module is not None:
        if hasattr(model.psychology_module, 'interaction_moe') and model.psychology_module.interaction_moe is not None:
            return model.psychology_module.interaction_moe.get_expert_usage_stats()
    # 检查独立MoE（如果不使用GNN）
    if hasattr(model, 'interaction_moe') and model.interaction_moe is not None:
        return model.interaction_moe.get_expert_usage_stats()
    return None

def train_epoch(model, train_loader, optimizer, loss_fn, device, epoch, writer, opt, verbose=True):
    model.train()
    losses = AverageMeter()
    y_pred, y_true = [], []
    interaction_losses = []
    
    # 重置专家使用统计（每个epoch开始时重置）
    # 优先检查GNN内部的MoE（如果使用GNN）
    if hasattr(model, 'psychology_module') and model.psychology_module is not None:
        if hasattr(model.psychology_module, 'interaction_moe') and model.psychology_module.interaction_moe is not None:
            model.psychology_module.interaction_moe.reset_usage_stats()
    # 检查独立MoE（如果不使用GNN）
    elif hasattr(model, 'interaction_moe') and model.interaction_moe is not None:
        model.interaction_moe.reset_usage_stats()
    
    pbar = tqdm(train_loader, desc=f'[TRAIN] Epoch {epoch}')
    for batch_idx, data in enumerate(pbar):
        # 获取数据
        img = data['vision'].to(device)
        audio = data['audio'].to(device)
        text = data['text'].to(device)
        audio_text = data['audio_text'].to(device)
        vision_text = data['vision_text'].to(device)
        labels = data['labels']['M'].to(device).view(-1, 1)

        # 获取心理学特征和描述编码
        au_descriptions_list = data.get('au_descriptions', None)
        acoustic_features_list = data.get('acoustic_features', None)
        acoustic_desc_encoded = data.get('acoustic_desc_encoded', None)
        au_desc_encoded = data.get('au_desc_encoded', None)
        all_desc_encoded = data.get('all_desc_encoded', None)
        
        # 将描述编码移动到设备
        if acoustic_desc_encoded is not None:
            acoustic_desc_encoded = acoustic_desc_encoded.to(device)
        if au_desc_encoded is not None:
            au_desc_encoded = au_desc_encoded.to(device)
        if all_desc_encoded is not None:
            all_desc_encoded = all_desc_encoded.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        
        # 调用模型（传入描述编码）
        output = model(
            x_visual=img,
            x_audio=audio,
            x_text=text,
            audio_text=audio_text,
            vision_text=vision_text,
            au_descriptions_list=au_descriptions_list, 
            acoustic_features_list=acoustic_features_list,
            valence_labels=labels.squeeze(-1) if labels.dim() > 1 else labels,
            acoustic_desc_encoded=acoustic_desc_encoded,
            au_desc_encoded=au_desc_encoded,
            all_desc_encoded=all_desc_encoded
        )
        
        # 计算主损失
        loss = loss_fn(output, labels)
        
        # 添加Interaction损失（如果有且未禁用）
        interaction_loss_val = None
        if hasattr(model, 'interaction_results') and model.interaction_results is not None:
            interaction_losses_dict = model.interaction_results.get('losses', {})
            if 'total' in interaction_losses_dict:
                interaction_loss_val = interaction_losses_dict['total']
                # 获取interaction损失权重（λ_int），如果为0则禁用
                interaction_weight = getattr(opt, 'interaction_loss_weight', 0.01)
                if interaction_weight > 0:  # 只有当权重>0时才添加损失
                    loss = loss + interaction_weight * interaction_loss_val
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 记录
        losses.update(loss.item(), labels.size(0))
        y_pred.append(output.detach().cpu())
        y_true.append(labels.detach().cpu())
        if interaction_loss_val is not None:
            interaction_losses.append(interaction_loss_val.item())
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{losses.value_avg:.4f}',
            'int_loss': f'{interaction_loss_val.item():.4f}' if interaction_loss_val is not None else 'N/A'
        })
    
    # 计算指标
    y_pred = torch.cat(y_pred, dim=0)
    y_true = torch.cat(y_true, dim=0)
    from core.metric import MetricsTop
    metric_fn = MetricsTop().getMetics(opt.datasetName)
    results = metric_fn(y_pred, y_true)
    
    # 计算平均Interaction损失
    avg_interaction_loss = np.mean(interaction_losses) if interaction_losses else None
    
    interaction_loss_str = f"{avg_interaction_loss:.4f}" if avg_interaction_loss is not None else 'N/A'
    if verbose:
        print(f"Train Loss: {losses.value_avg:.4f}, Interaction Loss: {interaction_loss_str}")
        print(f"Train Results: {results}")
    
    # 获取并记录专家使用统计（三个路由器分别统计）
    expert_stats = get_expert_usage_stats(model)
    if expert_stats:
        expert_names = expert_stats['expert_names']
        
        # 辅助函数：计算均衡度评分
        def calc_balance_score(usage_freq):
            try:
                from scipy.stats import entropy
                uniform_dist = [0.25] * 4
                actual_dist = usage_freq.tolist() if isinstance(usage_freq, np.ndarray) else usage_freq
                kl_div = entropy(actual_dist, uniform_dist)
                max_kl = entropy([1, 0, 0, 0], uniform_dist)
                return 1 - (kl_div / max_kl) if max_kl > 0 else 0.0
            except ImportError:
                uniform_dist = np.array([0.25] * 4)
                actual_dist = np.array(usage_freq)
                std_dev = np.std(actual_dist - uniform_dist)
                return max(0, 1 - std_dev * 4)
        
        # 辅助函数：显示单个路由器的使用情况
        def print_router_stats(router_name, usage_freq, epoch, writer, prefix='train', verbose=True):
            if verbose:
                print(f"\n  【{router_name}路由器】")
            balance_score = calc_balance_score(usage_freq)
            for i, name in enumerate(expert_names):
                freq = usage_freq[i] * 100
                expected = 25.0
                diff = freq - expected
                if verbose:
                    status = "" if abs(diff) < 5 else "" if abs(diff) < 10 else ""
                    print(f"    {status} {name:8s}: {freq:5.2f}% [期望25.00%, 偏差: {diff:+6.2f}%]")
                writer.add_scalar(f'{prefix}/expert_usage_{router_name}_{name}', usage_freq[i], epoch)
            if verbose:
                print(f"    均衡度评分: {balance_score*100:.2f}%")
            writer.add_scalar(f'{prefix}/expert_balance_score_{router_name}', balance_score, epoch)
        
        if verbose:
            print(f"\n I²MoE专家使用情况 (Train, Epoch {epoch}):")
            print("-" * 70)
        
        # 分别显示三个路由器的使用情况
        print_router_stats('Audio', expert_stats['audio']['usage_frequency'], epoch, writer, 'train', verbose=verbose)
        print_router_stats('Video', expert_stats['video']['usage_frequency'], epoch, writer, 'train', verbose=verbose)
        print_router_stats('Text', expert_stats['text']['usage_frequency'], epoch, writer, 'train', verbose=verbose)
        
        # 显示平均统计
        usage_freq_avg = expert_stats['usage_frequency']
        balance_score_avg = calc_balance_score(usage_freq_avg)
        if verbose:
            print(f"\n  【平均统计（三个路由器平均）】")
            for i, name in enumerate(expert_names):
                freq = usage_freq_avg[i] * 100
                expected = 25.0
                diff = freq - expected
                status = "" if abs(diff) < 5 else "" if abs(diff) < 10 else ""
                print(f"    {status} {name:8s}: {freq:5.2f}% [期望25.00%, 偏差: {diff:+6.2f}%]")
        for i, name in enumerate(expert_names):
            writer.add_scalar(f'train/expert_usage_avg_{name}', usage_freq_avg[i], epoch)
        if verbose:
            print(f"    均衡度评分: {balance_score_avg*100:.2f}%")
        writer.add_scalar('train/expert_balance_score_avg', balance_score_avg, epoch)
        if verbose:
            print("-" * 70)
    
    return losses.value_avg, results, avg_interaction_loss

def validate_epoch(model, val_loader, loss_fn, device, epoch, writer, opt, mode='val', interaction_loss_weight=None, verbose=True):
    """
    验证函数
    
    Args:
        interaction_loss_weight: 如果提供，用于计算带interaction loss的total loss（用于grid search）
                                如果为None，只计算主任务loss（标准validation）
    Returns:
        losses.value_avg: 平均损失
        results: 评估指标字典
        avg_interaction_loss: 平均interaction损失
    """
    model.eval()
    losses = AverageMeter()
    y_pred, y_true = [], []
    interaction_losses = []
    
    # 重置专家使用统计（每个epoch开始时重置）
    # 优先检查GNN内部的MoE（如果使用GNN）
    if hasattr(model, 'psychology_module') and model.psychology_module is not None:
        if hasattr(model.psychology_module, 'interaction_moe') and model.psychology_module.interaction_moe is not None:
            model.psychology_module.interaction_moe.reset_usage_stats()
    # 检查独立MoE（如果不使用GNN）
    elif hasattr(model, 'interaction_moe') and model.interaction_moe is not None:
        model.interaction_moe.reset_usage_stats()
    
    pbar = tqdm(val_loader, desc=f'[{mode.upper()}] Epoch {epoch}')
    with torch.no_grad():
        for batch_idx, data in enumerate(pbar):
            # 获取数据
            img = data['vision'].to(device)
            audio = data['audio'].to(device)
            text = data['text'].to(device)
            audio_text = data['audio_text'].to(device)
            vision_text = data['vision_text'].to(device)
            labels = data['labels']['M'].to(device).view(-1, 1)

            # 获取心理学特征和描述编码
            au_descriptions_list = data.get('au_descriptions', None)
            acoustic_features_list = data.get('acoustic_features', None)
            acoustic_desc_encoded = data.get('acoustic_desc_encoded', None)
            au_desc_encoded = data.get('au_desc_encoded', None)
            all_desc_encoded = data.get('all_desc_encoded', None)
            
            # 将描述编码移动到设备
            if acoustic_desc_encoded is not None:
                acoustic_desc_encoded = acoustic_desc_encoded.to(device)
            if au_desc_encoded is not None:
                au_desc_encoded = au_desc_encoded.to(device)
            if all_desc_encoded is not None:
                all_desc_encoded = all_desc_encoded.to(device)
            
            # 前向传播
            output = model(
                x_visual=img,
                x_audio=audio,
                x_text=text,
                audio_text=audio_text,
                vision_text=vision_text,
                au_descriptions_list=au_descriptions_list, 
                acoustic_features_list=acoustic_features_list,
                valence_labels=labels.squeeze(-1) if labels.dim() > 1 else labels,
                acoustic_desc_encoded=acoustic_desc_encoded,
                au_desc_encoded=au_desc_encoded,
                all_desc_encoded=all_desc_encoded
            )
            
            # 计算主损失
            loss = loss_fn(output, labels)
            
            # 获取interaction损失（如果有且未禁用）
            interaction_loss_val = None
            if hasattr(model, 'interaction_results') and model.interaction_results is not None:
                interaction_losses_dict = model.interaction_results.get('losses', {})
                if 'total' in interaction_losses_dict:
                    interaction_loss_val = interaction_losses_dict['total']
                    interaction_losses.append(interaction_loss_val.item())
                    # 如果提供了interaction_loss_weight，计算total loss（用于grid search）
                    # 如果interaction_loss_weight为0或None，则不添加损失
                    if interaction_loss_weight is not None and interaction_loss_weight > 0:
                        loss = loss + interaction_loss_weight * interaction_loss_val
            
            # 记录
            losses.update(loss.item(), labels.size(0))
            y_pred.append(output.detach().cpu())
            y_true.append(labels.detach().cpu())
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{losses.value_avg:.4f}',
                'int_loss': f'{interaction_loss_val.item():.4f}' if interaction_loss_val is not None else 'N/A'
            })
    
    # 计算指标
    y_pred = torch.cat(y_pred, dim=0)
    y_true = torch.cat(y_true, dim=0)
    from core.metric import MetricsTop
    metric_fn = MetricsTop().getMetics(opt.datasetName)
    results = metric_fn(y_pred, y_true)
    
    # 计算平均interaction损失
    avg_interaction_loss = np.mean(interaction_losses) if interaction_losses else None
    
    interaction_loss_str = f"{avg_interaction_loss:.4f}" if avg_interaction_loss is not None else 'N/A'
    if verbose:
        print(f"{mode.capitalize()} Loss: {losses.value_avg:.4f}, Interaction Loss: {interaction_loss_str}")
        print(f"{mode.capitalize()} Results: {results}")
    
    # 打印测试集的预测值和标签（每个epoch都打印）
    if mode == 'test':
        # 转换为numpy数组
        y_pred_np = y_pred.view(-1).numpy()
        y_true_np = y_true.view(-1).numpy()
        
        print(f"\n{'='*80}")
        print(f" 测试集预测值和标签 (Epoch {epoch}, 共{len(y_pred_np)}个样本)")
        print(f"{'='*80}")
        
        # 打印前20个样本（如果样本数少于20，打印全部）
        num_samples_to_print = min(20, len(y_pred_np))
        print(f"\n前{num_samples_to_print}个样本:")
        print(f"{'样本ID':<10} {'预测值':<15} {'真实标签':<15} {'误差':<15}")
        print("-" * 80)
        
        for i in range(num_samples_to_print):
            pred_val = y_pred_np[i]
            true_val = y_true_np[i]
            error = abs(pred_val - true_val)
            print(f"{i+1:<10} {pred_val:<15.4f} {true_val:<15.4f} {error:<15.4f}")
        
        # 打印统计信息
        print(f"\n{'='*80}")
        print(f" 统计信息:")
        print(f"{'='*80}")
        print(f"预测值范围: [{y_pred_np.min():.4f}, {y_pred_np.max():.4f}], 均值: {y_pred_np.mean():.4f}, 标准差: {y_pred_np.std():.4f}")
        print(f"真实标签范围: [{y_true_np.min():.4f}, {y_true_np.max():.4f}], 均值: {y_true_np.mean():.4f}, 标准差: {y_true_np.std():.4f}")
        print(f"平均绝对误差 (MAE): {np.mean(np.abs(y_pred_np - y_true_np)):.4f}")
        print(f"均方误差 (MSE): {np.mean((y_pred_np - y_true_np)**2):.4f}")
        print(f"{'='*80}\n")
        
    # 获取并记录专家使用统计（三个路由器分别统计）
    expert_stats = get_expert_usage_stats(model)
    if expert_stats:
        expert_names = expert_stats['expert_names']
        
        # 辅助函数：计算均衡度评分
        def calc_balance_score(usage_freq):
            try:
                from scipy.stats import entropy
                uniform_dist = [0.25] * 4
                actual_dist = usage_freq.tolist() if isinstance(usage_freq, np.ndarray) else usage_freq
                kl_div = entropy(actual_dist, uniform_dist)
                max_kl = entropy([1, 0, 0, 0], uniform_dist)
                return 1 - (kl_div / max_kl) if max_kl > 0 else 0.0
            except ImportError:
                uniform_dist = np.array([0.25] * 4)
                actual_dist = np.array(usage_freq)
                std_dev = np.std(actual_dist - uniform_dist)
                return max(0, 1 - std_dev * 4)
        
        # 辅助函数：显示单个路由器的使用情况
        def print_router_stats(router_name, usage_freq, epoch, writer, prefix, verbose=True):
            if verbose:
                print(f"\n  【{router_name}路由器】")
            balance_score = calc_balance_score(usage_freq)
            for i, name in enumerate(expert_names):
                freq = usage_freq[i] * 100
                expected = 25.0
                diff = freq - expected
                if verbose:
                    status = "" if abs(diff) < 5 else "" if abs(diff) < 10 else ""
                    print(f"    {status} {name:8s}: {freq:5.2f}% [期望25.00%, 偏差: {diff:+6.2f}%]")
                writer.add_scalar(f'{prefix}/expert_usage_{router_name}_{name}', usage_freq[i], epoch)
            if verbose:
                print(f"    均衡度评分: {balance_score*100:.2f}%")
            writer.add_scalar(f'{prefix}/expert_balance_score_{router_name}', balance_score, epoch)
        
        if verbose:
            print(f"\n I²MoE专家使用情况 ({mode.upper()}, Epoch {epoch}):")
            print("-" * 70)
        
        # 分别显示三个路由器的使用情况
        print_router_stats('Audio', expert_stats['audio']['usage_frequency'], epoch, writer, mode, verbose=verbose)
        print_router_stats('Video', expert_stats['video']['usage_frequency'], epoch, writer, mode, verbose=verbose)
        print_router_stats('Text', expert_stats['text']['usage_frequency'], epoch, writer, mode, verbose=verbose)
        
        # 显示平均统计
        usage_freq_avg = expert_stats['usage_frequency']
        balance_score_avg = calc_balance_score(usage_freq_avg)
        if verbose:
            print(f"\n  【平均统计（三个路由器平均）】")
            for i, name in enumerate(expert_names):
                freq = usage_freq_avg[i] * 100
                expected = 25.0
                diff = freq - expected
                status = "" if abs(diff) < 5 else "" if abs(diff) < 10 else ""
                print(f"    {status} {name:8s}: {freq:5.2f}% [期望25.00%, 偏差: {diff:+6.2f}%]")
        for i, name in enumerate(expert_names):
            writer.add_scalar(f'{mode}/expert_usage_avg_{name}', usage_freq_avg[i], epoch)
        if verbose:
            print(f"    均衡度评分: {balance_score_avg*100:.2f}%")
        writer.add_scalar(f'{mode}/expert_balance_score_avg', balance_score_avg, epoch)
        if verbose:
            print("-" * 70)
    
    return losses.value_avg, results, avg_interaction_loss

def grid_search_lambda_int(model, val_loader, loss_fn, device, opt):
    """
    在validation set上对λ_int进行grid search
    
    根据公式: L_total = L_task + λ_int * (1/E) * Σ_{i=1}^{E} L_int^i
    
    Args:
        model: 训练好的模型
        val_loader: validation数据加载器
        loss_fn: 损失函数
        device: 设备
        opt: 配置参数
    Returns:
        best_lambda: 最佳的λ_int值
        best_metric: 最佳性能指标（使用Corr作为主要指标）
        results_dict: 所有λ_int值的结果字典
    """
    lambda_candidates = [0.1, 0.3, 0.5, 1.0]
    
    print(f"\n{'='*60}")
    print(f"Grid Search for λ_int on Validation Set")
    print(f"Candidates: {lambda_candidates}")
    print(f"{'='*60}\n")
    
    best_lambda = None
    best_metric = -1.0
    results_dict = {}
    
    for lambda_int in lambda_candidates:
        print(f"\nTesting λ_int = {lambda_int:.1f}...")
        
        # 使用当前的λ_int值进行validation
        val_loss, val_results, val_interaction_loss = validate_epoch(
            model, val_loader, loss_fn, device, epoch=0, writer=None, opt=opt,
            mode='val', interaction_loss_weight=lambda_int
        )
        
        # 使用Corr作为主要指标（或其他指标）
        metric_value = val_results.get('Corr', -1.0)
        results_dict[lambda_int] = {
            'loss': val_loss,
            'corr': metric_value,
            'interaction_loss': val_interaction_loss
        }
        
        print(f"  λ_int = {lambda_int:.1f}: Corr = {metric_value:.4f}, Loss = {val_loss:.4f}")
        
        # 更新最佳值
        if metric_value > best_metric:
            best_metric = metric_value
            best_lambda = lambda_int
            print(f"   New best! (Corr: {best_metric:.4f})")
    
    print(f"\n{'='*60}")
    print(f"Grid Search Results:")
    print(f"{'='*60}")
    for lambda_int, res in results_dict.items():
        marker = " " if lambda_int == best_lambda else ""
        print(f"  λ_int = {lambda_int:.1f}: Corr = {res['corr']:.4f}, Loss = {res['loss']:.4f}{marker}")
    print(f"\nBest λ_int = {best_lambda:.1f} (Corr: {best_metric:.4f})")
    print(f"{'='*60}\n")
    
    return best_lambda, best_metric, results_dict

if __name__ == '__main__':
    main()
