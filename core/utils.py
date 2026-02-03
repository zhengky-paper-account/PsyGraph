'''
* @name: utils.py
* @description: Other functions.
'''

import os
import random
import numpy as np
import torch

class AverageMeter(object):
    def __init__(self):
        self.value = 0
        self.value_avg = 0
        self.value_sum = 0
        self.count = 0

    def reset(self):
        self.value = 0
        self.value_avg = 0
        self.value_sum = 0
        self.count = 0

    def update(self, value, count):
        self.value = value
        self.value_sum += value * count
        self.count += count
        self.value_avg = self.value_sum / self.count

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def save_model(save_path, epoch, model, optimizer, remove_old_checkpoints=False):
    """
    保存模型checkpoint
    
    Args:
        save_path: 保存路径
        epoch: epoch编号（可以是整数或字符串，如'best'）
        model: 模型
        optimizer: 优化器
        remove_old_checkpoints: 如果为True，在保存best checkpoint时删除其他所有checkpoint文件
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    save_file_path = os.path.join(save_path, 'epoch_{}.pth'.format(epoch))
    # 如果epoch是字符串（如'best'），直接使用；否则转换为整数
    if isinstance(epoch, str):
        epoch_value = epoch
    else:
        epoch_value = epoch + 1
    states = {
        'epoch': epoch_value,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    torch.save(states, save_file_path)
    
    # 如果保存的是best checkpoint，删除其他所有checkpoint文件
    if remove_old_checkpoints and epoch == 'best':
        import glob
        # 获取所有checkpoint文件
        checkpoint_files = glob.glob(os.path.join(save_path, 'epoch_*.pth'))
        # 删除除了best之外的所有checkpoint
        for checkpoint_file in checkpoint_files:
            if checkpoint_file != save_file_path:
                try:
                    os.remove(checkpoint_file)
                except OSError as e:
                    print(f"  删除checkpoint文件失败: {checkpoint_file}, 错误: {e}")