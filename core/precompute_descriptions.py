"""
预计算描述编码脚本
将自然语言描述编码为BERT特征并保存，避免在训练时重复编码
"""

import pickle
import numpy as np
import torch
import os
import sys
import argparse
from tqdm import tqdm

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.bert import BertTextEncoder

def encode_descriptions_with_bert(bert_encoder, descriptions, max_length=8):
    """
    使用Bert编码描述文本列表
    
    Args:
        bert_encoder: BertTextEncoder实例
        descriptions: 描述文本列表
        max_length: 最大序列长度
    
    Returns:
        numpy array: 编码后的特征向量，形状为 (max_length, 768)
    """
    if not descriptions or len(descriptions) == 0:
        return np.zeros((max_length, 768), dtype=np.float32)
    
    # 将描述列表合并为一个文本字符串
    # 使用逗号和空格分隔，让BERT更容易区分不同的描述
    # 例如: "raise upper lid, raise upper lip, lower brow"
    text = ', '.join(descriptions)
    
    # 使用tokenizer编码文本
    tokenizer = bert_encoder.get_tokenizer()
    encoded = tokenizer(text, 
                       padding='max_length', 
                       max_length=max_length,
                       truncation=True, 
                       return_tensors='pt')
    
    # 准备输入格式 (1, 3, seq_len): [input_ids, attention_mask, token_type_ids]
    input_ids = encoded['input_ids']
    attention_mask = encoded['attention_mask']
    token_type_ids = torch.zeros_like(input_ids)
    
    text_input = torch.stack([input_ids.squeeze(0), attention_mask.squeeze(0), token_type_ids.squeeze(0)], dim=0).unsqueeze(0)
    
    # 使用Bert编码
    with torch.no_grad():
        features = bert_encoder(text_input)
    
    # features形状为 (1, seq_len, hidden_dim)，squeeze后为 (seq_len, hidden_dim)
    features = features.squeeze(0).cpu().numpy().astype(np.float32)
    
    # 确保形状为 (max_length, 768)
    if features.shape[0] < max_length:
        padding = np.zeros((max_length - features.shape[0], features.shape[1]), dtype=np.float32)
        features = np.concatenate([features, padding], axis=0)
    elif features.shape[0] > max_length:
        features = features[:max_length]
    
    if features.shape[1] < 768:
        padding = np.zeros((features.shape[0], 768 - features.shape[1]), dtype=np.float32)
        features = np.concatenate([features, padding], axis=1)
    elif features.shape[1] > 768:
        features = features[:, :768]
    
    return features

def precompute_descriptions(psychology_data_path, output_path, bert_pretrained='/share/home/zhengky/bert-base-chinese'):
    """
    预计算所有描述编码
    
    Args:
        psychology_data_path: 心理学数据文件路径
        output_path: 输出文件路径（保存编码后的数据）
        bert_pretrained: BERT模型路径
    """
    print(f"加载心理学数据: {psychology_data_path}")
    with open(psychology_data_path, 'rb') as f:
        psychology_data = pickle.load(f)
    
    print(f"初始化BERT编码器: {bert_pretrained}")
    bert_encoder = BertTextEncoder(use_finetune=False, transformers='bert', pretrained=bert_pretrained)
    bert_encoder.eval()
    bert_encoder = bert_encoder.cpu()  # 在CPU上编码，避免占用GPU
    
    segments = psychology_data.get('segments', [])
    print(f"共 {len(segments)} 个片段需要编码")
    
    # 存储编码结果
    encoded_data = {
        'segments': []
    }
    
    for segment in tqdm(segments, desc="编码描述"):
        segment_id = segment.get('id')
        au_descriptions = segment.get('au_descriptions', [])
        acoustic_features = segment.get('acoustic_features', {})
        
        # 获取声学特征的自然语言描述
        acoustic_descriptions = segment.get('acoustic_descriptions', [])
        if not acoustic_descriptions and acoustic_features:
            # 从acoustic_features生成描述
            acoustic_descriptions = []
            for feat_name, feat_value in acoustic_features.items():
                if isinstance(feat_value, (int, float)):
                    # 数值：生成 "特征名 is 数值"
                    acoustic_descriptions.append(f"{feat_name} is {feat_value:.3f}")
                elif isinstance(feat_value, str):
                    # 字符串（如 'high', 'normal', 'low'）：生成 "特征名 is 值"
                    acoustic_descriptions.append(f"{feat_name} is {feat_value}")
                else:
                    # 其他类型：只用特征名
                    acoustic_descriptions.append(f"{feat_name}")
        
        # 组合所有特征的自然语言描述
        all_descriptions = au_descriptions + acoustic_descriptions
        
        # 编码三种描述
        acoustic_desc_encoded = encode_descriptions_with_bert(bert_encoder, acoustic_descriptions)
        au_desc_encoded = encode_descriptions_with_bert(bert_encoder, au_descriptions)
        all_desc_encoded = encode_descriptions_with_bert(bert_encoder, all_descriptions)
        
        # 保存编码结果
        encoded_segment = {
            'id': segment_id,
            'acoustic_desc_encoded': acoustic_desc_encoded,
            'au_desc_encoded': au_desc_encoded,
            'all_desc_encoded': all_desc_encoded
        }
        encoded_data['segments'].append(encoded_segment)
    
    # 保存编码后的数据
    print(f"保存编码结果到: {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(encoded_data, f)
    
    print(f" 预计算完成！共编码 {len(encoded_data['segments'])} 个片段")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='预计算描述编码')
    parser.add_argument('--psychology_data_path', type=str, 
                       default='/share/home/zhengky/mosi_natural_language_features.pkl',
                       help='心理学数据文件路径')
    parser.add_argument('--output_path', type=str,
                       default='/share/home/zhengky/mosi_descriptions_encoded.pkl',
                       help='输出文件路径')
    parser.add_argument('--bert_pretrained', type=str,
                       default='/share/home/zhengky/bert-base-chinese',
                       help='BERT模型路径')
    
    args = parser.parse_args()
    
    precompute_descriptions(args.psychology_data_path, args.output_path, args.bert_pretrained)

