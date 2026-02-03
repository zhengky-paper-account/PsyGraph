"""
预计算SIMS数据集的BERT编码描述

将SIMS数据集的自然语言描述（vision_text_ch_max8.pkl和audio_text_ch.pkl）
使用BERT编码并保存到文件中，避免训练时实时编码（太慢）
"""

import os
import sys
import torch
import numpy as np
import pickle
from tqdm import tqdm

# 添加路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.bert import BertTextEncoder

def encode_text_with_bert(text, bert_encoder, max_length=8):
    """
    使用BERT编码文本
    
    Args:
        text: 原始文本字符串
        bert_encoder: BERT编码器
        max_length: 最大序列长度
    
    Returns:
        numpy array: 编码后的特征向量，形状为 (max_length, 768)
    """
    if not text or len(text.strip()) == 0:
        return np.zeros((max_length, 768), dtype=np.float32)
    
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
        encoded_features = bert_encoder(text_input)
    
    # 转换为numpy数组
    if isinstance(encoded_features, torch.Tensor):
        encoded_features = encoded_features.cpu().numpy()
    
    # 确保形状为 (seq_len, hidden_dim)
    if len(encoded_features.shape) == 3:
        encoded_features = encoded_features[0]  # 移除batch维度
    
    # 确保长度为max_length
    if encoded_features.shape[0] > max_length:
        encoded_features = encoded_features[:max_length]
    elif encoded_features.shape[0] < max_length:
        # 如果长度不足max_length，用零填充
        padding = np.zeros((max_length - encoded_features.shape[0], encoded_features.shape[1]), dtype=np.float32)
        encoded_features = np.concatenate([encoded_features, padding], axis=0)
    
    return encoded_features.astype(np.float32)

def precompute_sims_descriptions(
    vision_path='/share/home/zhengky/datasets/pkl汇总/sims/vision_text_ch_max8.pkl',
    audio_path='/share/home/zhengky/datasets/pkl汇总/sims/audio_text_ch.pkl',
    output_path='/share/home/zhengky/sims_descriptions_encoded.pkl',
    bert_pretrained='/share/home/zhengky/bert-base-chinese',
    batch_size=32,
    device='cuda' if torch.cuda.is_available() else 'cpu'
):
    """
    预计算SIMS数据集的BERT编码描述
    
    Args:
        vision_path: 视觉描述文件路径
        audio_path: 声学描述文件路径
        output_path: 输出文件路径
        bert_pretrained: BERT预训练模型路径
        batch_size: 批处理大小（用于加速）
        device: 设备（'cuda'或'cpu'）
    """
    print("=" * 80)
    print("SIMS数据集描述预编码")
    print("=" * 80)
    print(f"设备: {device}")
    print(f"BERT模型: {bert_pretrained}")
    print(f"输出路径: {output_path}")
    print()
    
    # 加载原始描述文件
    print("📂 加载原始描述文件...")
    vision_descriptions = {}
    audio_descriptions = {}
    
    if os.path.exists(vision_path):
        try:
            with open(vision_path, 'rb') as f:
                vision_data = pickle.load(f)
            for item in vision_data:
                if 'id' in item and 'raw_vision_text' in item:
                    vision_descriptions[item['id']] = item['raw_vision_text']
            print(f" 加载视觉描述: {len(vision_descriptions)} 个片段")
        except Exception as e:
            print(f" 加载视觉描述失败: {e}")
            return
    else:
        print(f" 视觉描述文件不存在: {vision_path}")
        return
    
    if os.path.exists(audio_path):
        try:
            with open(audio_path, 'rb') as f:
                audio_data = pickle.load(f)
            for item in audio_data:
                if 'id' in item and 'raw_audio_text' in item:
                    audio_descriptions[item['id']] = item['raw_audio_text']
            print(f" 加载声学描述: {len(audio_descriptions)} 个片段")
        except Exception as e:
            print(f" 加载声学描述失败: {e}")
            return
    else:
        print(f" 声学描述文件不存在: {audio_path}")
        return
    
    # 获取所有ID
    all_ids = set(vision_descriptions.keys()) | set(audio_descriptions.keys())
    print(f" 总共 {len(all_ids)} 个片段需要编码")
    print()
    
    # 初始化BERT编码器
    print("🤖 初始化BERT编码器...")
    try:
        bert_encoder = BertTextEncoder(use_finetune=False, transformers='bert', pretrained=bert_pretrained)
        bert_encoder = bert_encoder.to(device)
        bert_encoder.eval()
        print(" BERT编码器初始化完成")
    except Exception as e:
        print(f" BERT编码器初始化失败: {e}")
        return
    
    # 编码所有描述
    print()
    print("🔄 开始编码描述...")
    encoded_segments = []
    
    # 按批次处理以加速
    all_ids_list = sorted(list(all_ids))
    
    with torch.no_grad():
        for i in tqdm(range(0, len(all_ids_list), batch_size), desc="编码进度"):
            batch_ids = all_ids_list[i:i+batch_size]
            batch_vision_texts = [vision_descriptions.get(seg_id, '') for seg_id in batch_ids]
            batch_audio_texts = [audio_descriptions.get(seg_id, '') for seg_id in batch_ids]
            
            # 编码视觉描述
            batch_vision_encoded = []
            for text in batch_vision_texts:
                encoded = encode_text_with_bert(text, bert_encoder, max_length=8)
                batch_vision_encoded.append(encoded)
            
            # 编码声学描述
            batch_audio_encoded = []
            for text in batch_audio_texts:
                encoded = encode_text_with_bert(text, bert_encoder, max_length=8)
                batch_audio_encoded.append(encoded)
            
            # 编码所有描述（拼接后编码）
            batch_all_encoded = []
            for vision_text, audio_text in zip(batch_vision_texts, batch_audio_texts):
                all_text = f"{vision_text} {audio_text}".strip()
                encoded = encode_text_with_bert(all_text, bert_encoder, max_length=8)
                batch_all_encoded.append(encoded)
            
            # 保存编码结果
            for seg_id, vision_enc, audio_enc, all_enc in zip(batch_ids, batch_vision_encoded, batch_audio_encoded, batch_all_encoded):
                encoded_segments.append({
                    'id': seg_id,
                    'au_desc_encoded': vision_enc,  # AU描述编码（视觉）
                    'acoustic_desc_encoded': audio_enc,  # 声学描述编码
                    'all_desc_encoded': all_enc  # 所有描述编码
                })
    
    # 保存编码结果
    print()
    print("💾 保存编码结果...")
    output_data = {
        'segments': encoded_segments,
        'metadata': {
            'dataset': 'sims',
            'bert_model': bert_pretrained,
            'max_length': 8,
            'num_segments': len(encoded_segments),
            'encoding_dim': 768
        },
        'statistics': {
            'total_segments': len(encoded_segments),
            'has_vision_desc': sum(1 for seg in encoded_segments if seg['au_desc_encoded'].sum() > 0),
            'has_audio_desc': sum(1 for seg in encoded_segments if seg['acoustic_desc_encoded'].sum() > 0)
        }
    }
    
    try:
        with open(output_path, 'wb') as f:
            pickle.dump(output_data, f)
        print(f" 编码结果已保存到: {output_path}")
        print(f"   总片段数: {len(encoded_segments)}")
        print(f"   有视觉描述: {output_data['statistics']['has_vision_desc']}")
        print(f"   有声学描述: {output_data['statistics']['has_audio_desc']}")
    except Exception as e:
        print(f" 保存编码结果失败: {e}")
        return
    
    print()
    print("=" * 80)
    print(" 预编码完成！")
    print("=" * 80)
    print(f"现在可以在训练时使用预编码文件: {output_path}")
    print("修改 dataset.py 中的 encoded_descriptions_path 参数指向此文件即可")

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='预计算SIMS数据集的BERT编码描述')
    parser.add_argument('--vision_path', type=str, 
                       default='/share/home/zhengky/datasets/pkl汇总/sims/vision_text_ch_max8.pkl',
                       help='视觉描述文件路径')
    parser.add_argument('--audio_path', type=str,
                       default='/share/home/zhengky/datasets/pkl汇总/sims/audio_text_ch.pkl',
                       help='声学描述文件路径')
    parser.add_argument('--output_path', type=str,
                       default='/share/home/zhengky/sims_descriptions_encoded.pkl',
                       help='输出文件路径')
    parser.add_argument('--bert_pretrained', type=str,
                       default='/share/home/zhengky/bert-base-chinese',
                       help='BERT预训练模型路径')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批处理大小（默认: 32）')
    parser.add_argument('--device', type=str, default=None,
                       help='设备（默认: 自动选择）')
    
    args = parser.parse_args()
    
    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    
    precompute_sims_descriptions(
        vision_path=args.vision_path,
        audio_path=args.audio_path,
        output_path=args.output_path,
        bert_pretrained=args.bert_pretrained,
        batch_size=args.batch_size,
        device=device
    )

if __name__ == '__main__':
    main()

