'''
* @name: dataset.py
* @description: Dataset loading functions. Note: The code source references MMSA (https://github.com/thuiar/MMSA/tree/master).
'''

import logging
import pickle
import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader

__all__ = ['MMDataLoader']

logger = logging.getLogger('MSA')

class MMDataset(Dataset):
    def __init__(self, args, mode='train'):
        self.mode = mode
        self.args = args
        
        # 加载心理学数据（用于GNN或MoE）
        self.psychology_data = None
        self.bert_encoder = None
        self.id_to_segment = {}
        self.encoded_descriptions = None  # 预计算的描述编码（仅用于独立MoE）
        self.id_to_encoded = {}  # ID到编码的映射
        
        # 检查是否需要加载描述编码
        # 1. 使用独立MoE时需要描述编码
        # 2. 禁用心理学GNN和MoE时，也需要描述编码（用于增强原始特征）
        use_standalone_moe = getattr(self.args, 'use_psychology_moe', False) and not getattr(self.args, 'use_psychology_gnn', False)
        use_psychology_gnn = getattr(self.args, 'use_psychology_gnn', True)
        use_psychology_moe = getattr(self.args, 'use_psychology_moe', True)
        # 禁用GNN和MoE时，需要加载描述编码用于特征增强
        need_desc_encoding = use_standalone_moe or (not use_psychology_gnn and not use_psychology_moe)
        
        # 总是加载心理学数据（GNN和MoE都需要原始描述）
        self._load_psychology_data()
        
        # 如果需要描述编码（独立MoE或禁用GNN和MoE时）
        if need_desc_encoding:
            # 如果是SIMS数据集且禁用GNN和MoE，加载SIMS的自然语言描述
            if args.datasetName == 'sims' and not use_psychology_gnn and not use_psychology_moe:
                self._load_sims_natural_language_descriptions()
                # 如果加载了预编码文件，id_to_encoded已经在_load_sims_natural_language_descriptions中设置
                # 如果没有预编码文件，会加载原始文本并初始化BERT编码器
            else:
                # 其他情况：优先加载预计算的编码
                self._load_encoded_descriptions()
            
            # 如果没有预计算的编码且没有BERT编码器，才初始化BERT编码器（用于实时编码）
            if not hasattr(self, 'id_to_encoded') or self.id_to_encoded is None:
                if self.bert_encoder is None:
                    self._init_bert_encoder()
        else:
            # 只使用GNN时，不需要描述编码
            if hasattr(self.args, 'use_psychology_gnn') and self.args.use_psychology_gnn:
                print("️  只使用心理学GNN，跳过描述编码加载（GNN使用原始描述列表）")
        
        DATA_MAP = {
            'mosi': self.__init_mosi,
            'mosei': self.__init_mosei,
            'sims': self.__init_sims
        }
        DATA_MAP[args.datasetName]()
    
    def _load_psychology_data(self):
        """加载心理学数据文件（AU描述和声学特征）"""
        # 从args获取psychology_data_path，如果没有则使用默认路径
        psychology_path = getattr(self.args, 'psychology_data_path', '/share/home/zhengky/mosi_natural_language_features.pkl')
        if os.path.exists(psychology_path):
            try:
                with open(psychology_path, 'rb') as f:
                    self.psychology_data = pickle.load(f)
                # 创建ID到segment的映射
                if 'segments' in self.psychology_data:
                    self.id_to_segment = {seg['id']: seg for seg in self.psychology_data['segments']}
                print(f" 心理学数据加载成功: {len(self.id_to_segment)} 个片段 (路径: {psychology_path})")
            except Exception as e:
                print(f"  心理学数据加载失败: {e}")
                self.psychology_data = None
        else:
            print(f"  心理学数据文件不存在: {psychology_path}")
            self.psychology_data = None
    
    def _load_encoded_descriptions(self):
        """加载预计算的描述编码（如果存在）"""
        # 尝试从多个可能的路径加载预计算的编码
        possible_paths = [
            getattr(self.args, 'encoded_descriptions_path', None),
            '/share/home/zhengky/mosi_descriptions_encoded.pkl',
            os.path.join(os.path.dirname(getattr(self.args, 'psychology_data_path', '')), 'mosi_descriptions_encoded.pkl')
        ]
        
        for encoded_path in possible_paths:
            if encoded_path and os.path.exists(encoded_path):
                try:
                    with open(encoded_path, 'rb') as f:
                        self.encoded_descriptions = pickle.load(f)
                    # 创建ID到编码的映射
                    if 'segments' in self.encoded_descriptions:
                        self.id_to_encoded = {seg['id']: seg for seg in self.encoded_descriptions['segments']}
                    print(f" 加载预计算的描述编码: {len(self.id_to_encoded)} 个片段 (路径: {encoded_path})")
                    return
                except Exception as e:
                    print(f"  加载预计算的描述编码失败: {e}")
                    continue
        
        print("️  未找到预计算的描述编码，将使用实时编码（较慢）")
        print("   提示：运行 python core/precompute_descriptions.py 可以预计算编码以加速训练")
    
    def _load_sims_natural_language_descriptions(self):
        """加载SIMS数据集的自然语言描述（vision_text_ch_max8.pkl和audio_text_ch.pkl）"""
        # 优先尝试加载预编码的描述（如果存在）
        sims_encoded_paths = [
            '/share/home/zhengky/sims_descriptions_encoded.pkl',
            getattr(self.args, 'encoded_descriptions_path', None),
        ]
        
        # 尝试加载预编码文件
        for encoded_path in sims_encoded_paths:
            if encoded_path and os.path.exists(encoded_path):
                try:
                    with open(encoded_path, 'rb') as f:
                        encoded_data = pickle.load(f)
                    # 创建ID到编码的映射
                    if 'segments' in encoded_data:
                        self.id_to_encoded = {seg['id']: seg for seg in encoded_data['segments']}
                        print(f" 加载SIMS预编码描述: {len(self.id_to_encoded)} 个片段 (路径: {encoded_path})")
                        print("   将使用预编码描述，无需实时编码（快速）")
                        return  # 如果成功加载预编码，直接返回，不需要加载原始文本
                    elif isinstance(encoded_data, dict) and 'id' in list(encoded_data.values())[0] if encoded_data else False:
                        # 如果格式不同，尝试直接使用
                        self.id_to_encoded = encoded_data
                        print(f" 加载SIMS预编码描述: {len(self.id_to_encoded)} 个片段 (路径: {encoded_path})")
                        return
                except Exception as e:
                    print(f"  加载SIMS预编码描述失败: {e}，将使用实时编码")
                    continue
        
        # 如果没有预编码文件，加载原始文本（用于实时编码）
        print("️  未找到SIMS预编码描述，将加载原始文本并实时编码（较慢）")
        print("   提示：运行 python core/precompute_sims_descriptions.py 可以预计算编码以加速训练")
        
        vision_path = '/share/home/zhengky/datasets/pkl汇总/sims/vision_text_ch_max8.pkl'
        audio_path = '/share/home/zhengky/datasets/pkl汇总/sims/audio_text_ch.pkl'
        
        self.sims_vision_descriptions = {}
        self.sims_audio_descriptions = {}
        
        # 加载视觉描述
        if os.path.exists(vision_path):
            try:
                with open(vision_path, 'rb') as f:
                    vision_data = pickle.load(f)
                for item in vision_data:
                    if 'id' in item and 'raw_vision_text' in item:
                        self.sims_vision_descriptions[item['id']] = item['raw_vision_text']
                print(f" 加载SIMS视觉描述: {len(self.sims_vision_descriptions)} 个片段")
            except Exception as e:
                print(f"  加载SIMS视觉描述失败: {e}")
        
        # 加载声学描述
        if os.path.exists(audio_path):
            try:
                with open(audio_path, 'rb') as f:
                    audio_data = pickle.load(f)
                for item in audio_data:
                    if 'id' in item and 'raw_audio_text' in item:
                        self.sims_audio_descriptions[item['id']] = item['raw_audio_text']
                print(f" 加载SIMS声学描述: {len(self.sims_audio_descriptions)} 个片段")
            except Exception as e:
                print(f"  加载SIMS声学描述失败: {e}")
        
        # 初始化BERT编码器（如果还没有初始化）
        if self.bert_encoder is None:
            self._init_bert_encoder()
    
    def _init_bert_encoder(self):
        """初始化Bert编码器（用于编码自然语言描述，仅在未找到预计算编码时使用）"""
        if self.bert_encoder is None and self.encoded_descriptions is None:
            try:
                from models.bert import BertTextEncoder
                pretrained = getattr(self.args, 'bert_pretrained', '/share/home/zhengky/bert-base-chinese')
                self.bert_encoder = BertTextEncoder(use_finetune=False, transformers='bert', pretrained=pretrained)
                self.bert_encoder.eval()
                # 确保在CPU上运行，因为数据加载时可能还没有GPU
                self.bert_encoder = self.bert_encoder.cpu()
                print(f" Bert编码器初始化成功: {pretrained}")
            except Exception as e:
                print(f"  Bert编码器初始化失败: {e}")
                self.bert_encoder = None
    
    def _encode_text_with_bert(self, text):
        """
        直接使用Bert编码原始文本字符串
        
        Args:
            text: 原始文本字符串，例如 "说话人做出如下表情: 扬起上唇, 低眉, ..."
        
        Returns:
            numpy array: 编码后的特征向量，形状为 (seq_len, hidden_dim)，默认(8, 768)
        """
        if self.bert_encoder is None:
            return np.zeros((8, 768), dtype=np.float32)
        
        if not text or len(text.strip()) == 0:
            return np.zeros((8, 768), dtype=np.float32)
        
        # 直接使用原始文本，不进行任何提取或解析
        # 使用tokenizer编码文本
        tokenizer = self.bert_encoder.get_tokenizer()
        encoded = tokenizer(text, 
                           padding='max_length', 
                           max_length=8,
                           truncation=True, 
                           return_tensors='pt')
        
        # 准备输入格式 (1, 3, seq_len): [input_ids, attention_mask, token_type_ids]
        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']
        token_type_ids = torch.zeros_like(input_ids)
        
        text_input = torch.stack([input_ids.squeeze(0), attention_mask.squeeze(0), token_type_ids.squeeze(0)], dim=0).unsqueeze(0)
        
        # 使用Bert编码
        with torch.no_grad():
            encoded_features = self.bert_encoder(text_input)
        
        # 转换为numpy数组
        if isinstance(encoded_features, torch.Tensor):
            encoded_features = encoded_features.cpu().numpy()
        
        # 确保形状为 (seq_len, hidden_dim)
        if len(encoded_features.shape) == 3:
            encoded_features = encoded_features[0]  # 移除batch维度
        
        # 确保长度为8
        if encoded_features.shape[0] > 8:
            encoded_features = encoded_features[:8]
        elif encoded_features.shape[0] < 8:
            # 如果长度不足8，用零填充
            padding = np.zeros((8 - encoded_features.shape[0], encoded_features.shape[1]), dtype=np.float32)
            encoded_features = np.concatenate([encoded_features, padding], axis=0)
        
        return encoded_features.astype(np.float32)
    
    def _encode_descriptions_with_bert(self, descriptions):
        """
        使用Bert编码描述文本列表
        
        Args:
            descriptions: 描述文本列表，例如 ['raise upper lid', 'raise upper lip']
        
        Returns:
            numpy array: 编码后的特征向量，形状为 (seq_len, hidden_dim)，默认(8, 768)
        """
        if self.bert_encoder is None:
            return np.zeros((8, 768), dtype=np.float32)
        
        if not descriptions or len(descriptions) == 0:
            return np.zeros((8, 768), dtype=np.float32)
        
        # 将描述列表合并为一个文本字符串
        # 使用逗号和空格分隔，让BERT更容易区分不同的描述
        # 例如: "raise upper lid, raise upper lip, lower brow"
        text = ', '.join(descriptions)
        
        # 使用tokenizer编码文本
        tokenizer = self.bert_encoder.get_tokenizer()
        encoded = tokenizer(text, 
                           padding='max_length', 
                           max_length=8,
                           truncation=True, 
                           return_tensors='pt')
        
        # 准备输入格式 (1, 3, seq_len): [input_ids, attention_mask, token_type_ids]
        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']
        token_type_ids = torch.zeros_like(input_ids)
        
        text_input = torch.stack([input_ids.squeeze(0), attention_mask.squeeze(0), token_type_ids.squeeze(0)], dim=0).unsqueeze(0)
        
        # 使用Bert编码
        with torch.no_grad():
            features = self.bert_encoder(text_input)
        
        # features形状为 (1, seq_len, hidden_dim)，squeeze后为 (seq_len, hidden_dim)
        features = features.squeeze(0).cpu().numpy().astype(np.float32)
        
        # 确保形状为 (8, 768)
        if features.shape[0] < 8:
            padding = np.zeros((8 - features.shape[0], features.shape[1]), dtype=np.float32)
            features = np.concatenate([features, padding], axis=0)
        elif features.shape[0] > 8:
            features = features[:8]
        
        if features.shape[1] < 768:
            padding = np.zeros((features.shape[0], 768 - features.shape[1]), dtype=np.float32)
            features = np.concatenate([features, padding], axis=1)
        elif features.shape[1] > 768:
            features = features[:, :768]
        
        return features

    def __init_mosi(self):
        with open(self.args.dataPath, 'rb') as f:
            data = pickle.load(f)

        self.args.use_bert = True
        self.args.need_truncated = True
        self.args.need_data_aligned = True

        if self.args.use_bert:
            self.text = data[self.mode]['text_bert'].astype(np.float32)
        else:
            self.text = data[self.mode]['text'].astype(np.float32)
     
        self.vision = data[self.mode]['vision'].astype(np.float32)
        self.audio = data[self.mode]['audio'].astype(np.float32)
        self.audio_text = data[self.mode]['audio_text'].astype(np.float32)
        self.vision_text = data[self.mode]['vision_text'].astype(np.float32)

        self.rawText = data[self.mode]['raw_text']
        self.ids = data[self.mode]['id']
        self.labels = {
            'M': data[self.mode][self.args.train_mode+'_labels'].astype(np.float32)
        }
        if self.args.datasetName == 'sims':
            for m in "TAV":
                self.labels[m] = data[self.mode][self.args.train_mode+'_labels_'+m]

        logger.info(f"{self.mode} samples: {self.labels['M'].shape}")

        if not self.args.need_data_aligned:
            self.audio_lengths = data[self.mode]['audio_lengths']
            self.vision_lengths = data[self.mode]['vision_lengths']
        self.audio[self.audio == -np.inf] = 0

        if self.args.need_truncated:
            self.__truncated()

    def __init_mosei(self):
        return self.__init_mosi()

    def __init_sims(self):
        return self.__init_mosi()

    def __truncated(self):
        # NOTE: Here for dataset we manually cut the input into specific length.
        def Truncated(modal_features, length):
            if length == modal_features.shape[1]:
                return modal_features
            truncated_feature = []
            padding = np.array([0 for i in range(modal_features.shape[2])])
            for instance in modal_features:
                for index in range(modal_features.shape[1]):
                    if((instance[index] == padding).all()):
                        if(index + length >= modal_features.shape[1]):
                            truncated_feature.append(instance[index:index+length])
                            break
                    else:                        
                        truncated_feature.append(instance[index:index+length])
                        break
            truncated_feature = np.array(truncated_feature)
            return truncated_feature
                       
        text_length, audio_length, video_length = self.args.seq_lens

        audio_length, video_length =[50,50] 
        self.vision = Truncated(self.vision, video_length)
        # self.text = Truncated(self.text, text_length)
        self.audio = Truncated(self.audio, audio_length)

    def __len__(self):
        return len(self.labels['M'])
    
    def add_samples(self, samples_data):
        """
        动态添加样本到训练集
        
        Args:
            samples_data: 字典，包含要添加的样本数据
                - text: numpy array
                - audio: numpy array
                - vision: numpy array
                - audio_text: numpy array
                - vision_text: numpy array
                - rawText: list
                - ids: list
                - labels: dict
        """
        if self.mode != 'train':
            raise ValueError("只能向训练集添加样本")
        
        # 添加新样本到现有数据
        self.text = np.concatenate([self.text, samples_data['text']], axis=0)
        self.audio = np.concatenate([self.audio, samples_data['audio']], axis=0)
        self.vision = np.concatenate([self.vision, samples_data['vision']], axis=0)
        self.audio_text = np.concatenate([self.audio_text, samples_data['audio_text']], axis=0)
        self.vision_text = np.concatenate([self.vision_text, samples_data['vision_text']], axis=0)
        
        # 处理 rawText 和 ids（可能是列表或 numpy 数组）
        if isinstance(self.rawText, np.ndarray):
            self.rawText = self.rawText.tolist()
        if isinstance(self.ids, np.ndarray):
            self.ids = self.ids.tolist()
        
        self.rawText.extend(samples_data['rawText'])
        self.ids.extend(samples_data['ids'])
        
        # 添加标签（确保维度一致）
        for key in self.labels.keys():
            existing_labels = self.labels[key]
            new_labels = samples_data['labels'][key]
            
            # 确保两个数组都是1维的
            if existing_labels.ndim > 1:
                existing_labels = existing_labels.flatten()
            if new_labels.ndim > 1:
                new_labels = new_labels.flatten()
            elif new_labels.ndim == 0:
                new_labels = np.array([new_labels])
            
            # 确保形状一致
            if existing_labels.ndim == 1 and new_labels.ndim == 1:
                self.labels[key] = np.concatenate([existing_labels, new_labels], axis=0)
            else:
                # 如果维度仍然不匹配，尝试展平
                existing_labels = existing_labels.flatten()
                new_labels = new_labels.flatten()
                self.labels[key] = np.concatenate([existing_labels, new_labels], axis=0)
        
        logger.info(f"添加了 {len(samples_data['ids'])} 个困难样本到训练集，当前训练集大小: {len(self.labels['M'])}")

    def get_seq_len(self):
        if self.args.use_bert:
            return (self.text.shape[2], self.audio.shape[1], self.vision.shape[1])
        else:
            return (self.text.shape[1], self.audio.shape[1], self.vision.shape[1])

    def get_feature_dim(self):
        return self.text.shape[2], self.audio.shape[2], self.vision.shape[2]

    def __getitem__(self, index):
        # 获取心理学特征（AU描述和声学特征）
        au_descriptions = []
        acoustic_features = {}
        acoustic_descriptions = []  # 声学特征的自然语言描述
        all_descriptions = []  # 所有特征的自然语言描述
        
        sample_id = self.ids[index]
        
        if self.psychology_data is not None and sample_id in self.id_to_segment:
            segment = self.id_to_segment[sample_id]
            au_descriptions = segment.get('au_descriptions', [])
            acoustic_features = segment.get('acoustic_features', {})
            
            # 获取声学特征的自然语言描述
            acoustic_descriptions = segment.get('acoustic_descriptions', [])
            if not acoustic_descriptions and acoustic_features:
                # 如果没有acoustic_descriptions，从acoustic_features生成描述
                # 将特征名和值转换为自然语言描述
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
        
        # 获取描述编码（仅当使用独立MoE时需要）
        # 如果只使用心理学GNN，不需要描述编码，返回None
        acoustic_desc_encoded = None
        au_desc_encoded = None
        all_desc_encoded = None
        
        # 检查是否需要描述编码
        use_standalone_moe = getattr(self.args, 'use_psychology_moe', False) and not getattr(self.args, 'use_psychology_gnn', False)
        use_psychology_gnn = getattr(self.args, 'use_psychology_gnn', True)
        use_psychology_moe = getattr(self.args, 'use_psychology_moe', True)
        # 禁用GNN和MoE时，需要描述编码用于特征增强
        need_desc_encoding = use_standalone_moe or (not use_psychology_gnn and not use_psychology_moe)
        
        if need_desc_encoding:
            # 如果禁用GNN和MoE且是SIMS数据集，使用SIMS的自然语言描述
            if self.args.datasetName == 'sims' and not use_psychology_gnn and not use_psychology_moe:
                # 优先使用预编码的描述（如果存在）
                if hasattr(self, 'id_to_encoded') and sample_id in self.id_to_encoded:
                    # 从预编码文件中获取
                    encoded_segment = self.id_to_encoded[sample_id]
                    acoustic_desc_encoded = encoded_segment.get('acoustic_desc_encoded', np.zeros((8, 768), dtype=np.float32))
                    au_desc_encoded = encoded_segment.get('au_desc_encoded', np.zeros((8, 768), dtype=np.float32))
                    all_desc_encoded = encoded_segment.get('all_desc_encoded', np.zeros((8, 768), dtype=np.float32))
                else:
                    # 如果没有预编码，使用原始文本并实时编码（较慢）
                    vision_desc_text = getattr(self, 'sims_vision_descriptions', {}).get(sample_id, '')
                    audio_desc_text = getattr(self, 'sims_audio_descriptions', {}).get(sample_id, '')
                    
                    # 直接使用BERT编码原始文本
                    if self.bert_encoder is not None:
                        # 编码声学特征描述（原始文本）
                        if audio_desc_text:
                            acoustic_desc_encoded = self._encode_text_with_bert(audio_desc_text)
                        else:
                            acoustic_desc_encoded = np.zeros((8, 768), dtype=np.float32)
                        
                        # 编码AU特征描述（原始文本）
                        if vision_desc_text:
                            au_desc_encoded = self._encode_text_with_bert(vision_desc_text)
                        else:
                            au_desc_encoded = np.zeros((8, 768), dtype=np.float32)
                        
                        # 编码所有特征描述（拼接原始文本）
                        if vision_desc_text or audio_desc_text:
                            all_desc_text = f"{vision_desc_text} {audio_desc_text}".strip()
                            all_desc_encoded = self._encode_text_with_bert(all_desc_text)
                        else:
                            all_desc_encoded = np.zeros((8, 768), dtype=np.float32)
                    else:
                        # 如果没有编码器，使用零向量
                        acoustic_desc_encoded = np.zeros((8, 768), dtype=np.float32)
                        au_desc_encoded = np.zeros((8, 768), dtype=np.float32)
                        all_desc_encoded = np.zeros((8, 768), dtype=np.float32)
            else:
                # 其他情况：使用预计算的编码或实时编码
                if sample_id in self.id_to_encoded:
                    # 使用预计算的编码（快速）
                    encoded_segment = self.id_to_encoded[sample_id]
                    acoustic_desc_encoded = encoded_segment.get('acoustic_desc_encoded', np.zeros((8, 768), dtype=np.float32))
                    au_desc_encoded = encoded_segment.get('au_desc_encoded', np.zeros((8, 768), dtype=np.float32))
                    all_desc_encoded = encoded_segment.get('all_desc_encoded', np.zeros((8, 768), dtype=np.float32))
                elif self.bert_encoder is not None:
                    # 实时编码（较慢，仅在未找到预计算编码时使用）
                    # 编码声学特征描述
                    if acoustic_descriptions:
                        acoustic_desc_encoded = self._encode_descriptions_with_bert(acoustic_descriptions)
                    else:
                        acoustic_desc_encoded = np.zeros((8, 768), dtype=np.float32)
                    
                    # 编码AU特征描述
                    if au_descriptions:
                        au_desc_encoded = self._encode_descriptions_with_bert(au_descriptions)
                    else:
                        au_desc_encoded = np.zeros((8, 768), dtype=np.float32)
                    
                    # 编码所有特征描述
                    if all_descriptions:
                        all_desc_encoded = self._encode_descriptions_with_bert(all_descriptions)
                    else:
                        all_desc_encoded = np.zeros((8, 768), dtype=np.float32)
                else:
                    # 如果没有编码器也没有预计算编码，使用零向量
                    acoustic_desc_encoded = np.zeros((8, 768), dtype=np.float32)
                    au_desc_encoded = np.zeros((8, 768), dtype=np.float32)
                    all_desc_encoded = np.zeros((8, 768), dtype=np.float32)
        
        sample = {
            'raw_text': self.rawText[index],
            'text': torch.Tensor(self.text[index]), 
            'audio': torch.Tensor(self.audio[index]),
            'vision': torch.Tensor(self.vision[index]),
            'vision_text':torch.Tensor(self.vision_text[index]),
            'audio_text':torch.Tensor(self.audio_text[index]),
            'index': index,
            'id': sample_id,
            'labels': {k: torch.Tensor(v[index].reshape(-1)) for k, v in self.labels.items()},
            'au_descriptions': au_descriptions,
            'acoustic_features': acoustic_features,
            # 添加编码后的描述（用于MoE）
            'acoustic_desc_encoded': torch.Tensor(acoustic_desc_encoded) if acoustic_desc_encoded is not None else None,
            'au_desc_encoded': torch.Tensor(au_desc_encoded) if au_desc_encoded is not None else None,
            'all_desc_encoded': torch.Tensor(all_desc_encoded) if all_desc_encoded is not None else None
        } 
        if not self.args.need_data_aligned:
            sample['audio_lengths'] = self.audio_lengths[index]
            sample['vision_lengths'] = self.vision_lengths[index]
        return sample

def custom_collate_fn(batch):
    """自定义collate函数，处理心理学特征（AU描述和声学特征）和描述编码"""
    collated = {}
    
    # 处理tensor类型的字段
    for key in ['text', 'audio', 'vision', 'vision_text', 'audio_text']:
        if key in batch[0]:
            collated[key] = torch.stack([item[key] for item in batch])
    
    # 处理标量字段
    collated['index'] = torch.tensor([item['index'] for item in batch])
    collated['id'] = [item['id'] for item in batch]
    collated['raw_text'] = [item['raw_text'] for item in batch]
    
    # 处理labels字典
    collated['labels'] = {}
    for key in batch[0]['labels'].keys():
        collated['labels'][key] = torch.stack([item['labels'][key] for item in batch])
    
    # 处理心理学特征（保持为列表，每个batch样本一个）
    if 'au_descriptions' in batch[0]:
        collated['au_descriptions'] = [item['au_descriptions'] for item in batch]
    if 'acoustic_features' in batch[0]:
        collated['acoustic_features'] = [item['acoustic_features'] for item in batch]
    
    # 处理描述编码（tensor类型）
    # 确保即使描述编码为None，也会在collated字典中设置键
    if 'acoustic_desc_encoded' in batch[0]:
        # 检查所有样本的描述编码是否都不为None
        all_have_desc = all(item.get('acoustic_desc_encoded') is not None for item in batch)
        if all_have_desc:
            collated['acoustic_desc_encoded'] = torch.stack([item['acoustic_desc_encoded'] for item in batch])
        else:
            collated['acoustic_desc_encoded'] = None
    else:
        collated['acoustic_desc_encoded'] = None
    
    if 'au_desc_encoded' in batch[0]:
        all_have_desc = all(item.get('au_desc_encoded') is not None for item in batch)
        if all_have_desc:
            collated['au_desc_encoded'] = torch.stack([item['au_desc_encoded'] for item in batch])
        else:
            collated['au_desc_encoded'] = None
    else:
        collated['au_desc_encoded'] = None
    
    if 'all_desc_encoded' in batch[0]:
        all_have_desc = all(item.get('all_desc_encoded') is not None for item in batch)
        if all_have_desc:
            collated['all_desc_encoded'] = torch.stack([item['all_desc_encoded'] for item in batch])
        else:
            collated['all_desc_encoded'] = None
    else:
        collated['all_desc_encoded'] = None
    
    # 处理可选的长度字段
    if 'audio_lengths' in batch[0]:
        collated['audio_lengths'] = [item['audio_lengths'] for item in batch]
    if 'vision_lengths' in batch[0]:
        collated['vision_lengths'] = [item['vision_lengths'] for item in batch]
    
    return collated

def MMDataLoader(args):
    datasets = {
        'train': MMDataset(args, mode='train'),
        'valid': MMDataset(args, mode='valid'),
        'test': MMDataset(args, mode='test')
    }

    if 'seq_lens' in args:
        args.seq_lens = datasets['train'].get_seq_len() 

    dataLoader = {
        ds: DataLoader(datasets[ds],
                       batch_size=args.batch_size,
                       num_workers=args.num_workers,
                       shuffle=(ds == 'train'),
                       collate_fn=custom_collate_fn)
        for ds in datasets.keys()
    }
    
    return dataLoader