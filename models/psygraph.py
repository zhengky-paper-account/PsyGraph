'''
Psy-Graph: A framework leveraging psychological priors to guide facial and acoustic feature interactions
'''

import torch
from torch import nn
from .fusion_layers import Transformer, CrossTransformer, FusionEncoder
from .bert import BertTextEncoder
from einops import repeat
import torch.nn.functional as F
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from psychology_informed_gnn import PsychologyInformedGNNModule
except ImportError:
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models'))
        from psychology_informed_gnn import PsychologyInformedGNNModule
    except ImportError:
        PsychologyInformedGNNModule = None
        print("Warning: PsychologyInformedGNNModule import failed, psychology module will be disabled")

class PsyGraph(nn.Module):
    """
    Psy-Graph: A framework leveraging psychological priors to guide facial and acoustic feature interactions.
    """
    def __init__(self, dataset, MFU_depth=3, fusion_layer_depth=2, bert_pretrained='/share/home/zhengky/bert-base-chinese',
                 use_psychology_gnn=True, psychology_prior_path='/share/home/zhengky/psychology_prior_data_bert.pkl',
                 use_psychology_moe=False, moe_top_k=2, moe_hidden_dim=256,
                 psychology_trainable=True, router_warmup_epochs=10, expert_warmup_epochs=5, num_aus=8):
        super(PsyGraph, self).__init__()

        self.h_minor = nn.Parameter(torch.ones(1, 8, 128))
        
        self.router_warmup_epochs = router_warmup_epochs
        self.expert_warmup_epochs = expert_warmup_epochs
        self.current_epoch = 0

        self.bertmodel = BertTextEncoder(use_finetune=True, transformers='bert', pretrained=bert_pretrained)

        self.use_psychology_gnn = use_psychology_gnn
        self.num_aus = num_aus
        self.psychology_module = None
        
        self.desc_proj_audio = nn.Linear(768, 128)
        self.desc_proj_visual = nn.Linear(768, 128)
        self.desc_proj_text = nn.Linear(768, 128)
        
        self.use_psychology_moe_standalone = use_psychology_moe
        self.interaction_moe = None
        if self.use_psychology_moe_standalone:
            from models.interaction_aware_moe import InteractionAwareMoE
            self.interaction_moe = InteractionAwareMoE(
                hidden_dim=768,
                expert_hidden_dim=moe_hidden_dim,
                embedding_dim=128,
                num_expert_layers=2,
                router_hidden_dim=moe_hidden_dim,
                num_router_layers=2,
                dropout=0.1,
                temperature=1.0,
                use_hinge_for_synergy=True,
                synergy_margin=1.0,
                use_prior_bias=True,
                prior_bias_weight=0.01
            )
        
        if self.use_psychology_gnn:
            try:
                from models.psychology_informed_gnn import PsychologyInformedGNNModule
                self.psychology_module = PsychologyInformedGNNModule(
                    hidden_dim=128,
                    edge_feature_dim=64,
                    feature_dim=768,
                    max_seq_len=8,
                    num_nodes=28,
                    prior_data_path=psychology_prior_path,
                    dropout=0.40,
                    use_hop_diffusion=True,
                    max_hop=2,
                    trainable=psychology_trainable,
                    use_psychology_moe=use_psychology_moe,
                    moe_top_k=moe_top_k,
                    moe_hidden_dim=moe_hidden_dim,
                    expert_warmup_epochs=expert_warmup_epochs,
                    num_aus=num_aus,
                    use_gated_aggregation=False
                )
            except ImportError as e:
                print(f"Warning: Psychology GNN module import failed: {e}")
                self.psychology_module = None
                self.use_psychology_gnn = False

        if dataset == 'mosi':
            self.proj_l0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(5, 128)
            self.proj_v0 = nn.Linear(20, 128)
            self.proj_al0 = nn.Linear(768, 128)
            self.proj_vl0 = nn.Linear(768, 128)
        elif dataset == 'mosei':
            self.proj_l0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(74, 128)
            self.proj_v0 = nn.Linear(35, 128)
            self.proj_al0 = nn.Linear(768, 128)
            self.proj_vl0 = nn.Linear(768, 128)
        elif dataset == 'sims':
            self.proj_l0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(33, 128)
            self.proj_v0 = nn.Linear(709, 128)
            self.proj_al0 = nn.Linear(768, 128)
            self.proj_vl0 = nn.Linear(768, 128)
        else:
            assert False, "DatasetName must be mosi, mosei or sims."

        self.proj_l = Transformer(num_frames=50, save_hidden=False, token_len=8, dim=128, depth=1, heads=8, mlp_dim=128)
        self.proj_a = Transformer(num_frames=50, save_hidden=False, token_len=8, dim=128, depth=1, heads=8, mlp_dim=128)
        self.proj_v = Transformer(num_frames=50, save_hidden=False, token_len=8, dim=128, depth=1, heads=8, mlp_dim=128)
        self.proj_al = Transformer(num_frames=50, save_hidden=False, token_len=8, dim=128, depth=1, heads=8, mlp_dim=128)
        self.proj_vl = Transformer(num_frames=50, save_hidden=False, token_len=8, dim=128, depth=1, heads=8, mlp_dim=128)

        self.text_encoder = Transformer(num_frames=8, save_hidden=True, token_len=None, dim=128, depth=MFU_depth-1, heads=8, mlp_dim=128)
        self.fusion_encoder = FusionEncoder(dim=128, depth=MFU_depth, heads=8, dim_head=16, dropout=0.)
        self.fusion_layer = CrossTransformer(source_num_frames=8, tgt_num_frames=8, dim=128, depth=fusion_layer_depth, heads=8, mlp_dim=128)
        self.fusion_layer_concat = nn.Linear(128+128, 128)
        self.fusion_layer_add = nn.Linear(128, 128)

        self.vvtfusion_dropout = nn.Dropout(p=0.1)
        self.vvtfusion_layer = nn.Linear(128+128, 128)

        self.aatfusion_dropout = nn.Dropout(p=0.1)
        self.aatfusion_layer = nn.Linear(128+128, 128)

        self.avttfusion_dropout = nn.Dropout(p=0.0)
        self.avttfusion_layer = nn.Linear(128+128+128, 128)
        self.avttfusion_layer_enhanced = nn.Linear(128+128, 128)
        self.cls_head = nn.Sequential(
            nn.Linear(128, 1)
        )
    
    def set_epoch(self, epoch):
        """Set current epoch for expert warmup and router warmup"""
        self.current_epoch = epoch
        if self.use_psychology_gnn and self.psychology_module is not None:
            self.psychology_module.set_epoch(epoch)

    def forward(self, x_visual, x_audio, x_text, audio_text, vision_text,
                au_descriptions_list=None, acoustic_features_list=None, valence_labels=None,
                acoustic_desc_encoded=None, au_desc_encoded=None, all_desc_encoded=None):
        b = x_visual.size(0)

        h_minor = repeat(self.h_minor, '1 n d -> b n d', b=b)

        x_text = self.bertmodel(x_text)

        x_visual = self.proj_v0(x_visual)
        x_audio = self.proj_a0(x_audio)
        x_text = self.proj_l0(x_text)

        h_v = self.proj_v(x_visual)[:, :8]
        h_a = self.proj_a(x_audio)[:, :8]
        h_t = self.proj_l(x_text)[:, :8]
        
        if self.use_psychology_gnn and self.psychology_module is not None and au_descriptions_list is not None:
            if self.num_aus is not None and self.num_aus > 0:
                au_descriptions_list = [au_list[:self.num_aus] if isinstance(au_list, list) else au_list 
                                        for au_list in au_descriptions_list]
            
            modality_features_dict = {
                'audio': x_audio,
                'visual': x_visual,
                'text': x_text
            }

            use_raw_for_router = (self.current_epoch < self.router_warmup_epochs)
            
            if use_raw_for_router:
                batch_size = h_a.shape[0]
                device = h_a.device
                if acoustic_desc_encoded is None:
                    acoustic_desc_encoded_router = torch.zeros(batch_size, 8, 768, device=device)
                else:
                    acoustic_desc_encoded_router = acoustic_desc_encoded
                if au_desc_encoded is None:
                    au_desc_encoded_router = torch.zeros(batch_size, 8, 768, device=device)
                else:
                    au_desc_encoded_router = au_desc_encoded
                if all_desc_encoded is None:
                    all_desc_encoded_router = torch.zeros(batch_size, 8, 768, device=device)
                else:
                    all_desc_encoded_router = all_desc_encoded
                
                h_a_router = self.desc_proj_audio(acoustic_desc_encoded_router)
                h_v_router = self.desc_proj_visual(au_desc_encoded_router)
                h_t_router = self.desc_proj_text(all_desc_encoded_router)
            else:
                h_a_router = h_a
                h_v_router = h_v
                h_t_router = h_t
            
            acoustic_desc_for_expert = None
            au_desc_for_expert = None
            all_desc_for_expert = None
            if acoustic_desc_encoded is not None:
                acoustic_desc_for_expert = self.desc_proj_audio(acoustic_desc_encoded)
            if au_desc_encoded is not None:
                au_desc_for_expert = self.desc_proj_visual(au_desc_encoded)
            if all_desc_encoded is not None:
                all_desc_for_expert = self.desc_proj_text(all_desc_encoded)
            
            psychology_output = self.psychology_module(
                au_descriptions_list=au_descriptions_list,
                acoustic_features_list=acoustic_features_list,
                valence_labels=valence_labels,
                modality_features_dict=modality_features_dict,
                use_raw_for_router=use_raw_for_router,
                h_a_raw=h_a_router,
                h_v_raw=h_v_router,
                h_t_raw=h_t_router,
                acoustic_desc_encoded=acoustic_desc_for_expert,
                au_desc_encoded=au_desc_for_expert,
                all_desc_encoded=all_desc_for_expert
            )
            
            h_at = psychology_output['acoustic_features']
            h_vt = psychology_output['visual_features']
            h_av = psychology_output['features']
            
            self.interaction_results = psychology_output.get('interaction_results', None)
            
            h_fusion_a = h_a
            h_fusion_v = h_v
            h_fusion_t = h_t
            
            h_fusion_a = torch.cat([h_fusion_a, h_at], dim=-1)
            h_fusion_a = self.aatfusion_dropout(h_fusion_a)
            h_fusion_a = F.relu(self.aatfusion_layer(h_fusion_a))
            
            h_fusion_v = torch.cat([h_fusion_v, h_vt], dim=-1)
            h_fusion_v = self.vvtfusion_dropout(h_fusion_v)
            h_fusion_v = F.relu(self.vvtfusion_layer(h_fusion_v))
            
            h_fusion_t = torch.cat([h_t, h_av], dim=-1)
            h_fusion_t = self.avttfusion_dropout(h_fusion_t)
            h_fusion_t = F.relu(self.avttfusion_layer_enhanced(h_fusion_t))
        
        elif self.use_psychology_moe_standalone and self.interaction_moe is not None:
            if acoustic_desc_encoded is None or au_desc_encoded is None or all_desc_encoded is None:
                batch_size = h_a.shape[0]
                device = h_a.device
                if acoustic_desc_encoded is None:
                    acoustic_desc_encoded = torch.zeros(batch_size, 8, 768, device=device)
                if au_desc_encoded is None:
                    au_desc_encoded = torch.zeros(batch_size, 8, 768, device=device)
                if all_desc_encoded is None:
                    all_desc_encoded = torch.zeros(batch_size, 8, 768, device=device)
            
            use_raw_for_router = (self.current_epoch < self.router_warmup_epochs)
            
            moe_output = self.interaction_moe(
                z_a=acoustic_desc_encoded,
                z_v=au_desc_encoded,
                z=all_desc_encoded,
                target=valence_labels,
                compute_interaction_loss=True,
                h_a_raw=h_a if use_raw_for_router else None,
                h_v_raw=h_v if use_raw_for_router else None,
                h_t_raw=h_t if use_raw_for_router else None,
                use_raw_for_router=use_raw_for_router,
                use_feature_enhancement=True
            )
            
            enhanced_audio = moe_output['enhanced_audio']
            enhanced_video = moe_output['enhanced_video']
            enhanced_text = moe_output['enhanced_text']
            
            self.interaction_results = moe_output.get('interaction_results', None)
            
            h_at = enhanced_audio
            h_vt = enhanced_video
            h_av = enhanced_text
            
            h_fusion_a = h_a
            h_fusion_v = h_v
            h_fusion_t = h_t
            
            h_fusion_a = torch.cat([h_fusion_a, h_at], dim=-1)
            h_fusion_a = self.aatfusion_dropout(h_fusion_a)
            h_fusion_a = F.relu(self.aatfusion_layer(h_fusion_a))
            
            h_fusion_v = torch.cat([h_fusion_v, h_vt], dim=-1)
            h_fusion_v = self.vvtfusion_dropout(h_fusion_v)
            h_fusion_v = F.relu(self.vvtfusion_layer(h_fusion_v))
            
            h_fusion_t = torch.cat([h_t, h_av], dim=-1)
            h_fusion_t = self.avttfusion_dropout(h_fusion_t)
            h_fusion_t = F.relu(self.avttfusion_layer_enhanced(h_fusion_t))
        
        else:
            h_fusion_a = h_a
            h_fusion_v = h_v
            h_fusion_t = h_t
            
            if acoustic_desc_encoded is not None and au_desc_encoded is not None:
                acoustic_desc_proj = self.desc_proj_audio(acoustic_desc_encoded)
                au_desc_proj = self.desc_proj_visual(au_desc_encoded)
                
                h_fusion_a = torch.cat([h_fusion_a, acoustic_desc_proj], dim=-1)
                h_fusion_a = self.aatfusion_dropout(h_fusion_a)
                h_fusion_a = F.relu(self.aatfusion_layer(h_fusion_a))
                
                h_fusion_v = torch.cat([h_fusion_v, au_desc_proj], dim=-1)
                h_fusion_v = self.vvtfusion_dropout(h_fusion_v)
                h_fusion_v = F.relu(self.vvtfusion_layer(h_fusion_v))
                
                if all_desc_encoded is not None:
                    all_desc_proj = self.desc_proj_text(all_desc_encoded)
                    h_fusion_t = torch.cat([h_fusion_t, all_desc_proj], dim=-1)
                    h_fusion_t = self.avttfusion_dropout(h_fusion_t)
                    h_fusion_t = F.relu(self.avttfusion_layer_enhanced(h_fusion_t))
                else:
                    h_at = self.proj_al(audio_text)[:, :8]
                    h_vt = self.proj_vl(vision_text)[:, :8]
                    h_fusion_t = torch.cat([h_vt, h_at, h_t], dim=-1)
                    h_fusion_t = self.avttfusion_dropout(h_fusion_t)
                    h_fusion_t = F.relu(self.avttfusion_layer(h_fusion_t))
            else:
                h_at = self.proj_al(audio_text)[:, :8]
                h_vt = self.proj_vl(vision_text)[:, :8]
                
                h_fusion_a = torch.cat([h_fusion_a, h_at], dim=-1)
                h_fusion_a = self.aatfusion_dropout(h_fusion_a)
                h_fusion_a = F.relu(self.aatfusion_layer(h_fusion_a))
                
                h_fusion_v = torch.cat([h_fusion_v, h_vt], dim=-1)
                h_fusion_v = self.vvtfusion_dropout(h_fusion_v)
                h_fusion_v = F.relu(self.vvtfusion_layer(h_fusion_v))
                
                h_fusion_t = torch.cat([h_vt, h_at, h_t], dim=-1)
                h_fusion_t = self.avttfusion_dropout(h_fusion_t)
                h_fusion_t = F.relu(self.avttfusion_layer(h_fusion_t))

        h_t_list = self.text_encoder(h_fusion_t) 

        h_minor = self.fusion_encoder(h_t_list, h_fusion_a, h_fusion_v, h_minor)

        feat = self.fusion_layer(h_minor, h_t_list[-1])[:, 0]

        output = self.cls_head(feat)

        return output

def build_model(opt):
    if opt.datasetName == 'sims':
        l_pretrained='/share/home/zhengky/bert-base-chinese'
    else:
        l_pretrained='/share/home/zhengky/bert-base-uncased'
    
    use_psychology_gnn = getattr(opt, 'use_psychology_gnn', True)
    psychology_prior_path = getattr(opt, 'psychology_prior_path', '/share/home/zhengky/psychology_prior_data_bert.pkl')
    psychology_trainable = getattr(opt, 'psychology_trainable', True)
    use_psychology_moe = getattr(opt, 'use_psychology_moe', True)
    moe_top_k = getattr(opt, 'moe_top_k', 2)
    moe_hidden_dim = getattr(opt, 'moe_hidden_dim', 256)
    
    expert_warmup_epochs = getattr(opt, 'expert_warmup_epochs', None)
    if expert_warmup_epochs is None:
        expert_warmup_epochs = 5
    router_warmup_epochs = getattr(opt, 'router_warmup_epochs', 10)
    num_aus = getattr(opt, 'num_aus', 8)

    model = PsyGraph(
        dataset=opt.datasetName, 
        fusion_layer_depth=opt.fusion_layer_depth, 
        bert_pretrained=l_pretrained,
        use_psychology_gnn=use_psychology_gnn,
        psychology_prior_path=psychology_prior_path,
        psychology_trainable=psychology_trainable,
        use_psychology_moe=use_psychology_moe,
        moe_top_k=moe_top_k,
        moe_hidden_dim=moe_hidden_dim,
        router_warmup_epochs=router_warmup_epochs,
        expert_warmup_epochs=expert_warmup_epochs,
        num_aus=num_aus
    )

    return model

