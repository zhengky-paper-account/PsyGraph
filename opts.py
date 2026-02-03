'''
* @name: opts.py
* @description: Hyperparameter configuration. Note: For hyperparameter settings, please refer to the appendix of the paper.
'''

import argparse

def str2bool(v):
    """将字符串转换为布尔值，用于argparse"""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def parse_opts():
    parser = argparse.ArgumentParser()
    arguments = {
        'dataset': [
            dict(name='--datasetName',        
                 type=str,
                 default='mosi',
                 help='mosi, mosei or sims'),
            dict(name='--dataPath',
                 default="./datasets/unaligned_50.pkl",
                 type=str,
                 help=' '),
            dict(name='--seq_lens',     
                 default=[50, 50, 50],
                 type=list,
                 help=' '),
            dict(name='--num_workers',
                 default=8,
                 type=int,
                 help=' '),
           dict(name='--train_mode',
                 default="regression",
                 type=str,
                 help=' '),
            dict(name='--test_checkpoint',
                 default="./checkpoint/test/SIMS_Acc7_Best.pth",
                 type=str,
                 help=' '),
        ],
        'network': [
            dict(name='--CUDA_VISIBLE_DEVICES',        
                 default='6',
                 type=str),
            dict(name='--fusion_layer_depth',
                 default=2,
                 type=int),
            # NOTE: keep boolean flags ergonomic:
            # - default: enabled
            # - enable:  --use_psychology_gnn   (implies True)
            # - disable: --no_use_psychology_gnn
            # Also supports explicit values: --use_psychology_gnn true/false
            dict(name='--use_psychology_gnn',
                 default=True,
                 type=str2bool,
                 nargs='?',
                 const=True,
                 help='Whether to use psychology GNN module (default: True). Usage: --use_psychology_gnn [true/false] or --no_use_psychology_gnn'),
            dict(name='--no_use_psychology_gnn',
                 action='store_true',
                 help='Disable psychology GNN module (override).'),
            dict(name='--psychology_prior_path',
                 default='/share/home/zhengky/psychology_prior_data_bert.pkl',
                 type=str,
                 help='Path to psychology prior data file (BERT-based)'),
            dict(name='--psychology_data_path',
                 default='/share/home/zhengky/mosi_natural_language_features.pkl',
                 type=str,
                 help='Path to psychology data file (AU descriptions and acoustic features)'),
            dict(name='--encoded_descriptions_path',
                 default='/share/home/zhengky/mosi_descriptions_encoded.pkl',
                 type=str,
                 help='Path to precomputed description encodings (if exists, will be used to speed up training)'),
            dict(name='--psychology_trainable',
                 default=True,
                 type=str2bool,
                 help='Whether psychology module parameters are trainable'),
            dict(name='--use_psychology_moe',
                 default=True,
                 type=str2bool,
                 help='Whether to use psychology GraphMoE module'),
            dict(name='--moe_hidden_dim',
                 default=256,
                 type=int,
                 help='Hidden dimension for MoE experts (default: 256)'),
            dict(name='--interaction_loss_weight',
                 default=0.01,
                 type=float,
                 help='Weight for interaction loss (λ_int) (default: 0.01, reduced from 0.02 to further reduce overfitting). Used in grid search on validation set.'),
            dict(name='--expert_warmup_epochs',
                 default=None,
                 type=int,
                 help='Number of epochs for expert warmup phase. If None, uses dataset-specific defaults: 30 for MOSI, 25 for SIMS.'),
            dict(name='--router_warmup_epochs',
                 default=10,
                 type=int,
                 help='Number of epochs for router warmup phase (default: 10).'),
            dict(name='--num_aus',
                 default=8,
                 type=int,
                 help='Number of AUs to use from au_descriptions_list (default: 8).')
        ],

        'common': [
            dict(name='--project_name',    
                 default='DEVA_Demo',
                 type=str
                 ),
           dict(name='--is_test',    
                 default=1,
                 type=int
                 ),
            dict(name='--seed',  # try different seeds
                 default=18,
                 type=int
                 ),
            dict(name='--models_save_root',
                 default='./checkpoint',
                 type=str
                 ),
            dict(name='--batch_size',
                 default=64,
                 type=int,
                 help=' '),
            dict(
                name='--n_threads',
                default=3,
                type=int,
                help='Number of threads for multi-thread loading',
            ),
            dict(name='--lr',
                 type=float,
                 default=1e-4),
            dict(name='--weight_decay',
                 type=float,
                 default=1e-4),
            dict(
                name='--n_epochs',
                default=80,
                type=int,
                help='Number of total epochs to run',
            ),
            dict(
                name='--early_stopping_patience',
                default=10,
                type=int,
                help='Early stopping patience: stop training if validation Corr does not improve for this many epochs (default: 10)',
            ),
            dict(
                name='--n_runs',
                default=1,
                type=int,
                help='Number of runs for statistical evaluation (default: 1). Results will be reported as mean ± std.',
            )
        ]
    }

    for group in arguments.values():
        for argument in group:
            name = argument['name']
            del argument['name']
            parser.add_argument(name, **argument)

    args = parser.parse_args()
    # Override: allow a clean disabling flag
    if getattr(args, 'no_use_psychology_gnn', False):
        args.use_psychology_gnn = False
    return args