# Psy-Graph

Psy-Graph: A framework leveraging psychological priors to guide facial and acoustic feature interactions for multimodal sentiment analysis.


## Structure

```
PsyGraph-main/
├── models/
│   ├── psygraph.py                    # Main model definition
│   ├── psychology_informed_gnn.py     # Psychology-informed GNN module
│   ├── interaction_aware_moe.py      # Interaction-aware MoE module
│   ├── fusion_layers.py               # Fusion layers (Transformer, CrossTransformer, etc.)
│   └── bert.py                        # BERT text encoder
├── core/
│   ├── dataset.py                     # Data loading and preprocessing
│   ├── metric.py                      # Evaluation metrics
│   ├── utils.py                       # Utility functions
│   └── scheduler.py                   # Learning rate scheduler
├── train.py                           # Main training script
└── opts.py                            # Configuration options

```

## Key Components

- **Psychology-Informed GNN**: Incorporates psychological prior knowledge through graph structures
- **Interaction-Aware MoE**: Explicitly models typed interactions (independent, redundant, synergistic)
- **Hop-Diffused Attention**: Multi-hop graph processing to avoid over-smoothing

## Usage

See the original codebase for training and evaluation instructions.

