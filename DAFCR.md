# DAFCR: Fine-Grained Knowledge Modeling for Federated Continual Recommendation

This repository provides the implementation of **DAFCR**, a fine-grained knowledge modeling framework for federated continual recommendation. DAFCR models preference components with different temporal patterns within each client and aligns item semantics across clients through category prototypes.

## Abstract

Federated continual recommendation (FCR) enables recommendation models to adapt to evolving user interactions while learning collaboratively without centralizing raw data. Existing methods typically preserve historical interactions or model states during continual updates and reuse locally learned knowledge across clients. However, historical behavior reflects preferences with different temporal patterns, while knowledge learned from heterogeneous local interactions may not be semantically comparable across clients. Treating such knowledge uniformly conflates distinct preference dynamics and weakens cross-client collaboration. To address these limitations, we propose a fine-grained knowledge modeling framework that decouples evolving interests within each client and aligns locally learned knowledge across clients. Specifically, the framework separates preference components with distinct temporal patterns for continual adaptation and aligns locally learned item semantics through category prototypes for cross-client knowledge transfer. Extensive experiments on four real-world datasets demonstrate that DAFCR consistently outperforms strong baselines, validating its effectiveness in federated continual recommendation.

## Framework Overview

DAFCR contains three main components:

- **Fine-grained preference modeling:** separates interest representations with different temporal patterns instead of treating historical behavior as a single uniform signal.
- **Category-prototype alignment:** constructs category-level prototypes to place locally learned item semantics in a comparable space across heterogeneous clients.
- **Federated continual optimization:** performs local sequential recommendation updates and aggregates transferable knowledge without collecting raw user interactions on a central server.

The implementation uses a SASRec-style sequential recommendation backbone and supports multi-granularity objectives, temporal representations, client-specific parameters, and server-side category-prototype aggregation.

## Project Structure

| File | Description |
| --- | --- |
| `train.py` | Main training and evaluation entry point. |
| `new_train.py` | Alternative training entry point with an XING data-loading example. |
| `mlp.py` | SASRec backbone, fine-grained interest modules, temporal modules, and training objectives. |
| `engine.py` | Federated training loop, client-state management, evaluation, and prototype aggregation. |
| `client.py` | Client data and local-model state management. |
| `aggreator.py` | Aggregation interfaces and centralized aggregation utilities. |
| `utils/args.py` | Command-line argument definitions and defaults. |
| `utils/myfunction.py` | Session sampling, model-copying, aggregation, and feature-processing utilities. |
| `utils/metrics.py` | Ranking metrics, including Hit Ratio and NDCG. |
| `test.sh` | Example experiment and ablation commands. |

## Requirements

The code requires Python 3.8 or later. Install the main dependencies with:

```bash
pip install torch numpy pandas scikit-learn tqdm tensorboardX tables
```

`tables` is required by `pandas.read_hdf`. A CUDA-enabled PyTorch installation is recommended for GPU training.

## Data Preparation

The training scripts read preprocessed session data from an HDF5 file. The file must contain the following keys:

- `train`
- `valid`
- `test`

Each split is expected to provide at least these columns:

| Column | Description |
| --- | --- |
| `user_id` | Integer client or user identifier. |
| `item_id` | Integer item identifier. |
| `category_id` | Integer item-category identifier. |
| `session_id` | Identifier of the interaction session. |

The loaders in the repository provide examples for XING, RetailRocket, KuaiRec, and MovieLens-style preprocessed data. Place the data under a project-relative directory and update the corresponding HDF5 path in the selected training entry point. Raw user interactions should remain local in a real federated deployment.

## Training

The default entry point is `train.py`. The following example matches the MovieLens-oriented configuration used by the included experiment script:

```bash
python train.py \
  --method my \
  --hidden_units 50 \
  --cate_dim 5 \
  --num_proto 5 \
  --item_num 12446 \
  --lr 1e-2 \
  --num_epochs 10 \
  --n_rounds 80 \
  --device cuda:0 \
  --output MovieLens_result.txt
```

Before running the command, make sure the HDF5 path and the dataset-dependent cardinalities, especially `--item_num` and `--cate_num`, match the selected dataset.

## Parameters

### Experiment and Runtime

| Argument | Default | Description |
| --- | ---: | --- |
| `--method` | `my` | Training method or experiment variant. |
| `--device` | `cuda` | Computing device, such as `cuda:0` or `cpu`. |
| `--seed` | `42` | Random seed. |
| `--output` | `output.txt` | File used for evaluation results and training logs. |
| `--verbose` | `0` | Verbosity level: `0` for quiet, `1` for global logs, and `2` for local logs. |

### Federated Optimization

| Argument | Default | Description |
| --- | ---: | --- |
| `--n_rounds` | `35` | Number of federated communication rounds. |
| `--clients_number` | `698` | Configured number of clients. |
| `--sampling_rate` | `1.0` | Fraction of clients sampled in each round. |
| `--local_steps` | `1` | Number of local steps before communication. |
| `--num_epochs` | `100` | Number of local training epochs per client and round. |
| `--optimizer` | `sgd` | Local optimizer name. |
| `--mu` | `0` | Proximal or penalty-term weight for compatible optimizers. |
| `--locally_tune_clients` | `False` | Locally fine-tune clients before logging when enabled. |
| `--validation` | `False` | Use the validation split instead of the test split when enabled. |

### Sequential Recommendation Backbone

| Argument | Default | Description |
| `--item_num` | `8988` | Number of item embeddings; set this for each dataset. |
| `--cate_num` | `49` | Number of item categories; set this for each dataset. |
| `--batch_size` | `1` | Local mini-batch size. |
| `--maxlen` | `11` | Maximum interaction-sequence length. |
| `--hidden_units` | `64` | Hidden representation dimension. |
| `--num_blocks` | `1` | Number of Transformer blocks. |
| `--num_heads` | `1` | Number of attention heads per block. |
| `--dropout_rate` | `0.2` | Dropout probability. |
| `--lr` | `1e-3` | Learning rate. |
| `--l2_emb` | `0.0` | L2 regularization weight for embeddings. |

### Fine-Grained Knowledge Modeling

| Argument | Default | Description |
| --- | ---: | --- |
| `--cate_dim` | `5` | Category representation dimension. |
| `--num_proto` | `6` | Number of prototypes maintained for each category. |
| `--ec_tau` | `0.5` | Consensus threshold used by category-level aggregation. |
| `--nesting_list` | `[8]` | Nested representation dimensions used by the multi-granularity objective. |
| `--s1` | `1.0` | Initial weight parameter for the full-dimensional sequence objective. |
| `--s2` | `0.6` | Initial weight parameter for the nested representation objective. |
| `--s3` | `0.3` | Initial weight parameter for the temporal session objective. |
| `--s4` | `0.3` | Initial weight parameter for the category-prefix objective. |
| `--b1` | `0.1` | Auxiliary objective coefficient. |


| `--KB_len` | `0` | Number of knowledge entries retrieved for a client. |
| `--KB_all` | `0` | Limit on the global knowledge collection; `0` disables the limit. |
| `--update_round` | `1` | Number of rounds between auxiliary knowledge updates. |
| `--beta` | `0.0` | Auxiliary aggregation or regularization coefficient. |
| `--rand` | `0.0` | Random perturbation level used in privacy or ablation experiments. |



## Evaluation

The training loop reports ranking quality with:

- **HR@10:** Hit Ratio at rank 10.
- **NDCG@10:** Normalized Discounted Cumulative Gain at rank 10.

The result file is controlled by `--output`. Use a relative output path when preparing an anonymous submission package.

## Reproducibility Notes

- Set `--seed` before each run.
- Keep the same train, validation, and test splits for all compared methods.
- Report dataset-dependent values for `--item_num`, `--cate_num`, and `--clients_number`.
- Record the selected values of `--num_proto`, `--cate_dim`, `--s1`, `--s2`, `--s3`, and `--s4` for ablation studies.
- Do not include raw user interactions, local machine paths, runtime logs, or checkpoints in an anonymous code submission.
