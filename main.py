import os
import os.path as osp
import shutil
import copy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, normalized_mutual_info_score, adjusted_rand_score
from sklearn.cluster import KMeans

import torch
from torch import nn
from torch.nn import functional as F

from NRGAT2 import NRGAT
from utils import set_random_seed, load_data, get_n_params, set_logger


def clear_folder(folder_path):
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.remove(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print(f'Failed to delete {file_path}. Reason: {e}')


def get_params():
    # params = {
    #     'prefix': 'RaGAT', 'gpu': 0, 'feat': 1,
    #     'seed': 0,            # model-init seed (varied per run for variance estimates)
    #     'split_seed': 42,     # fixed data-split seed, shared across all runs
    #     'dataset': 'acm', 'epochs': 60, 'verbose': 10,
    #     'train_split': 0.2, 'val_split': 0.1, 'max_lr': 0.001, 'clip': 1.0,
    #     'weight_decay': 1e-05, 'num_layers': 3, 'input_dim': 256, 'hidden_dim': 68,
    #     'num_node_heads': 4, 'num_type_heads': 4, 'alpha': 0.2, 'cluster': True
    # }

    params = {
    'prefix': 'NRGAT',
    'gpu': 0,
    'feat': 1,

    # Reproducibility
    'seed': 0,                 # varied in each run
    'split_seed': 42,          # fixed split across runs

    # Dataset
    'dataset': 'acm',

    # Training
    'epochs': 70,             # Paper
    'verbose': 10,
    'train_split': 0.2,        # 20% training (paper also reports 
    'val_split': 0.1,

    # Optimization
    'max_lr': 0.005,           # Paper
    'weight_decay': 1e-3,      # Paper
    'clip': 1.0,

    # Network
    'num_layers': 2,           # Two-layer GCN in graph-topology branch
    'input_dim': 256,
    'hidden_dim': 64,          # Final embedding dimension in paper

    # Attention
    'num_node_heads': 8,       # Paper
    'num_type_heads': 8,       # Keep consistent with attention heads

    'alpha': 0.2,

    # Other
    'cluster': True,

    'dropout': 0.3             # Attention dropout
    }
    return params

def set_params(dataset='acm', num_layers=2, hidden_dim=64, alpha=0.2, train_split=0.2):
    params = get_params()
    params['dataset']=dataset
    params['num_layers']=num_layers
    params['hidden_dim']=hidden_dim
    params['alpha']=alpha
    params['train_split']=train_split
    return params

def init_feat(G, n_inp, features):
    input_dims = {}
    for ntype in G.ntypes:
        emb = nn.Parameter(torch.Tensor(G.number_of_nodes(ntype), n_inp), requires_grad=True)
        nn.init.xavier_uniform_(emb)
        feats = features.get(ntype, emb)
        G.nodes[ntype].data['x'] = feats
        input_dims[ntype] = feats.shape[1]
    return G, input_dims


def train_epoch(model, G, labels, target, optimizer, scheduler, train_idx, clip=1.0):
    model.train()
    logits, _, _ = model(G, target)
    loss = F.cross_entropy(logits[train_idx], labels[train_idx])

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()
    scheduler.step()
    return loss.item()


def evaluate(model, G, labels, target, train_idx, val_idx, test_idx):
    model.eval()
    with torch.no_grad():
        logits, _, _ = model(G, target)
    pred = logits.argmax(1).detach().cpu().numpy()
    labels_cpu = labels.cpu().numpy()

    def f1s(idx):
        return (f1_score(labels_cpu[idx], pred[idx], average='macro'),
                f1_score(labels_cpu[idx], pred[idx], average='micro'))

    train_maf1, train_mif1 = f1s(train_idx)
    val_maf1, val_mif1 = f1s(val_idx)
    test_maf1, test_mif1 = f1s(test_idx)

    return {
        'train_maf1': train_maf1, 'train_mif1': train_mif1,
        'val_maf1': val_maf1, 'val_mif1': val_mif1,
        'test_maf1': test_maf1, 'test_mif1': test_mif1
    }


def run_clustering(model, G, target, labels):
    model.eval()
    with torch.no_grad():
        _, embedding, attns = model(G, target)
    embedding = embedding.detach().cpu().numpy()
    labels_np = labels.cpu().numpy()

    kmeans = KMeans(n_clusters=len(np.unique(labels_np)), random_state=42, n_init=10).fit(embedding)
    nmi = normalized_mutual_info_score(labels_np, kmeans.labels_)
    ari = adjusted_rand_score(labels_np, kmeans.labels_)
    return {'nmi': nmi, 'ari': ari}


def Run(params, run_id=0):
    # Data split reproducible across runs; model init varies per run for variance estimates.
    set_random_seed(params['split_seed'])

    log_str = f"{params['prefix']}_{params['dataset']}_run{run_id}"
    logger = set_logger(log_str)

    checkpoints_path = 'checkpoints'
    Path(checkpoints_path).mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{params['gpu']}" if torch.cuda.is_available() else 'cpu')
    (G, node_dict, edge_dict, features, labels, num_classes,
     train_idx, val_idx, test_idx, train_mask, val_mask, test_mask, target) = load_data(
        params['dataset'], params['train_split'], params['val_split'], params['feat'])

    # Re-seed for model initialization (different per run, independent of the data split).
    set_random_seed(params['seed'] + run_id)

    G, input_dims = init_feat(G, params['input_dim'], features)
    G = G.to(device)
    labels = labels.to(device)

    model = NRGAT(G,
                  node_dict, edge_dict,
                  input_dims=input_dims,
                  hidden_dim=params['hidden_dim'],
                  output_dim=labels.max().item() + 1,
                  num_layers=params['num_layers'],
                  num_node_heads=params['num_node_heads'],
                  num_type_heads=params['num_type_heads'],
                  alpha=params['alpha']).to(device)

   
    optimizer = torch.optim.Adam(model.parameters(), weight_decay=params['weight_decay'])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, total_steps=params['epochs'], max_lr=params['max_lr'])
    
    best_val_mif1 = -1.0
    best_epoch = 0
    best_results = None
    best_state_dict = None
    best_model_path = None

    for epoch in range(1, params['epochs'] + 1):
        loss = train_epoch(model, G, labels, target, optimizer, scheduler, train_idx, clip=params['clip'])
        results = evaluate(model, G, labels, target, train_idx, val_idx, test_idx)

        # Model selection on VAL, never on test.
        if results['val_mif1'] > best_val_mif1:
            best_val_mif1 = results['val_mif1']
            best_results = results
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())  # critical: deepcopy, not a live reference

            if best_model_path and osp.exists(best_model_path):
                os.remove(best_model_path)

            best_model_path = osp.join(checkpoints_path, f'{log_str}_{epoch}.pkl')
            torch.save(best_state_dict, best_model_path)

        if epoch % params['verbose'] == 0:
            logger.info(
                'Epoch: {:d} | LR: {:.4f} | Loss {:.4f} | Val MiF1: {:.4f} (Best: {:.4f}) | '
                'Test MiF1: {:.4f} (Best: {:.4f})'.format(
                    epoch, optimizer.param_groups[0]['lr'], loss,
                    results['val_mif1'], best_results['val_mif1'],
                    results['test_mif1'], best_results['test_mif1']
                )
            )

    logger.info(
        'Best Epoch: {:d} | Train MiF1: {:.4f}, MaF1: {:.4f} | Val MiF1: {:.4f}, MaF1: {:.4f} | '
        'Test MiF1: {:.4f}, MaF1: {:.4f}'.format(
            best_epoch,
            best_results['train_mif1'], best_results['train_maf1'],
            best_results['val_mif1'], best_results['val_maf1'],
            best_results['test_mif1'], best_results['test_maf1']
        )
    )

    # Restore best model weights (now a true deep copy, unaffected by later training steps).
    model.load_state_dict(best_state_dict)
    cluster_results = run_clustering(model, G, target, labels)
    logger.info('NMI: {:.4f} | ARI: {:.4f}'.format(cluster_results['nmi'], cluster_results['ari']))

    return best_results, cluster_results



if __name__ == '__main__':
    datasets = ['acm', 'dblp', 'imdb']
    train_splits = [0.2]
    num_runs = 10

    base_params = get_params()

    summary_results = []

    for dataset in datasets:

        print("\n" + "=" * 80)
        print(f"Dataset : {dataset.upper()}")
        print("=" * 80)

        for train_split in train_splits:

            print(f"\nTraining Ratio : {int(train_split*100)}%")

            run_results = []

            params = set_params(
                dataset=dataset,
                num_layers=base_params['num_layers'],
                hidden_dim=base_params['hidden_dim'],
                alpha=base_params['alpha'],
                train_split=train_split
            )

            for run in range(num_runs):

                print(f"Run {run+1}/{num_runs}")

                try:

                    best_results, cluster_results = Run(
                        params,
                        run_id=run
                    )

                    run_results.append({

                        "Run": run + 1,

                        "Train_MiF1": best_results['train_mif1'],
                        "Train_MaF1": best_results['train_maf1'],

                        "Val_MiF1": best_results['val_mif1'],
                        "Val_MaF1": best_results['val_maf1'],

                        "Test_MiF1": best_results['test_mif1'],
                        "Test_MaF1": best_results['test_maf1'],

                        "NMI": cluster_results['nmi'],
                        "ARI": cluster_results['ari']
                    })

                except Exception as e:

                    print(e)
                    continue

                if os.path.exists("./checkpoints"):
                    clear_folder("./checkpoints")

                if os.path.exists("./log"):
                    clear_folder("./log")

            ##################################################
            # Save detailed results
            ##################################################

            df = pd.DataFrame(run_results)

            mean_row = {"Run": "Mean"}
            std_row = {"Run": "Std"}

            for col in df.columns[1:]:
                mean_row[col] = df[col].mean()
                std_row[col] = df[col].std()

            final_df = pd.concat(
                [
                    df,
                    pd.DataFrame([mean_row, std_row])
                ],
                ignore_index=True
            )

            filename = f"results_{dataset}_train{int(train_split*100)}.csv"
            final_df.to_csv(filename, index=False)

            print(f"Saved -> {filename}")

            ##################################################
            # Summary
            ##################################################

            summary_results.append({

                "Dataset": dataset,
                "TrainSplit": train_split,

                "Test_MiF1_Mean": mean_row["Test_MiF1"],
                "Test_MiF1_Std": std_row["Test_MiF1"],

                "Test_MaF1_Mean": mean_row["Test_MaF1"],
                "Test_MaF1_Std": std_row["Test_MaF1"],

                "NMI_Mean": mean_row["NMI"],
                "NMI_Std": std_row["NMI"],

                "ARI_Mean": mean_row["ARI"],
                "ARI_Std": std_row["ARI"]
            })

            ##################################################
            # Print
            ##################################################

            print("\nAverage Results")
            print("-" * 50)

            print(f"Test MiF1 : {mean_row['Test_MiF1']:.4f} ± {std_row['Test_MiF1']:.4f}")
            print(f"Test MaF1 : {mean_row['Test_MaF1']:.4f} ± {std_row['Test_MaF1']:.4f}")
            print(f"NMI       : {mean_row['NMI']:.4f} ± {std_row['NMI']:.4f}")
            print(f"ARI       : {mean_row['ARI']:.4f} ± {std_row['ARI']:.4f}")


    ##################################################
    # Save global summary
    ##################################################

    summary_df = pd.DataFrame(summary_results)

    summary_df.to_csv(
        "summary_all_datasets.csv",
        index=False
    )

    print("\nSummary saved to summary_all_datasets.csv")
