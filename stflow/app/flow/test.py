import os
import json

import torch
import numpy as np
from scipy.stats import pearsonr


def load_selected_genes(dataset):
    """Return (indices, gene names) of the 50 selected genes in dataset.gene_list."""
    gene_list = dataset.gene_list
    gene_list_path = getattr(dataset, "gene_list_path", None)
    if gene_list_path is None:
        raise Exception("gene_list_path is None")
        # return list(range(len(gene_list))), list(gene_list)

    selected_path = os.path.join(
        os.path.dirname(gene_list_path), "selected_var_50genes.json"
    )
    if not os.path.isfile(selected_path):
        raise Exception("selected_var_50genes.json not found")
        # return list(range(len(gene_list))), list(gene_list)

    with open(selected_path, "r") as f:
        selected_genes = json.load(f)["genes"]

    index = {gene: i for i, gene in enumerate(gene_list)}
    indices = [index[gene] for gene in selected_genes if gene in index]
    if len(indices) == 0:
        raise Exception("that impossible")
        # return list(range(len(gene_list))), list(gene_list)
    return indices, [gene_list[i] for i in indices]


# def combine_metric_dicts(dicts):
#     l2_errors = [x for d in dicts for x in d["l2_errors"]]
#     r2_scores = [x for d in dicts for x in d["r2_scores"]]
#     pearson_corrs = [x for d in dicts for x in d["pearson_corrs"]]
#     pearson_vals = [x["pearson_corr"] for x in pearson_corrs]
#     return {
#         "l2_errors": l2_errors,
#         "r2_scores": r2_scores,
#         "pearson_corrs": pearson_corrs,
#         "pearson_mean": float(np.mean(pearson_vals)),
#         "pearson_std": float(np.std(pearson_vals)),
#         "l2_error_q1": float(np.percentile(l2_errors, 25)),
#         "l2_error_q2": float(np.median(l2_errors)),
#         "l2_error_q3": float(np.percentile(l2_errors, 75)),
#         "r2_score_q1": float(np.percentile(r2_scores, 25)),
#         "r2_score_q2": float(np.median(r2_scores)),
#         "r2_score_q3": float(np.percentile(r2_scores, 75)),
#     }


def metric_func(preds_all: np.ndarray, y_test: np.ndarray, genes: list):
    errors = []
    r2_scores = []
    pearson_corrs = []
    pearson_genes = []
    
    n_nan_genes = 0
    for i, target in enumerate(range(y_test.shape[1])):
        preds = preds_all[:, target]
        target_vals = y_test[:, target]

        errors.append(float(np.mean((preds - target_vals) ** 2)))
        r2_scores.append(float(1 - np.sum((target_vals - preds) ** 2) / np.sum((target_vals - np.mean(target_vals)) ** 2)))
        pearson_corr, _ = pearsonr(target_vals, preds)
        pearson_corrs.append(pearson_corr)

        if np.isnan(pearson_corr):
            n_nan_genes += 1

        score_dict = {
            'name': genes[i],
            'pearson_corr': pearson_corr,
        }
        pearson_genes.append(score_dict)

    if n_nan_genes > 0:
        print(f"Warning: {n_nan_genes} genes have NaN Pearson correlation")

    return {'l2_errors': list(errors), 
            'r2_scores': list(r2_scores),
            'pearson_corrs': pearson_genes,
            'pearson_mean': float(np.mean(pearson_corrs)),
            'pearson_std': float(np.std(pearson_corrs)),
            'l2_error_q1': float(np.percentile(errors, 25)),
            'l2_error_q2': float(np.median(errors)),
            'l2_error_q3': float(np.percentile(errors, 75)),
            'r2_score_q1': float(np.percentile(r2_scores, 25)),
            'r2_score_q2': float(np.median(r2_scores)),
            'r2_score_q3': float(np.percentile(r2_scores, 75))
        }


@torch.no_grad()
def test(args, diffusier, model, loader_list, return_all=False):
    model.eval()
    all_pred, all_gt, all_genes = [], [], []
    res_dict = {}

    for loader in loader_list:
        cur_pred, cur_gt = [], []

        for step, batch in enumerate(loader):
            batch = [x.to(args.device) for x in batch]
            img_features, coords, labels = batch
            assert img_features.shape[0] == 1, "Batch size must be 1 for inference"

            exp_t1 = diffusier.sample_from_prior(labels.shape).to(args.device)
            ts = torch.linspace(
                0.01, 1.0, args.n_sample_steps
            )[:, None].expand(args.n_sample_steps, exp_t1.shape[0]).to(args.device)

            for step, (t1, t2) in enumerate(zip(ts[:-1], ts[1:])):
                pred = model.inference(
                    exp_t1, img_features, coords, 
                    t1, predict=True
                )
                d_t = t2 - t1

                if step == args.n_sample_steps - 2:
                    break
                else:
                    exp_t1 = diffusier.denoise(pred, exp_t1, t1, d_t)

            sample = pred
            cur_pred.append(sample.squeeze(0).cpu().numpy())
            cur_gt.append(labels.squeeze(0).cpu().numpy())
        
        # test the performance on each dataset
        cur_pred = np.concatenate(cur_pred, axis=0)
        cur_gt = np.concatenate(cur_gt, axis=0)
        # select only 50 genes selected in the subdataset
        indices, selected_genes = load_selected_genes(loader.dataset)
        cur_pred = cur_pred[:, indices]
        cur_gt = cur_gt[:, indices]
        cur_res_dict = metric_func(cur_pred, cur_gt, selected_genes)
        cur_res_dict.update({'n_test': len(cur_gt)})
        res_dict[loader.dataset.name] = cur_res_dict

        all_pred.append(cur_pred)
        all_gt.append(cur_gt)
        all_genes.append(selected_genes)

    # test the performance on all datasets
    all_pred = np.concatenate(all_pred, axis=0)
    all_gt = np.concatenate(all_gt, axis=0)
    cur_res_dict = metric_func(all_pred, all_gt, loader_list[0].dataset.gene_list)
    cur_res_dict.update({'n_test': len(all_gt)})
    
    # group loaders by their selected gene list (one subdataset per group)
    # groups = {}
    # for pred, gt, genes in zip(all_pred, all_gt, all_genes):
    #     key = tuple(genes)
    #     if key not in groups:
    #         groups[key] = [[], []]
    #     groups[key][0].append(pred)
    #     groups[key][1].append(gt)

    # panel_dicts = []
    # for genes, (preds, gts) in groups.items():
    #     panel_pred = np.concatenate(preds, axis=0)
    #     panel_gt = np.concatenate(gts, axis=0)
    #     panel_dict = metric_func(panel_pred, panel_gt, list(genes))
    #     panel_dict.update({'n_test': len(panel_gt)})
    #     panel_dicts.append(panel_dict)

    # if len(panel_dicts) == 1:
    #     cur_res_dict = panel_dicts[0]
    # else:
    #     cur_res_dict = combine_metric_dicts(panel_dicts)
    #     cur_res_dict.update({'n_test': sum(d['n_test'] for d in panel_dicts)})
    res_dict["all"] = cur_res_dict
    if return_all:
        return res_dict, {'preds_all': all_pred, 'targets_all': all_gt}
        # return res_dict, {'preds_all': np.concatenate(all_pred, axis=0), 'targets_all': np.concatenate(all_gt, axis=0)}
    return res_dict
