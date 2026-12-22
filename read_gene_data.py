import scanpy as sc
import h5py
from pathlib import Path
import tqdm
import pandas as pd
import os
import scanpy as sc
import numpy as np
import json


def log1p(adata):
    process_data = adata.copy()
    sc.pp.log1p(process_data)
    return process_data

def load_adata(expr_path, genes = None, barcodes = None, normalize_method=log1p):
    adata = sc.read_h5ad(expr_path)
    if barcodes is not None:
        adata = adata[barcodes]
    if genes is not None:
        adata = adata[:, genes]
    if normalize_method is not None:
        adata = normalize_method(adata)
    return adata.to_df()

def get_k_genes(adata_list, k: int, criteria: str, save_dir, min_cells_pct=0.10): # type: ignore
    """ Get the top-k genes according to some criteria in common genes across multiple samples.\
        This function was used to derive genes of interest for the HEST benchmark.

    Args:
        adata_list (List[sc.AnnData]): list of scanpy AnnData containing gene expressions in adata.to_df()
        k (int): number of most genes to return
        criteria (str): criteria for the k genes to return
            - 'mean': return the k genes with the largest mean expression across samples
            - 'var': return the k genes with the largest expression variance across samples
        save_dir (str, optional): genes are saved as json array to this path if not None. Defaults to None.
        min_cells_pct (float): filter out genes that are expressed in less than min_cells_pct% of the spots for each slide

    Returns:
        List[str]: top-k genes according to the criteria
        

    Examples
    --------
    >>> # Find genes for interest for HEST benchmark
    >>> import scanpy as sc
    >>> from hest import get_k_genes
    >>> ad1 = sc.read_h5ad("TENX118.h5ad")
    >>> ad2 = sc.read_h5ad("TENX141.h5ad")
    >>> genes = get_k_genes([ad1, ad2], k=50, criteria="var")
    >>> print(len(genes))
    """
    assert criteria in  ['mean', 'var']
    
    common_genes = None
    stacked_expressions = None

    # Get the common genes
    for adata in adata_list:
        my_adata = adata.copy()
        
        if min_cells_pct:
            print('min_cells is ', np.ceil(min_cells_pct * len(my_adata.obs)))
            sc.pp.filter_genes(my_adata, min_cells=np.ceil(min_cells_pct * len(my_adata.obs)))
        curr_genes = np.array(my_adata.to_df().columns)
        if common_genes is None:
            common_genes = curr_genes
        else:
            common_genes = np.intersect1d(common_genes, curr_genes)
            

    common_genes = [gene for gene in common_genes if 'BLANK' not in gene and 'Control' not in gene]
    print(f"Found {len(common_genes)} common genes")

    for adata in adata_list:

        if stacked_expressions is None:
            stacked_expressions = adata.to_df()[common_genes]
        else:
            stacked_expressions = pd.concat([stacked_expressions, adata.to_df()[common_genes]])

    if criteria == 'mean':
        nb_spots = len(stacked_expressions)
        mean_expression = stacked_expressions.sum() / nb_spots
        
        top_k = mean_expression.nlargest(k).index
    elif criteria == 'var':
        stacked_adata = sc.AnnData(stacked_expressions.astype(np.float32))
        sc.pp.filter_genes(stacked_adata, min_cells=0)
        sc.pp.log1p(stacked_adata)
        sc.pp.highly_variable_genes(stacked_adata, n_top_genes=k)
        top_k = stacked_adata.var_names[stacked_adata.var['highly_variable']][:k].tolist()
    else:
        raise NotImplementedError()

    if save_dir is not None:
        json_dict = {'genes': sorted(list(top_k))}
        with open(save_dir, mode='w') as json_file:
            json.dump(json_dict, json_file)

    print(f'selected genes {top_k}')
    return top_k




def get_k_genes_from_df(adata_paths, k: int, criteria: str, save_dir):
    adata_list = []
    for adata_path in adata_paths:
        adata = sc.read_h5ad(adata_path)
        adata_list.append(adata)
    return get_k_genes(adata_list, k, criteria, save_dir=save_dir)



if __name__ == "__main__":
    directory = Path("./filtered_datasets")
    h5ad_files = list(directory.rglob("*.h5ad"))
    breast_files = [f for f in h5ad_files if "Breast" in str(f)]
    kidney_files = [f for f in h5ad_files if "Kidney" in str(f) ]
    liver_files = [f for f in h5ad_files if "Liver" in str(f) ]
    lung_files = [f for f in h5ad_files if "Lung" in str(f) ]
    print(len(breast_files))
    print(len(kidney_files))
    print(len(liver_files))
    print(len(lung_files))
    breakpoint()
    
