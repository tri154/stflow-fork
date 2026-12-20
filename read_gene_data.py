import scanpy as sc
import h5py
from pathlib import Path
import tqdm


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

if __name__ == "__main__":
    directory = Path("./filtered_datasets")
    h5ad_files = list(directory.rglob("*.h5ad"))
    all_genes = set()
    for f in tqdm.tqdm(h5ad_files):
        labels = load_adata(f)
        all_genes = all_genes | set(labels.columns)

    breakpoint()
    
