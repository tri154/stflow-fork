import argparse
from huggingface_hub import snapshot_download, hf_hub_download
from huggingface_hub import login
import os
import zipfile
from huggingface_hub import snapshot_download
from tqdm import tqdm
import pandas as pd
from huggingface_hub import HfApi
from fnmatch import fnmatch
import shutil
from pathlib import Path
import json

def check_exist(list_patterns):
    repo_id = 'MahmoodLab/hest'
    api = HfApi()

    repo_files = api.list_repo_files(
        repo_id=repo_id,
        repo_type="dataset"
    )

    missing = False
    for pattern in list_patterns:
        matched = [f for f in repo_files if fnmatch(f, pattern)]

        if matched:
            pass
            # print(f"FOUND: {pattern}")
            # for f in matched:
            #     print(f"  {f}")
        else:
            print(f"NOT FOUND: {pattern}")
            missing = True

    if not missing:
        print("Found all files with patterns: ")
        print(list_patterns)

    return missing


def download_hest(patterns, local_dir):
    repo_id = 'MahmoodLab/hest'
    snapshot_download(repo_id=repo_id, allow_patterns=patterns, repo_type="dataset", local_dir=local_dir)

    seg_dir = os.path.join(local_dir, 'cellvit_seg')
    if os.path.exists(seg_dir):
        print('Unzipping cell vit segmentation...')
        for filename in tqdm([s for s in os.listdir(seg_dir) if s.endswith('.zip')]):
            path_zip = os.path.join(seg_dir, filename)

            with zipfile.ZipFile(path_zip, 'r') as zip_ref:
                zip_ref.extractall(seg_dir)


def estimate_download_size(patterns):
    files = snapshot_download(
        repo_id="MahmoodLab/hest",
        repo_type="dataset",
        allow_patterns=patterns,
        dry_run=True,
    )

    total_bytes = sum(f.file_size for f in files)  # type: ignore
    return f"{len(files)} files" + f"{total_bytes:,} bytes ({total_bytes / 1e9:.2f} GB, decimal)"


def download_model(weights_root):
    hf_hub_download("MahmoodLab/UNI", filename="pytorch_model.bin", local_dir=os.path.join(weights_root, "uni/"))
    # snapshot_download(repo_id="MahmoodLab/hest-bench", repo_type='dataset', local_dir=weights_root, allow_patterns=['fm_v1/*'])
    # snapshot_download(repo_id="MahmoodLab/hest-bench", repo_type='dataset', local_dir=source_dataroot, ignore_patterns=['fm_v1/*'])
    # hf_hub_download("prov-gigapath/prov-gigapath", filename="pytorch_model.bin", local_dir=os.path.join(weights_root, "gigapath/"))

def download_data(ids_to_query, source_dataroot):
    list_patterns = [f"*{id}[_.]**" for id in ids_to_query]
    download_hest(list_patterns, source_dataroot)


def download_with_filter(args, csv_path, organs, suffixes, selected_ids=None):
    local_dir = args.data_dir
    meta_df = pd.read_csv(csv_path)
    subdatasets = dict()
    dfs = dict()

    for organ in organs:
        new_df = meta_df[(meta_df['organ'] == organ) & (meta_df['species'] == 'Homo sapiens') & (meta_df['st_technology'] == 'Visium')]
        subdataset_dir = os.path.join(local_dir, f"hest-{organ}")
        os.makedirs(subdataset_dir, exist_ok=True)
        new_df.to_csv(os.path.join(subdataset_dir, f"hest-{organ}.csv"))
        dfs[organ] = new_df


    for organ, df in dfs.items():
        if selected_ids is not None:
            ids = selected_ids[organ]
        else:
            ids = df['id'].values

        print("=" * 10)
        print(organ, len(ids))

        list_patterns = [
            f"**/{id}{suffix}"
            for id in ids
            for suffix in suffixes
        ]

        check_exist(list_patterns)

        # DEBUG: download subsets
        # list_patterns = list_patterns[:1]
        # DEBUG

        subdataset_dir = os.path.join(local_dir, f"hest-{organ}")
        subdatasets[organ] = (subdataset_dir, ids)
        if args.est:
            print(f"{organ}: " + estimate_download_size(list_patterns))
        else:
            download_hest(list_patterns, subdataset_dir)
        
    return subdatasets

def to_stflow_format(sub_dir, ids, create_splits=False):
    """
        create_splits=True, assume that there only 2 ids, pick
        the first one as train sample, the second one as test sample.
    """
    sub_dir = Path(sub_dir)
    dirs = ["st", "patches", "splits", "patches_vis"]
    dirs = [Path(dir) for dir in dirs]
    dirs = [sub_dir / dir for dir in dirs]
    adata_path, patches_path, splits_path, vis_path = dirs

    # adata
    new_adata_path = adata_path.parent / "adata"
    if adata_path.exists() and not new_adata_path.exists():
        adata_path.rename(new_adata_path)
    adata_path = new_adata_path


    # patches vis
    new_vis_path = vis_path.parent / Path("patches/vis")
    if vis_path.exists() and not new_vis_path.exists():
        shutil.move(vis_path, new_vis_path)
    vis_path = new_vis_path

    # splits
    if create_splits:
        splits_path.mkdir(exist_ok=True)
        # train
        data = [
            {
                "sample_id": ids[0],
                "patches_path": f"patches/{ids[0]}.h5",
                "expr_path": f"adata/{ids[0]}.h5ad"
            },
        ]

        df = pd.DataFrame(data)
        csv_path = splits_path / "train_0.csv"
        df.to_csv(csv_path, index=False)

        # test
        data = [
            {
                "sample_id": ids[1],
                "patches_path": f"patches/{ids[1]}.h5",
                "expr_path": f"adata/{ids[1]}.h5ad"
            },
        ]

        df = pd.DataFrame(data)
        csv_path = splits_path / "test_0.csv"
        df.to_csv(csv_path, index=False)

    


if __name__ == "__main__":
    # need:
    # create splits/train_0.csv, test_0.csv
    # var_50genes.json
     
    parser = argparse.ArgumentParser()
    parser.add_argument('--est', action='store_true', help='only estimate download size')
    parser.add_argument('--data_dir', default='./filtered_datasets/')
    args = parser.parse_args()

    login()
    csv_path = "hf://datasets/MahmoodLab/hest/HEST_v1_3_0.csv"
    organs =  ["Breast", "Kidney", "Liver", "Lung"]
    suffixes = [".h5ad", ".h5", "_patch_vis.jpg"]


    with open("selected_ids.json", "r", encoding="utf-8") as file:
        selected_ids = json.load(file)

    # selected_ids = None 

    subdatasets = download_with_filter(args, csv_path, organs, suffixes, selected_ids)

    for organ, sub_ids in subdatasets.items():
        sub, ids = sub_ids
        to_stflow_format(sub, ids, create_splits=selected_ids is not None)

    # create the same var_50genes.json for all subsets.
    organ2genes = dict()
    from read_gene_data import get_k_genes_from_df
    for organ, sub_ids in subdatasets.items():
        sub_dir = Path(sub_ids[0])
        adata_paths = sub_dir / 'adata'
        adata_paths = [adata_paths / f"{id}.h5ad" for id in sub_ids[1]]
        genes = get_k_genes_from_df(adata_paths, 50, 'var', sub_dir / 'selected_var_50genes.json')
        organ2genes[organ] = genes

    all_genes = set()
    for i in organ2genes.values():
        all_genes = all_genes | set(i)

    json_dict = {'genes': sorted(list(all_genes))}
    for organ, sub_ids in subdatasets.items():
        save_dir = Path(sub_ids[0]) / 'var_50genes.json'
        with open(save_dir, mode='w') as json_file:
            json.dump(json_dict, json_file)


    
    
