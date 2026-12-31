#!/bin/bash

organ1="Breast"
organ2="Kidney"
organ3="Liver"
organ4="Lung"
set -ex

echo "========== Starting training: ${organ1} =========="

python stflow/app/flow/train.py \
        --datasets hest-${organ1} \
        --feature_encoder uni_v1_official \
        --source_dataroot "./dataset/" \
        --embed_dataroot "./dataset/embed_dataroot" \
        --save_dir "./results_dir/hest-${organ1}" \
        --batch_size 2 \
        --n_layers 4 \
        --epochs 200 \
        --n_sample_steps 5
cat results_dir/hest-${organ1}/test_uni_v1_official_spatial_transformer::*/hest-${organ1}/results_kfold.json
cp results_dir/hest-${organ1}/test_uni_v1_official_spatial_transformer::*/hest-${organ1}/split0/checkpoints/best.pth ./${organ1}.pth

# #####################################################

echo "========== Starting training: ${organ2} =========="

python stflow/app/flow/train.py \
        --datasets hest-${organ2} \
        --feature_encoder uni_v1_official \
        --source_dataroot "./dataset/" \
        --embed_dataroot "./dataset/embed_dataroot" \
        --save_dir "./results_dir/hest-${organ2}" \
        --batch_size 2 \
        --n_layers 4 \
        --epochs 200 \
        --n_sample_steps 5 \
        --load_path ${organ1}.pth
cat ./results_dir/hest-${organ2}/test_uni_v1_official_spatial_transformer::*/hest-${organ2}/results_kfold.json
cp results_dir/hest-${organ2}/test_uni_v1_official_spatial_transformer::*/hest-${organ2}/split0/checkpoints/best.pth ./${organ1}_${organ2}.pth

python stflow/app/flow/train.py \
        --datasets hest-${organ1} \
        --feature_encoder uni_v1_official \
        --source_dataroot "./dataset/" \
        --embed_dataroot "./dataset/embed_dataroot" \
        --save_dir "./results_dir/hest-${organ1}-${organ2}->${organ1}" \
        --batch_size 2 \
        --n_layers 4 \
        --epochs 200 \
        --n_sample_steps 5 \
        --load_path ${organ1}_${organ2}.pth \
        --test_only
cat ./results_dir/"hest-${organ1}-${organ2}->${organ1}"/test_uni_v1_official_spatial_transformer::*/hest-${organ1}/results_kfold.json

# #####################################################

echo "========== Starting training: ${organ3} =========="

python stflow/app/flow/train.py \
        --datasets hest-${organ3} \
        --feature_encoder uni_v1_official \
        --source_dataroot "./dataset/" \
        --embed_dataroot "./dataset/embed_dataroot" \
        --save_dir "./results_dir/hest-${organ3}" \
        --batch_size 2 \
        --n_layers 4 \
        --epochs 200 \
        --n_sample_steps 5 \
        --load_path ${organ1}_${organ2}.pth 
cat ./results_dir/hest-${organ3}/test_uni_v1_official_spatial_transformer::*/hest-${organ3}/results_kfold.json 
cp results_dir/hest-${organ3}/test_uni_v1_official_spatial_transformer::*/hest-${organ3}/split0/checkpoints/best.pth ./${organ1}_${organ2}_${organ3}.pth

python stflow/app/flow/train.py \
        --datasets hest-${organ1} \
        --feature_encoder uni_v1_official \
        --source_dataroot "./dataset/" \
        --embed_dataroot "./dataset/embed_dataroot" \
        --save_dir "./results_dir/hest-${organ1}-${organ2}-${organ3}->${organ1}" \
        --batch_size 2 \
        --n_layers 4 \
        --epochs 200 \
        --n_sample_steps 5 \
        --load_path ${organ1}_${organ2}_${organ3}.pth \
        --test_only
cat ./results_dir/"hest-${organ1}-${organ2}-${organ3}->${organ1}"/test_uni_v1_official_spatial_transformer::*/hest-${organ1}/results_kfold.json

python stflow/app/flow/train.py \
        --datasets hest-${organ2} \
        --feature_encoder uni_v1_official \
        --source_dataroot "./dataset/" \
        --embed_dataroot "./dataset/embed_dataroot" \
        --save_dir "./results_dir/hest-${organ1}-${organ2}-${organ3}->${organ2}" \
        --batch_size 2 \
        --n_layers 4 \
        --epochs 200 \
        --n_sample_steps 5 \
        --load_path ${organ1}_${organ2}_${organ3}.pth \
        --test_only
cat ./results_dir/"hest-${organ1}-${organ2}-${organ3}->${organ2}"/test_uni_v1_official_spatial_transformer::*/hest-${organ2}/results_kfold.json

#####################################################

echo "========== Starting training: ${organ4} =========="

python stflow/app/flow/train.py \
        --datasets hest-${organ4} \
        --feature_encoder uni_v1_official \
        --source_dataroot "./dataset/" \
        --embed_dataroot "./dataset/embed_dataroot" \
        --save_dir "./results_dir/hest-${organ4}" \
        --batch_size 2 \
        --n_layers 4 \
        --epochs 200 \
        --n_sample_steps 5 \
        --load_path ${organ1}_${organ2}_${organ3}.pth
cat ./results_dir/hest-${organ4}/test_uni_v1_official_spatial_transformer::*/hest-${organ4}/results_kfold.json
cp results_dir/hest-${organ4}/test_uni_v1_official_spatial_transformer::*/hest-${organ4}/split0/checkpoints/best.pth ./${organ1}_${organ2}_${organ3}_${organ4}.pth

python stflow/app/flow/train.py \
        --datasets hest-${organ1} \
        --feature_encoder uni_v1_official \
        --source_dataroot "./dataset/" \
        --embed_dataroot "./dataset/embed_dataroot" \
        --save_dir "./results_dir/hest-${organ1}-${organ2}-${organ3}-${organ4}->${organ1}" \
        --batch_size 2 \
        --n_layers 4 \
        --epochs 200 \
        --n_sample_steps 5 \
        --load_path ${organ1}_${organ2}_${organ3}_${organ4}.pth \
        --test_only
cat ./results_dir/"hest-${organ1}-${organ2}-${organ3}-${organ4}->${organ1}"/test_uni_v1_official_spatial_transformer::*/hest-${organ1}/results_kfold.json

python stflow/app/flow/train.py \
        --datasets hest-${organ2} \
        --feature_encoder uni_v1_official \
        --source_dataroot "./dataset/" \
        --embed_dataroot "./dataset/embed_dataroot" \
        --save_dir "./results_dir/hest-${organ1}-${organ2}-${organ3}-${organ4}->${organ2}" \
        --batch_size 2 \
        --n_layers 4 \
        --epochs 200 \
        --n_sample_steps 5 \
        --load_path ${organ1}_${organ2}_${organ3}_${organ4}.pth \
        --test_only
cat ./results_dir/"hest-${organ1}-${organ2}-${organ3}-${organ4}->${organ2}"/test_uni_v1_official_spatial_transformer::*/hest-${organ2}/results_kfold.json

python stflow/app/flow/train.py \
        --datasets hest-${organ3} \
        --feature_encoder uni_v1_official \
        --source_dataroot "./dataset/" \
        --embed_dataroot "./dataset/embed_dataroot" \
        --save_dir "./results_dir/hest-${organ1}-${organ2}-${organ3}-${organ4}->${organ3}" \
        --batch_size 2 \
        --n_layers 4 \
        --epochs 200 \
        --n_sample_steps 5 \
        --load_path ${organ1}_${organ2}_${organ3}_${organ4}.pth \
        --test_only
cat ./results_dir/"hest-${organ1}-${organ2}-${organ3}-${organ4}->${organ3}"/test_uni_v1_official_spatial_transformer::*/hest-${organ3}/results_kfold.json
