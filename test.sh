#!/bin/bash


echo "==== First round starts ===="

nohup python train.py --method my --b1 1.0 --s2 1.0 --s3 1.0 --s4 1.0 --hidden_units 50 --cate_dim 5  --lr 1e-2 --num_epochs 10 --n_rounds 80 --item_num 12446 --num_proto 5 --device cuda:1 --output MovieLens1.txt > MovieLens1.log 2>&1 &
nohup python train.py --method my --b1 1.0 --s2 1.0 --s3 1.0 --s4 1.0 --hidden_units 50 --cate_dim 5  --lr 1e-2 --num_epochs 10 --n_rounds 80 --item_num 12446 --num_proto 2 --device cuda:2 --output MovieLens2.txt > MovieLens2.log 2>&1 &
wait
echo "+++end+++"
