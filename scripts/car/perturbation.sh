#!/usr/bin/env bash

cd ../../
python perturbation.py \
          --data_type Car \
          --model_type resnet18 \
          --train_batch_size 128 \
          --eval_batch_size 128 \
          --num_of_workers 8 \
          --data_path /home/wbz/data/stanford_car_classifiaction \
          --universal_stop_error 0.01 \
          --noise_shape 196 3 224 224 \
          --epsilon 8 \
          --step_size 0.4 \
          --save_path experiment
