#!/usr/bin/env bash

cd ../../
python perturbation.py \
          --data_type ImageNetMini \
          --model_type resnet18 \
          --train_batch_size 128 \
          --eval_batch_size 128 \
          --num_of_workers 8 \
          --train_step 100 \
          --data_path experiment/ImageNetMini-64-256-watermark_embedding \
          --universal_stop_error 0.01 \
          --noise_shape 100 3 224 224 \
          --epsilon 4 \
          --step_size 0.4 \
          --save_path experiment
