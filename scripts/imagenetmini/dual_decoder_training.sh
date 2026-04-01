#!/usr/bin/env bash

cd ../../
python dual_decoder_training.py \
        --data_type ImageNetMini \
        --data_path /home/wbz/data/imagenet \
        --pretrained_model_path pretrained_model \
        --image_h 256 \
        --image_w 256 \
        --batch_size 16 \
        --strength_factor 1.0 \
        --lr 0.001 \
        --num_workers 8 \
        --epoch_number 1 \
        --epsilon 4 \
        --save_path experiment
