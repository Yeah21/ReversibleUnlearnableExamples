#!/usr/bin/env bash

cd ../../
python image_protecting_.py \
        --data_type ImageNetMini \
        --data_path experiment/ImageNetMini-64-256-watermark_embedding \
        --load_model_path pretrained_model \
        --load_dualdecoder_epoch 6 \
        --message_length 64 \
        --image_h 256 \
        --image_w 256 \
        --batch_size 64 \
        --strength_factor 1.0 \
        --num_workers 8 \
        --epsilon 4 \
        --model_types 'vgg19'\
        --epochs 100\
        --save_path experiment
