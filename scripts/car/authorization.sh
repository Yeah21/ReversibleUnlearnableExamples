#!/usr/bin/env bash

cd ../../
python image_authorization.py \
        --data_type Car \
        --data_path /home/wbz/data/stanford_car_classifiaction \
        --load_model_path pretrained_model \
        --load_dualdecoder_epoch 6 \
        --message_length 64 \
        --image_h 256 \
        --image_w 256 \
        --batch_size 64 \
        --strength_factor 1.0 \
        --num_workers 8 \
        --epsilon 8 \
        --model_types 'resnet18' 'vgg19' 'googlenet' 'mobilenetv2' 'densenet121' \
        --save_path experiment
