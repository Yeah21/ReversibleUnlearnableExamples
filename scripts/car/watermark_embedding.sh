#!/usr/bin/env bash

cd ../../
python watermark_embedding.py \
          --data_type Car \
          --data_path /home/wbz/data/stanford_car_classifiaction \
          --pretrained_model_path pretrained_model \
          --message_length 64 \
          --image_h 256 \
          --image_w 256 \
          --batch_size 64 \
          --strength_factor 1.0 \
          --num_workers 8 \
          --save_path experiment
