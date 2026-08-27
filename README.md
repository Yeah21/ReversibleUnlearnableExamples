# Project README

## Overview

This project focuses on generating adversarial perturbations, embedding watermarks into images, and evaluating poisoning performance across different target models. The pipeline consists of three main stages:

1. **Perturbation Generation**
2. **Watermark Embedding & Extraction Training**
3. **Protected Image Generation & Evaluation**

---

## Step 1: Generate Perturbations
Run perturbation.py to generate adversarial perturbations (example with ImageNetMini dataset). Run
````
python perturbation.py \
    --data_type ImageNetMini \
    --model_type resnet18 \
    --data_path your_data_path \
    --universal_stop_error 0.01 \
    --noise_shape 100,3,224,224 \
    --epsilon 8 \
    --step_size 0.4 \
    --save_path experiment \
    --train_step 100
````
Output:
Adversarial perturbations with budget = 8.
We provide the perturbations with budget =4&8 on ImageNetMini. Download from https://drive.google.com/drive/folders/1ICoW6YnuFXpz2hFxfoY1OP4NlJ88uCpj?usp=drive_link

## Step 2: Train Watermark Embedding & Extraction Network

We follow the MBRS watermarking method for training the encoder-decoder network.
We provide pretrained model weights trained on ImageNet, Download from https://drive.google.com/file/d/13qsHCwfrwBVOCubgRRC3Xx-igIEbkcKD/view?usp=sharing

After downloading, place the file `EncoderDecoder.pth` into `pretrained_model/`

DualDecoder Training. To address the interference caused by perturbations, we propose a DualDecoder method for robust watermark extraction.

Run

````
python dual_decoder_training.py \
    --data_type ImageNetMini \
    --data_path your_data_path \
    --pretrained_model_path pretrained_model \
    --message_length 64 \
    --image_h 256 \
    --image_w 256 \
    --with_diffusion \
    --batch_size 16 \
    --strength_factor 1 \
    --lr 0.001 \
    --epoch_number 50 \
    --epsilon 8 \
    --save_path experiment
````

Output:

Trained DualDecoder model for robust watermark extraction

## Step 3: Image Protection & Evaluation
Embed watermark and perturbations into original images to generate protected images, and evaluate poisoning performance on different target models.
Run


````
python image_protecting.py \
    --data_type ImageNetMini \
    --data_path your_data_path \
    --load_model_path pretrained_model \
    --load_dualdecoder_epoch 50 \
    --message_length 64 \
    --image_h 256 \
    --image_w 256 \
    --with_diffusion \
    --batch_size 16 \
    --epsilon 8 \
    --model_types 'resnet18','googlenet','mobilenetv2','densenet121','vgg19' \
    --save_path experiment
````
