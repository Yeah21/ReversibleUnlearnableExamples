import os
import argparse
import numpy as np
import kornia
import torch
import torchvision
from torch.utils.data import DataLoader
from network.Network import Network
from dataset import get_dataset
from utils.logging import setup_logger
from training import Training

parser = argparse.ArgumentParser(description='Image Protecting')
parser.add_argument('--data_type', type=str, default='Pets', choices=['Pets', 'Car', 'ImageNetmini'])
parser.add_argument('--data_path', type=str, default='/home/wbz/data/pets')
parser.add_argument('--load_model_path', type=str, default='pretrained_model')
parser.add_argument('--load_dualdecoder_epoch', type=int, default=6)
parser.add_argument('--message_length', type=int, default=64)
parser.add_argument('--image_h', type=int, default=256)
parser.add_argument('--image_w', type=int, default=256)
parser.add_argument('--with_diffusion', action='store_true')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--strength_factor', type=float, default=1.0)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--epsilon', default=8, type=float, help='perturbation epsilon')
parser.add_argument('--model_types', type=str, nargs='+', default=['resnet18', 'vgg19', 'googlenet', 'mobilenetv2', 'densenet121'])
parser.add_argument('--save_path', type=str, default='experiment')
args = parser.parse_args()

protected_path = f'{args.save_path}/{args.data_type}-{args.message_length}-{args.image_h}-with_perturbation-{args.epsilon}'
save_path = f'{args.save_path}/{args.data_type}-{args.message_length}-{args.image_h}-authorized'

logger = setup_logger(save_path, name='image_authorization')
for arg in vars(args):
    logger.info("%s: %s" % (arg, getattr(args, arg)))
data_type = args.data_type+'Authorized'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dataset, test_dataset, num_classes = get_dataset(args.data_type+'Authorized', protected_path, train_augmentation=True)
poisoning = Training(save_path=save_path, num_classes=num_classes, model_types=args.model_types, args=args)
train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
poisoning.poisoning(train_dataloader, test_dataloader)
