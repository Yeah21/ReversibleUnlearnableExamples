import os
import argparse
import numpy as np
import kornia
import torch
import torchvision
from torch.utils.data import DataLoader
import time

from network.Network import Network
from dataset import get_dataset
from utils.logging import setup_logger

parser = argparse.ArgumentParser(description='Dual Decoder Training')
parser.add_argument('--data_type', type=str, default='ImageNetMini', choices=['Pets', 'Car', 'ImageNetMini'])
parser.add_argument('--data_path', type=str, default='/home/wbz/data/pets')
parser.add_argument('--pretrained_model_path', type=str, default='pretrained_model')
parser.add_argument('--message_length', type=int, default=64)
parser.add_argument('--image_h', type=int, default=256)
parser.add_argument('--image_w', type=int, default=256)
parser.add_argument('--with_diffusion', action='store_true')
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--strength_factor', type=float, default=1.0)
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--epoch_number', type=int, default=50)
parser.add_argument('--epsilon', default=8, type=float, help='perturbation epsilon')
parser.add_argument('--save_path', type=str, default='experiment')
args = parser.parse_args()

save_path = f'{args.save_path}/{args.data_type}-{args.message_length}-{args.image_h}-dual_decoder_training'
perturb_file = f'{args.save_path}/{args.data_type}-perturbation-{args.epsilon}/perturbation.pt'
assert os.path.exists(perturb_file)
perturbations = torch.load(perturb_file) * 2
perturbations = torchvision.transforms.Resize(args.image_h)(perturbations)
logger = setup_logger(save_path)
for arg in vars(args):
    logger.info("%s: %s" % (arg, getattr(args, arg)))
data_type = args.data_type+'Watermarked'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
network = Network(args.image_h, args.image_w, args.message_length, ["Combined([JpegMask(75),Jpeg(75),Identity()])"],
                  device, args.batch_size, args.lr, args.with_diffusion)
network.load_encoder_decoder(os.path.join(args.pretrained_model_path, 'EncoderDecoder.pth'))
network.load_dual_decoder(os.path.join(args.pretrained_model_path, 'EncoderDecoder.pth'), transfer=True)
train_dataset, test_dataset, _ = get_dataset(data_type, args.data_path, train_augmentation=True)
train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)


for epoch in range(args.epoch_number):
	running_result = {
		"clean_error_rate": 0.0,
		"noised_error_rate": 0.0,
		"psnr": 0.0,
		"ssim": 0.0
	}

	start_time = time.time()

	'''
	train
	'''
	num = 0
	for i, (images, labels) in enumerate(train_dataloader):
		images = images.to(device)
		perturbation = perturbations[labels]
		messages = torch.Tensor(np.random.choice([0, 1], (len(images), args.message_length))).to(device)
		result = network.train_dual_decoder(images, messages, perturbation)

		for key in result:
			running_result[key] += float(result[key])

		num += 1
	'''
	train results
	'''
	content = "Epoch " + str(epoch) + " : " + str(int(time.time() - start_time)) + "\n"
	for key in running_result:
		content += key + "=" + str(f"%.4f" % (running_result[key] / num)) + ","

	logger.info(content)

	'''
	validation
	'''

	val_result = {
		"clean_error_rate": 0,
		"jpeg_error_rate": 0,
		"clean_error_rate_w": 0,
		"jpeg_error_rate_w": 0,
		"psnr": 0,
		"ssim": 0,
		"psnr_w": 0,
		"ssim_w": 0,
	}

	start_time = time.time()


	num = 0
	for i, (images, labels) in enumerate(test_dataloader):
		images = images.to(device)
		perturbation = perturbations[labels]
		messages = torch.Tensor(np.random.choice([0, 1], (len(images), args.message_length))).to(device)
		result, (images, encoded_images, noised_images, messages, decoded_messages) = network.validation(images, messages, perturbation)

		for key in result:
			val_result[key] += float(result[key])

		num += 1

	'''
	validation results
	'''
	content = "Epoch " + str(epoch) + " : " + str(int(time.time() - start_time)) + "\n"
	for key in val_result:
		content += key + "=" + str(f"%.4f" % (val_result[key] / num)) + ","

	logger.info(content)

	'''
	save model
	'''
	path_dual_decoder = os.path.join(save_path, "dual_decoder_" + str(epoch) + ".pth")
	torch.save(network.dual_decoder.state_dict(), path_dual_decoder)
