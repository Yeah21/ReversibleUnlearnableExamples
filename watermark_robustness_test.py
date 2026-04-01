import os
import argparse
import numpy as np
import kornia
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import random
from PIL import Image
from network.Network import Network
from dataset import AuthorizedData, ProtectedData, WatermarkAttack
from utils.logging import setup_logger

parser = argparse.ArgumentParser(description='Watermark embedding')
parser.add_argument('--data_type', type=str, default='Pets', choices=['Pets', 'Car', 'ImageNetmini'])
parser.add_argument('--data_path', type=str, default='/home/wbz/data/pets')
parser.add_argument('--pretrained_model_path', type=str, default='pretrained_model')
parser.add_argument('--load_dualdecoder_epoch', type=int, default=6)
parser.add_argument('--message_length', type=int, default=64)
parser.add_argument('--with_diffusion', action='store_true')
parser.add_argument('--image_h', type=int, default=256)
parser.add_argument('--image_w', type=int, default=256)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--strength_factor', type=float, default=1.0)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--save_path', type=str, default='experiment')
args = parser.parse_args()

save_path = f'{args.save_path}/{args.data_type}-{args.message_length}-{args.image_h}-watermark_robustness'
data_path = f'{args.save_path}/{args.data_type}-{args.message_length}-{args.image_h}-watermark_embedding'
dualdecoder_path = f'{args.save_path}/{args.data_type}-{args.message_length}-{args.image_h}-dual_decoder_training/dual_decoder_{args.load_dualdecoder_epoch}.pth'
logger = setup_logger(save_path)
for arg in vars(args):
    logger.info("%s: %s" % (arg, getattr(args, arg)))
data_type = args.data_type+'Watermarked'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
network = Network(args.image_h, args.image_w, args.message_length, ["JpegTest(75)"],
                  device, args.batch_size, 0, args.with_diffusion)
network.load_encoder_decoder(os.path.join(args.pretrained_model_path, 'EncoderDecoder.pth'))
network.load_dual_decoder(dualdecoder_path, transfer=False)

transform = transforms.Compose([
    transforms.Resize(256),
    WatermarkAttack([
        # {'type': 'speckle', 'params': {'intensity': 0.01}},
        # {'type': 'resize', 'params': {'scale_factors': (2.0, 1.0)}},
        # {'type': 'resize', 'params': {'scale_factors': (0.5, 1.0)}},
        # {'type': 'salt_pepper', 'params': {'amount': 0.005}},
        # {'type': 'salt_pepper', 'params': {'amount': 0.01}},
        # {'type': 'median', 'params': {'size': 3}},
        # {'type': 'crop', 'params': {'radius': 0.9}},
        {'type': 'gaussian', 'params': {'std': 0.01}},
    ]),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

train_dataset = ProtectedData('experiment/Pets-64-256-with_perturbation-8', transform=transform)
# train_dataset = AuthorizedData('experiment/Pets-64-256-with_perturbation-8', transform=transform)
train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)


embedding_result = {
	"clean_error_rate": 0.0,
}

if os.path.exists(os.path.join(data_path, "message.npy")):
    message = np.load(os.path.join(data_path, "message.npy"))
else:
    rng = np.random.default_rng(seed=0)
    message = rng.choice([0, 1], (args.message_length))
    np.save(os.path.join(data_path, "message.npy"), message)


num = 0
message = torch.Tensor(message).to(device)
watermark_images = []
watermark_image_labels = []
network.encoder_decoder.eval()
network.dual_decoder.eval()
for i, (images, labels) in enumerate(train_dataloader):
    images = images.to(device)
    messages = message.repeat(len(images), 1)
    with torch.no_grad():
        clean_decoded_messages = network.dual_decoder(images)
        # clean_decoded_messages = network.encoder_decoder.decoder(images)
        # noised_image = network.encoder_decoder.noise([images, images])
        # clean_decoded_messages = network.encoder_decoder.decoder(noised_image)
        # noised_image = network.encoder_decoder.noise([images, images])
        # clean_decoded_messages = network.dual_decoder(noised_image)

    '''
    decoded message error rate
    '''
    clean_error_rate = network.decoded_message_error_rate_batch(messages, clean_decoded_messages)

    result = {
        "clean_error_rate": clean_error_rate,
    }

    for key in result:
        embedding_result[key] += float(result[key])

    num += 1

content = "Average: "
for key in embedding_result:
    content += key + "=" + str(f"%.4f"%(embedding_result[key] / num)) + ","
logger.info(content)
