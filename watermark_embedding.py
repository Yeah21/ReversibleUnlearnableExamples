import os
import argparse
import numpy as np
import kornia
import torch
from torch.utils.data import DataLoader
from network.Network import Network
from dataset import get_dataset
from utils.logging import setup_logger

parser = argparse.ArgumentParser(description='Watermark embedding')
parser.add_argument('--data_type', type=str, default='ImageNetMini', choices=['Pets', 'Car', 'ImageNetMini'])
parser.add_argument('--data_path', type=str, default='/slurm/datasets/imagenet')
parser.add_argument('--pretrained_model_path', type=str, default='pretrained_model')
parser.add_argument('--message_length', type=int, default=64)
parser.add_argument('--image_h', type=int, default=256)
parser.add_argument('--image_w', type=int, default=256)
parser.add_argument('--with_diffusion', action='store_true')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--strength_factor', type=float, default=1.0)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--save_path', type=str, default='experiment')
args = parser.parse_args()

save_path = f'{args.save_path}/{args.data_type}-{args.message_length}-{args.image_h}-watermark_embedding'
logger = setup_logger(save_path)
for arg in vars(args):
    logger.info("%s: %s" % (arg, getattr(args, arg)))
data_type = args.data_type+'Watermarked'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
network = Network(args.image_h, args.image_w, args.message_length, ["JpegTest(75)"],
                  device, args.batch_size, 0, args.with_diffusion)
network.load_encoder_decoder(os.path.join(args.pretrained_model_path, 'EncoderDecoder.pth'))
train_dataset, test_dataset, _ = get_dataset(data_type, args.data_path, train_augmentation=False)
train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)


logger.info('Start Embedding')
embedding_result = {
	"clean_error_rate": 0.0,
	"noised_error_rate": 0.0,
	"psnr": 0.0,
	"ssim": 0.0
}

if os.path.exists(os.path.join(save_path, "message.npy")):
    message = np.load(os.path.join(save_path, "message.npy"))
else:
    rng = np.random.default_rng(seed=0)
    message = rng.choice([0, 1], (args.message_length))
    np.save(os.path.join(save_path, "message.npy"), message)
num = 0
message = torch.Tensor(message).to(device)
watermark_images = []
watermark_image_labels = []
for i, (images, labels) in enumerate(train_dataloader):
    images = images.to(device)
    network.encoder_decoder.eval()
    messages = message.repeat(len(images), 1)
    with torch.no_grad():
        encoded_images = network.encoder_decoder.encoder(images, messages).detach()
        encoded_images = images + (encoded_images - images) * args.strength_factor
        clean_decoded_messages = network.encoder_decoder.decoder(encoded_images)
        noised_images = network.encoder_decoder.noise([encoded_images, images])
        noised_decoded_messages = network.encoder_decoder.decoder(noised_images)

    psnr = kornia.losses.psnr_loss(encoded_images.detach(), images, 2).item()
    ssim = 1 - 2 * kornia.losses.ssim_loss(encoded_images.detach(), images, window_size=5, reduction="mean").item()
    encoded_images = (encoded_images.detach().cpu().numpy() * 0.5 + 0.5).transpose(0, 2, 3, 1) * 255.
    encoded_images = np.clip(encoded_images, 0, 255).astype(np.uint8)
    watermark_images.extend(encoded_images)
    watermark_image_labels.extend(labels.cpu().numpy())
    '''
    decoded message error rate
    '''
    clean_error_rate = network.decoded_message_error_rate_batch(messages, clean_decoded_messages)
    noised_error_rate = network.decoded_message_error_rate_batch(messages, noised_decoded_messages)

    result = {
        "clean_error_rate": clean_error_rate,
        "noised_error_rate": noised_error_rate,
        "psnr": psnr,
        "ssim": ssim,
    }

    for key in result:
        embedding_result[key] += float(result[key])

    num += 1

content = "Average: "
for key in embedding_result:
    content += key + "=" + str(f"%.4f"%(embedding_result[key] / num)) + ","
logger.info(content)
np.save(os.path.join(save_path, 'watermark_images.npy'), watermark_images)
np.save(os.path.join(save_path, 'labels.npy'), watermark_image_labels)
logger.info("Saved watermark_images.npy and labels.npy")