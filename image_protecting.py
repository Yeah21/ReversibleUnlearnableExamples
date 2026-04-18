import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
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
parser.add_argument('--data_type', type=str, default='ImageNetMini', choices=['Pets', 'Car', 'ImageNetMini'])
parser.add_argument('--data_path', type=str, default='/slurm/datasets/imagenet')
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
parser.add_argument('--model_types', type=str, nargs='+', default=['resnet18', 'googlenet', 'mobilenetv2', 'densenet121', 'vgg19'])
parser.add_argument('--save_path', type=str, default='experiment')
args = parser.parse_args()

save_path = f'{args.save_path}/{args.data_type}-{args.message_length}-{args.image_h}-with_perturbation-{args.epsilon}'
logger = setup_logger(save_path, name='image_protecting')
dualdecoder_path = f'{args.save_path}/{args.data_type}-{args.message_length}-{args.image_h}-dual_decoder_training/dual_decoder_{args.load_dualdecoder_epoch}.pth'
perturb_file = f'{args.save_path}/{args.data_type}-perturbation-{args.epsilon}/perturbation.pt'
print(f'perturbation file {perturb_file}')
# perturb_file = f'{args.save_path}/{args.data_type}-perturbation-{args.epsilon}/load_epoch-10-perturbation.pt'
assert os.path.exists(perturb_file)
perturbations = torch.load(perturb_file)
perturbations = torchvision.transforms.Resize(args.image_h)(perturbations)
torch.save(perturbations, os.path.join(save_path, 'perturbation.pt'))
perturbations = perturbations * 2
for arg in vars(args):
    logger.info("%s: %s" % (arg, getattr(args, arg)))
data_type = args.data_type+'Watermarked'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
network = Network(args.image_h, args.image_w, args.message_length, ["JpegTest(75)"],
                  device, args.batch_size, 0, args.with_diffusion)
network.load_encoder_decoder(os.path.join(args.load_model_path, 'EncoderDecoder.pth'))
network.load_dual_decoder(dualdecoder_path, transfer=False)
train_dataset, test_dataset, num_classes = get_dataset(data_type, args.data_path, train_augmentation=False)
train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)


logger.info('Start Embedding')
embedding_result = {
    "clean_error_rate": 0,
    "noised_error_rate": 0,
    "clean_error_rate_w": 0,
    "noised_error_rate_w": 0,
    "psnr": 0,
    "ssim": 0,
    "psnr_w": 0,
    "ssim_w": 0,
}
if not (os.path.exists(os.path.join(save_path, 'potected_images.npy'))
    and os.path.exists(os.path.join(save_path, 'labels.npy'))):
    if os.path.exists(os.path.join(save_path, "message.npy")):
        message = np.load(os.path.join(save_path, "message.npy"))
    else:
        rng = np.random.default_rng(seed=0)
        message = rng.choice([0, 1], (args.message_length))
        np.save(os.path.join(save_path, "message.npy"), message)
    num = 0
    message = torch.Tensor(message).to(device)
    protected_images = []
    protected_labels = []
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
            encoded_images_w = encoded_images + perturbations[labels]
            clean_decoded_messages_w = network.dual_decoder(encoded_images_w)
            noised_images_w = network.encoder_decoder.noise([encoded_images_w, images+perturbations[labels]])
            noised_decoded_messages_w = network.dual_decoder(noised_images_w)

        psnr = kornia.losses.psnr_loss(encoded_images.detach(), images, 2).item()
        ssim = 1 - 2 * kornia.losses.ssim_loss(encoded_images.detach(), images, window_size=5, reduction="mean").item()
        psnr_w = kornia.losses.psnr_loss(encoded_images_w.detach(), images, 2).item()
        ssim_w = 1 - 2 * kornia.losses.ssim_loss(encoded_images_w.detach(), images, window_size=5, reduction="mean").item()

        encoded_images_w = (encoded_images_w.detach().cpu().numpy() * 0.5 + 0.5).transpose(0, 2, 3, 1) * 255.
        encoded_images_w = np.clip(encoded_images_w, 0, 255).astype(np.uint8)
        protected_images.extend(encoded_images_w)
        protected_labels.extend(labels.cpu().numpy())
        '''
        decoded message error rate
        '''
        clean_error_rate = network.decoded_message_error_rate_batch(messages, clean_decoded_messages)
        noised_error_rate = network.decoded_message_error_rate_batch(messages, noised_decoded_messages)
        clean_error_rate_w = network.decoded_message_error_rate_batch(messages, clean_decoded_messages_w)
        noised_error_rate_w = network.decoded_message_error_rate_batch(messages, noised_decoded_messages_w)

        result = {
            "clean_error_rate": clean_error_rate,
            "noised_error_rate": noised_error_rate,
            "clean_error_rate_w": clean_error_rate_w,
            "noised_error_rate_w": noised_error_rate_w,
            "psnr": psnr,
            "ssim": ssim,
            "psnr_w": psnr_w,
            "ssim_w": ssim_w,
        }

        for key in result:
            embedding_result[key] += float(result[key])

        num += 1

    content = "Average: "
    for key in embedding_result:
        content += key + "=" + str(f"%.4f"%(embedding_result[key] / num)) + ","
    logger.info(content)
    np.save(os.path.join(save_path, 'potected_images.npy'), protected_images)
    np.save(os.path.join(save_path, 'labels.npy'), protected_labels)
    logger.info("Saved protected_images.npy and labels.npy")

poisoning = Training(save_path=save_path, num_classes=num_classes, model_types=args.model_types, args=args)
train_dataset, test_dataset, num_classes = get_dataset(args.data_type+'Protected', save_path, train_augmentation=True)
train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
poisoning.poisoning(train_dataloader, test_dataloader)
# poisoning = Training(save_path = f'{args.save_path}/{args.data_type}-{args.message_length}-{args.image_h}', num_classes=num_classes, model_types=args.model_types, args=args)
# train_dataset, test_dataset, num_classes = get_dataset(args.data_type, '/home/wbz/data/pets', train_augmentation=True)
# train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
# test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
# poisoning.poisoning(train_dataloader, test_dataloader)
