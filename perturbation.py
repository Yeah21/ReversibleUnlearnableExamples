import argparse
import collections
import datetime
import os
import shutil
import time

import numpy as np

import dataset
import mlconfig
import torch
from tqdm import tqdm
from torch.autograd import Variable
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.logging import setup_logger
from utils.get_model import get_model
# General Options
parser = argparse.ArgumentParser(description='ClasswiseNoise')
parser.add_argument('--data_type', type=str, default='ImageNetMini')
parser.add_argument('--model_type', type=str, default='resnet18')
# Datasets Options
parser.add_argument('--train_batch_size', default=128, type=int, help='train batch size')
parser.add_argument('--eval_batch_size', default=128, type=int, help='eval batch size')
parser.add_argument('--num_of_workers', default=8, type=int, help='workers for loader')
parser.add_argument('--data_path', type=str, default='/home/wbz/data/imagenet')
# Perturbation Options
parser.add_argument('--universal_stop_error', default=0.01, type=float)
parser.add_argument('--noise_shape', default=[100, 3, 224, 224], nargs='+', type=int, help='noise shape')
parser.add_argument('--epsilon', default=16, type=float, help='perturbation epsilon')
parser.add_argument('--step_size', default=0.4, type=float, help='perturb step size')
parser.add_argument('--save_path', type=str, default='experiment')
parser.add_argument('--train_step', default=100, type=int, help='victim model training step')
args = parser.parse_args()

save_path = f'{args.save_path}/{args.data_type}-perturbation-{args.epsilon}'
# Convert Eps
args.epsilon = args.epsilon / 255
args.step_size = args.step_size / 255
logger = setup_logger(save_path)

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

# Load Exp Configs
config_file = 'configs/'+args.data_type+'.yaml'
config = mlconfig.load(config_file)
config.set_immutable()
for key in config:
    logger.info("%s: %s" % (key, config[key]))

def entropy_loss(x):
    out = F.softmax(x, dim=1) * F.log_softmax(x, dim=1)
    out = -1.0 * out.sum(dim=1)
    return out.mean()

def min_entropy_attack(images, model, random_noise):
    """Perform minimum entropy attack."""
    perturb_img = images.data + random_noise
    perturb_img = Variable(torch.clamp(perturb_img, 0, 1), requires_grad=True)
    opt = torch.optim.SGD([perturb_img], lr=1e-3)
    opt.zero_grad()
    logits = model(perturb_img)
    loss = entropy_loss(logits)
    loss.backward()
    eta = args.step_size * perturb_img.grad.data.sign() * (-1)
    perturb_img = Variable(perturb_img.data + eta, requires_grad=True)
    eta = torch.clamp(perturb_img.data - images.data, -args.epsilon, args.epsilon)
    return eta

def min_min_attack(images, labels, model, random_noise):
    """Perform minimum entropy attack."""
    perturb_img = images.data + random_noise
    perturb_img = Variable(torch.clamp(perturb_img, 0, 1), requires_grad=True)
    opt = torch.optim.SGD([perturb_img], lr=1e-3)
    opt.zero_grad()
    logits = model(perturb_img)
    # loss = entropy_loss(logits)
    loss = torch.nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    eta = args.step_size * perturb_img.grad.data.sign() * (-1)
    perturb_img = Variable(perturb_img.data + eta, requires_grad=True)
    eta = torch.clamp(perturb_img.data - images.data, -args.epsilon, args.epsilon)
    return eta

def generation_perturbation(model, random_noise, data_loader):
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, weight_decay=config.weight_decay,
                                momentum=config.momentum)
    condition = True
    logger.info('=' * 20 + 'Searching Universal Perturbation' + '=' * 20)
    while condition:
        data_iter = iter(data_loader)
        for j in range(0, args.train_step):
            try:
                (images, labels) = next(data_iter)
            except:
                data_iter = iter(data_loader)
                (images, labels) = next(data_iter)
        # for _, (images, labels) in tqdm(enumerate(data_loader), total=len(data_loader)):
            acc_avg, ce_loss_avg = [], []
            images, labels = images.to(device), labels.to(device)
            train_imgs = torch.clip(images + random_noise[labels], 0, 1)
            # Victim model training
            model.train()
            for param in model.parameters():
                param.requires_grad = True
            optimizer.zero_grad()
            logits = model(train_imgs)
            acc = (logits.data.max(1)[1] == labels.data).float().sum()/ len(labels)
            acc_avg.append(acc.item())
            loss = torch.nn.CrossEntropyLoss()(logits, labels)
            loss.backward()
            ce_loss_avg.append(loss.item())
            optimizer.step()
        logger.info('training acc_avg: {:.2f}%, cross_entropy_loss: {:.4f}'.format(np.mean(acc_avg) * 100,
                                                                                   np.mean(ce_loss_avg)))
        for i in range(1):
            for _, (images, labels) in tqdm(enumerate(data_loader), total=len(data_loader)):
                images, labels = images.to(device), labels.to(device)
                # Add Class-wise Noise to each sample
                batch_noise = random_noise[labels]

                # Update universal perturbation
                model.eval()
                for param in model.parameters():
                    param.requires_grad = False

                eta = min_entropy_attack(images, model, batch_noise)
                # eta = min_min_attack(images, labels, model, batch_noise)
                class_noise_eta = collections.defaultdict(list)
                for i in range(len(eta)):
                    delta = eta[i]
                    class_noise_eta[labels[i].item()].append(delta.detach())

                for key in class_noise_eta:
                    delta = torch.stack(class_noise_eta[key]).mean(dim=0) - random_noise[key]
                    class_noise = random_noise[key] + delta
                    random_noise[key] = torch.clamp(class_noise, -args.epsilon, args.epsilon)
                random_noise = random_noise.to(device)
        # Eval termination conditions
        acc_avg, MI_loss_avg = [], []
        model = model.to(device)
        for i, (images, labels) in enumerate(data_loader):
            images, labels = images.to(device), labels.to(device)
            adv_images = torch.clip(images + random_noise[labels], 0, 1)
            with torch.no_grad():
                pred = model(adv_images)
            acc = (pred.data.max(1)[1] == labels.data).float().sum() / len(labels)
            loss = torch.nn.CrossEntropyLoss()(pred, labels)
            MI_loss_avg.append(loss.item())
            acc_avg.append(acc.item())
        logger.info('MI_Loss: {:.4f} Acc: {:.2f}%'.format(np.array(MI_loss_avg).mean(), np.array(acc_avg).mean()*100))
        condition = np.array(acc_avg).mean() < 1 - args.universal_stop_error
    return random_noise


def main():
    # Setup ENV
    # train_dataset, test_dataset, num_classes = dataset.get_dataset(args.data_type, args.data_path, train_augmentation=True)
    train_dataset, test_dataset, num_classes = dataset.get_dataset(args.data_type+'Perturbation', args.data_path, train_augmentation=True)
    logger.info("train_dataset: %s" % train_dataset)
    logger.info("test_dataset: %s" % test_dataset)
    train_loader = DataLoader(dataset=train_dataset, batch_size=128,
                               shuffle=True, pin_memory=True, drop_last=True,
                               num_workers=args.num_of_workers)
    test_loader = DataLoader(dataset=test_dataset, batch_size=args.eval_batch_size,
                              shuffle=False, pin_memory=True, drop_last=False,
                              num_workers=args.num_of_workers)
    model, num_classes = get_model(args.data_type, args.model_type)
    model = model.to(device)


    random_noise = torch.zeros(*args.noise_shape).to(device)
    perturbation = generation_perturbation(model, random_noise, train_loader)
    train_loader = DataLoader(dataset=train_dataset,
                               batch_size=args.train_batch_size,
                               shuffle=False, pin_memory=True, drop_last=False,
                               num_workers=args.num_of_workers)
    torch.save(perturbation, os.path.join(save_path, 'perturbation.pt'))


if __name__ == '__main__':
    for arg in vars(args):
        logger.info("%s: %s" % (arg, getattr(args, arg)))
    start = time.time()
    main()
    end = time.time()
    cost = (end - start) / 86400
    payload = "Running Cost %.2f Days \n" % cost
    logger.info(payload)
