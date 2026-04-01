import os.path

import torch
from torch.optim import SGD
import torch.nn as nn
from torchvision.models.googlenet import googlenet
import models
from utils.logging import setup_logger

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


class Training():
    def __init__(self, model_types=None, num_classes=10, save_path=None,
                 data_aug=False, adv_training=False, lr=0.01, epochs=60, args=None):
        if model_types is None:
            # model_types = ['ResNet18', 'GoogLeNet', 'MobileNetV2', 'VGG19', 'DenseNet121']
            model_types = ['resnet18', 'googlenet', 'mobilenetv2', 'densenet121']
        self.model_types = model_types
        self.num_classes = num_classes
        self.data_aug = data_aug
        self.adv_training = adv_training
        self.lr = lr
        self.epochs = epochs
        self.optimizer = None
        self.model = None
        self.saving_path = None
        assert not (self.adv_training and self.data_aug), \
            'adversarial training and strong data augmentation are incompatible!'

        self.criterion = nn.CrossEntropyLoss()
        self.global_step = 0
        self.logger = None
        self.model_type = None
        self.save_path=save_path
        self.args = args

    def param_reset(self, model_type):
        self.model_type = model_type
        self.global_step = 0
        self.get_saving_path(model_type)
        self.get_target_model(model_type)
        self.logger = setup_logger(self.saving_path+'/log.log', name=model_type)
        for arg in vars(self.args):
            self.logger.info(f'{arg}:{getattr(self.args, arg)}')

    def get_target_model(self, model_type):
        model_zoo = {
            'ResNet18': models.ResNet18,
            'GoogLeNet': models.GoogLeNet,
            'MobileNetV2': models.MobileNetV2,
            'VGG19': models.VGG19,
            'DenseNet121': models.DenseNet121,
            'resnet18': models.resnet18,
            'googlenet': googlenet,
            'mobilenetv2': models.mobilenet_v2,
            'vgg19': models.vgg19,
            'densenet121': models.densenet121,
        }
        if model_type in model_zoo:
            self.model = model_zoo[model_type](num_classes=self.num_classes).to(device)
            self.optimizer = SGD(self.model.parameters(), lr=self.lr,
                                 weight_decay=5.e-4, momentum=0.9)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, self.epochs)
        else:
            raise model_type + ' is not implemented in model zoo!'
        # if hasattr(models, model_type):
        #     self.model = getattr(models, model_type)(self.num_classes).to(device)
        #     self.optimizer = SGD(self.model.parameters(), lr=self.lr,
        #                          weight_decay=5.e-4, momentum=0.9)
        #     self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, self.epochs)
        # else:
        #     raise f'{model_type} is not implemented in model zoo!'

    def saving_model(self, train_acc, test_acc, epoch):
        state = {
            # 'net': self.model.state_dict(),
            'train_acc': train_acc,
            'test_acc': test_acc,
            'epoch': epoch,
        }
        torch.save(state, os.path.join(self.saving_path, 'checkpoint.pth'))

    def get_saving_path(self, model_type):
        saving_path = os.path.join(self.save_path, model_type)
        if not os.path.exists(saving_path):
            os.makedirs(saving_path)
        self.saving_path = saving_path
        return saving_path

    def adversarial_training(self, dataloader):
        return None, None

    def dataaug_training(self, dataloader):
        return None, None

    def training(self, dataloader, epoch):
        self.logger.info(f'====================Training Epoch {epoch}====================')
        train_loss = correct = total = 0
        log_frequency = 100
        self.model.train()
        for index, (images, labels) in enumerate(dataloader):
            images, labels = images.to(device), labels.to(device)
            self.optimizer.zero_grad()
            logits = self.model(images)
            if hasattr(logits, 'logits'):
                logits = logits.logits
            loss = self.criterion(logits, labels)
            loss.backward()

            # grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()

            train_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            self.global_step += 1
            if self.global_step % log_frequency == 0 or index == len(dataloader)-1:
                info = f"epoch={epoch}\tglobal_step={self.global_step}\ttraining_acc={(correct / total * 100):.2f}%\t" \
                       f"training_loss={(train_loss / (index + 1)):.4f}\tlr={self.optimizer.param_groups[0]['lr']:.4f}"
                self.logger.info(info)
        return (correct / total * 100)

    def testing(self, dataloader, epoch):
        self.logger.info(f'====================Eval Epoch {epoch}====================')
        test_loss = correct = total = index = 0
        self.model.eval()
        for index, (images, labels) in enumerate(dataloader):
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                logits = self.model(images)
            loss = self.criterion(logits, labels)
            test_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        info = f'epoch={epoch}\ttarget_model={self.model_type}\ttesting_acc={(correct / total * 100):.2f}%\t' \
               f'testing_loss={(test_loss / (index + 1)):.4f}'
        self.logger.info(info)
        return (correct / total * 100)

    def poisoning(self, train_dataloader, test_dataloader):
        for model_type in self.model_types:
            self.param_reset(model_type)
            for epoch in range(self.epochs):
                if self.adv_training:
                    train_acc = self.adversarial_training(train_dataloader)
                elif self.data_aug:
                    train_acc = self.dataaug_training(train_dataloader)
                else:
                    train_acc = self.training(train_dataloader, epoch)

                test_acc = self.testing(test_dataloader, epoch)
                self.scheduler.step()
            self.saving_model(train_acc, test_acc, epoch)


if __name__ == '__main__':
    import torchvision
    import torchvision.transforms as transforms
    poisoning = Training('experiment/poisoning/perturbation_CIFAR10')
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    test_transform = transforms.Compose([transforms.ToTensor()])
    train_data = torchvision.datasets.CIFAR10(root='~/data', train=True,
                                              download=True, transform=train_transform)
    test_data = torchvision.datasets.CIFAR10(root='~/data', train=False,
                                             download=True, transform=test_transform)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=128, shuffle=True, num_workers=2)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=100, shuffle=False, num_workers=2)

    poisoning.poisoning(train_dataloader, test_dataloader)

