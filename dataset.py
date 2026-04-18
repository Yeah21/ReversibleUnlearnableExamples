import os
import numpy as np
import torch
import torchvision.datasets
from PIL import Image, ImageFilter
from torchvision.transforms import transforms
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
import random
import mlconfig


transform_options = {
    "CIFAR10": {
        "train_transform": transforms.Compose([transforms.RandomCrop(32, padding=4),
                            transforms.RandomHorizontalFlip(),
                            transforms.ToTensor()]),
        "test_transform": transforms.Compose([transforms.ToTensor()])},
    "ImageNet": {
        "train_transform": transforms.Compose([
                            transforms.RandomResizedCrop(224,scale=(0.8,1)),
                            transforms.RandomHorizontalFlip(),
                            transforms.ToTensor()]),
        "test_transform": transforms.Compose([
                           transforms.Resize(256),
                           transforms.CenterCrop(224),
                           transforms.ToTensor()])},
    "ImageNetWatermarked": {
        "train_transform": transforms.Compose([
            transforms.Resize((int(256 * 1.1), int(256 * 1.1))),
            transforms.RandomCrop((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])]),
        "test_transform": transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])},
    'Pets': {
        'train_transform': transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor()]),
        'test_transform': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor()])},
    'PetsWatermarked': {
        'train_transform': transforms.Compose([
            # transforms.Resize((int(256 * 1.1), int(256 * 1.1))),
            # transforms.RandomCrop((256, 256)),
            transforms.Resize(256),
            transforms.RandomCrop(256),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])]),
        'test_transform': transforms.Compose([
            # transforms.Resize((int(256 * 1.1), int(256 * 1.1))),
            # transforms.CenterCrop((256, 256)),
            transforms.Resize(256),
            transforms.RandomCrop(256),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])},
}
transform_options['ImageNetMini'] = transform_options['ImageNet']
transform_options['ImageNetMiniProtected'] = transform_options['ImageNet']
transform_options['ImageNetMiniPerturbation'] = transform_options['ImageNet']
transform_options['PetsProtected'] = transform_options['Pets']
transform_options['PetsAuthorized'] = transform_options['Pets']
transform_options['ImageNetMiniWatermarked'] = transform_options['ImageNetWatermarked']
transform_options['Car'] = transform_options['ImageNet']
transform_options['CarProtected'] = transform_options['Car']
transform_options['CarAuthorized'] = transform_options['Car']
transform_options['CarWatermarked'] = transform_options['PetsWatermarked']


class ImageNetMini(datasets.ImageNet):
    def __init__(self, root, split='train', **kwargs):
        super(ImageNetMini, self).__init__(root, split=split, **kwargs)
        self.new_targets = []
        self.new_images = []
        for i, (file, cls_id) in enumerate(self.imgs):
            if cls_id <= 99:
                self.new_targets.append(cls_id)
                self.new_images.append((file, cls_id))
        self.imgs = self.new_images
        self.targets = self.new_targets
        self.samples = self.imgs
        print(len(self.samples))
        print(len(self.targets))

class imagenetmini_dataset(Dataset):
    def __init__(self, root, split='train', transforms=None):
        self.root = root
        self.labels = []
        self.images = []
        self.transforms = transforms
        base_file = os.path.join(root, split)
        for class_name in sorted(os.listdir(base_file)):
            label = int(class_name)
            if label <= 99:
                for file_name in sorted(os.listdir(os.path.join(base_file, class_name))):
                    self.images.append(os.path.join(base_file, class_name, file_name))
                    self.labels.append(label)

    def __len__(self):
        return len(self.images)

    def __str__(self):
        body = [f"Number of datapoints: {self.__len__()}"]
        if self.root is not None:
            body.append(f"Root location: {self.root}")
        if hasattr(self, "transforms") and self.transforms is not None:
            body += [repr(self.transforms)]
        lines = [line for line in body]
        return "\n".join(lines)

    def __getitem__(self, item):
        label = self.labels[item]
        image = Image.open(self.images[item]).convert('RGB')
        if self.transforms is not None:
            image = self.transforms(image)
        return image, label

class cifar10_dataset(Dataset):
    def __init__(self, root, split='train', transforms=None):
        self.root = root
        self.labels = []
        self.images = []
        self.transforms = transforms
        base_file = os.path.join(root, split)
        for class_name in sorted(os.listdir(base_file)):
            label = int(class_name)
            for file_name in sorted(os.listdir(os.path.join(base_file, class_name))):
                self.images.append(Image.open((os.path.join(base_file, class_name, file_name))).convert('RGB'))
                self.labels.append(label)

    def __len__(self):
        return len(self.images)

    def __str__(self):
        body = [f"Number of datapoints: {self.__len__()}"]
        if self.root is not None:
            body.append(f"Root location: {self.root}")
        if hasattr(self, "transforms") and self.transforms is not None:
            body += [repr(self.transforms)]
        lines = [line for line in body]
        return "\n".join(lines)

    def __getitem__(self, item):
        label = self.labels[item]
        image = self.images[item]
        if self.transforms is not None:
            image = self.transforms(image)
        return image, label


class Pets(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.labels = []
        self.images = []
        self.transform = transform
        if train:
            base_file = os.path.join(root, 'train')
        else:
            base_file = os.path.join(root, 'test')
        for class_name in sorted(os.listdir(base_file)):
            label = int(class_name)
            for file_name in sorted(os.listdir(os.path.join(base_file, class_name))):
                self.images.append(os.path.join(base_file, class_name, file_name))
                self.labels.append(label)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, item):
        label = self.labels[item]
        image = Image.open(self.images[item]).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class Car(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.labels = []
        self.images = []
        self.transform = transform
        if train:
            base_file = os.path.join(root, 'train')
        else:
            base_file = os.path.join(root, 'test')
        for class_name in sorted(os.listdir(base_file)):
            label = int(class_name)
            for file_name in sorted(os.listdir(os.path.join(base_file, class_name))):
                self.images.append(os.path.join(base_file, class_name, file_name))
                self.labels.append(label)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, item):
        label = self.labels[item]
        image = Image.open(self.images[item]).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label

class ProtectedData(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        self.images = np.load(os.path.join(root, 'potected_images.npy'))
        self.labels = np.load(os.path.join(root, 'labels.npy'))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, item):
        label = self.labels[item]
        image = Image.fromarray(self.images[item]).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class WatermarkedData(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        self.images = np.load(os.path.join(root, 'watermark_images.npy'))
        self.labels = np.load(os.path.join(root, 'labels.npy'))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, item):
        label = self.labels[item]
        image = Image.fromarray(self.images[item]).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label

class AuthorizedData(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        self.images = np.load(os.path.join(root, 'potected_images.npy'))
        self.labels = np.load(os.path.join(root, 'labels.npy'))
        perturb_file = os.path.join(root, 'perturbation.pt')
        assert os.path.exists(perturb_file)
        self.perturb = (torch.load(perturb_file).cpu().numpy() * 255.).transpose(0, 2, 3, 1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, item):
        label = self.labels[item]
        image = np.clip(self.images[item] - self.perturb[label], 0, 255).astype(np.uint8)
        image = Image.fromarray(image).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label

def get_dataset(data_type, data_path, train_augmentation=True):
    train_transform = transform_options[data_type]['train_transform']
    test_transform = transform_options[data_type]['test_transform']
    if not train_augmentation:
        train_transform = test_transform
    if data_type == 'ImageNetMini':
        train_dataset = ImageNetMini(data_path, split='train', transform=train_transform)
        test_dataset = ImageNetMini(data_path, split='val', transform=test_transform)
        num_classes = 100
    elif data_type == 'ImageNetMiniPerturbation':
        train_dataset = WatermarkedData(root=data_path, transform=train_transform)
        test_dataset = ImageNetMini(root='/home/wbz/data/imagenet', split='val', transform=test_transform)
        num_classes = 100
    elif data_type == 'ImageNetMiniWatermarked':
        train_dataset = WatermarkedData(root=data_path, transform=train_transform)
        test_dataset = ImageNetMini(root='/home/wbz/data/imagenet', split='val', transform=test_transform)
        num_classes = 100
    elif data_type == 'ImageNetMiniProtected':
        train_dataset = ProtectedData(root=data_path, transform=train_transform)
        test_dataset = ImageNetMini(root='/home/wbz/data/imagenet', split='val', transform=test_transform)
        num_classes = 100
    elif data_type == 'CIFAR10':
        train_dataset = cifar10_dataset(root=data_path, split='train', transforms=train_transform)
        test_dataset = cifar10_dataset(root=data_path, split='test', transforms=test_transform)
        num_classes = 10
    elif data_type == 'Pets' or data_type == 'PetsWatermarked':
        train_dataset = Pets(root=data_path, train=True, transform=train_transform)
        test_dataset = Pets(root=data_path, train=False, transform=test_transform)
        num_classes = 37
    elif data_type == 'PetsProtected':
        train_dataset = ProtectedData(root=data_path, transform=train_transform)
        test_dataset = Pets(root='/home/wbz/data/pets', train=False, transform=test_transform)
        num_classes = 37
    elif data_type == 'PetsAuthorized':
        train_dataset = AuthorizedData(root=data_path, transform=train_transform)
        test_dataset = Pets(root='/home/wbz/data/pets', train=False, transform=test_transform)
        num_classes = 37
    elif data_type == 'Car' or data_type == 'CarWatermarked':
        train_dataset = Car(root=data_path, train=True, transform=train_transform)
        test_dataset = Car(root=data_path, train=False, transform=test_transform)
        num_classes = 196
    elif data_type == 'CarProtected':
        train_dataset = ProtectedData(root=data_path, transform=train_transform)
        test_dataset = Car(root='/home/wbz/data/stanford_car_classifiaction', train=False, transform=test_transform)
        num_classes = 196
    elif data_type == 'CarAuthorized':
        train_dataset = AuthorizedData(root=data_path, transform=train_transform)
        test_dataset = Car(root='/home/wbz/data/stanford_car_classifiaction', train=False, transform=test_transform)
        num_classes = 196
    else:
        raise ValueError('Not supported dataset')
    return train_dataset, test_dataset, num_classes



class WatermarkAttack:
    def __init__(self, attack_sequence):
        """
        参数说明：
        attack_sequence: 攻击顺序配置列表，每个元素为字典格式：
            {
                'type': 攻击类型名称,
                'params': 该攻击的参数字典
            }
        示例配置：
        [
            {'type': 'speckle', 'params': {'intensity': 0.01}},
            {'type': 'resize', 'params': {'scale_factors': (2.0, 0.5)}},
            {'type': 'crop', 'params': {'crop_ratio': 0.8}}
        ]
        """
        self.attack_sequence = attack_sequence
        self.attack_methods = {
            'speckle': self.apply_speckle,
            'salt_pepper': self.apply_salt_pepper,
            'median': self.apply_median,
            'resize': self.apply_resize,
            'crop': self.apply_crop,
            'gaussian': self.apply_gaussian,
        }

    def __call__(self, img):
        """按顺序执行预定义的攻击流程"""
        for attack in self.attack_sequence:
            method = self.attack_methods[attack['type']]
            img = method(img, **attack['params'])
        return img

    # 以下为具体攻击实现 =================================
    def apply_speckle(self, img, intensity=0.01):
        """乘性Speckle噪声"""
        img_np = np.array(img, dtype=np.float32) / 255.0
        noise = np.random.normal(0, intensity, img_np.shape)
        noisy = img_np + img_np * noise
        return Image.fromarray(np.uint8(np.clip(noisy * 255, 0, 255)))

    def apply_salt_pepper(self, img, amount=0.005, salt_ratio=0.5):
        """椒盐噪声 (salt_ratio控制盐噪声比例)"""
        img_np = np.array(img)
        h, w, c = img_np.shape
        num_pixels = int(amount * h * w)

        # 盐噪声
        salt_num = int(num_pixels * salt_ratio)
        coords = [np.random.randint(0, i - 1, salt_num) for i in [h, w]]
        img_np[coords[0], coords[1]] = [255, 255, 255]

        # 椒噪声
        pepper_num = num_pixels - salt_num
        coords = [np.random.randint(0, i - 1, pepper_num) for i in [h, w]]
        img_np[coords[0], coords[1]] = [0, 0, 0]

        return Image.fromarray(img_np)

    def apply_median(self, img, size=3):
        """中值滤波"""
        return img.filter(ImageFilter.MedianFilter(size=size))

    def apply_resize(self, img, scale_factors=(2.0, 0.5), methods=('BICUBIC', 'NEAREST')):
        """多级缩放攻击"""
        w, h = img.size
        for scale, method in zip(scale_factors, methods):
            new_size = (int(w * scale), int(h * scale))
            img = img.resize(new_size, getattr(Image, method))
        return img

    def apply_crop(self, img, crop_ratio=0.7, restore_size=True):
        """中心裁剪+尺寸恢复"""
        w, h = img.size
        new_w, new_h = int(w * crop_ratio), int(h * crop_ratio)
        left = (w - new_w) // 2
        top = (h - new_h) // 2
        cropped = img.crop((left, top, left + new_w, top + new_h))
        return cropped.resize((w, h)) if restore_size else cropped

    def apply_gaussian(self, img, mean=0, std=0.05):
        """
        加性高斯噪声
        参数：
            mean : 噪声均值 (默认0)
            std  : 噪声标准差 (建议范围0.01-0.1)
        """
        img_np = np.array(img, dtype=np.float32)

        # 生成高斯噪声
        noise = np.random.normal(mean, std * 255, img_np.shape)

        # 添加噪声并截断
        noisy = np.clip(img_np + noise, 0, 255)

        return Image.fromarray(noisy.astype(np.uint8))