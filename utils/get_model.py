from torchvision.models import resnet18, vgg19, mobilenet_v2, googlenet, densenet121


def get_model(data_type, model_type):
    if data_type == 'CIFAR10':
        num_classes = 10
    elif data_type == 'ImageNetMini':
        num_classes = 100
    elif data_type == 'Pets':
        num_classes = 37
    elif data_type == 'Car':
        num_classes = 196
    else:
        raise ('{} is not implemented'.format(data_type))
    if model_type == 'resnet18':
        model = resnet18(num_classes=num_classes)
    elif model_type == 'densenet121':
        model = densenet121(num_classes=num_classes)
    elif model_type == 'vgg19':
        model = vgg19(num_classes=num_classes)
    elif model_type == 'mobilenetv2':
        model = mobilenet_v2(num_classes=num_classes)
    elif model_type == 'googlenet':
        model = googlenet(num_classes=num_classes)
    else:
        raise ('{} is not implemented'.format(model_type))
    return model, num_classes