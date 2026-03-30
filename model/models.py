# -*- coding: utf-8 -*-
"""
@Time: 2023/4/24 7:34 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights
from .Nets import SC_cnn, FemnistCNN, CharLSTM, SimpleCNN

def get_model(conf, pretrained=True):
	name = conf['model_name']
	if name == "resnet18":
		model = models.resnet18(pretrained=pretrained)
		num_ftrs = model.fc.in_features
		model.fc = nn.Linear(num_ftrs, conf['n_class'])
	elif name == "mobilenet_v2":
		model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
		num_ftrs = model.classifier[-1].in_features
		model.classifier[-1] = torch.nn.Linear(num_ftrs, conf['n_class'])
	elif name == "resnet50":
		model = models.resnet50(pretrained=pretrained)	
	elif name == "densenet121":
		model = models.densenet121(pretrained=pretrained)		
	elif name == "alexnet":
		model = models.alexnet(pretrained=pretrained)
	elif name == "vgg16":
		model = models.vgg16(pretrained=pretrained)
	elif name == "vgg19":
		model = models.vgg19(pretrained=pretrained)
	elif name == "inception_v3":
		model = models.inception_v3(pretrained=pretrained)
	elif name == "googlenet":		
		model = models.googlenet(pretrained=pretrained)
	elif name == "sc_cnn":
		model = SC_cnn()
	elif name == "femnist_cnn":
		model = FemnistCNN()
	elif name == "char_lstm":
		model = CharLSTM()
	elif name == "simple_cnn":
		model = SimpleCNN(n_classes=conf['n_class'])
	if torch.cuda.is_available():
		return model.cuda()
	else:
		return model 