# -*- coding: utf-8 -*-
"""
@Time: 2023/4/24 7:34 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""
import sys
import torch
import numpy as np
from loss import SCELoss
from model.models import get_model
from torch.utils.data import DataLoader, Dataset, sampler
from utils.plot import plot_confusion_matrix
from utils.Initialization import calculate_utility_loss, calculate_cosine_similarity, calculate_JS_div

class DatasetSpeech(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image = torch.from_numpy(self.dataset[self.idxs[item]][0])
        label = torch.from_numpy(np.array(self.dataset[self.idxs[item]][1]))

        return image, label

class Client(object):

	def __init__(self, conf, train_dataset, evaluation_dataset, dict_clients, id):
		self.conf = conf
		self.local_model = get_model(self.conf)
		self.client_id = id
		self.dict_clients = dict_clients
		self.train_dataset = train_dataset
		self.evaluation_dataset = evaluation_dataset
		self.train_indices = self.dict_clients[self.client_id]
		if self.conf["type"] == "speech" or self.conf['type'] == "realworld":
			self.train_loader = DataLoader(DatasetSpeech(self.train_dataset, self.train_indices), batch_size=conf["batch_size"], drop_last=True)
			self.eval_loader = DataLoader(DatasetSpeech(self.evaluation_dataset, np.arange(len(self.evaluation_dataset))), batch_size=conf["batch_size"])
		else:
			self.train_loader = DataLoader(self.train_dataset, batch_size=conf["batch_size"],
										sampler=torch.utils.data.sampler.SubsetRandomSampler(self.train_indices), drop_last=True)
			self.eval_loader = DataLoader(self.evaluation_dataset, batch_size=conf["batch_size"])

	def local_train(self, model):
		# ============ Print the distribution of local data ============ #
		# print ("The length of local data:", len(self.train_indices))
		# original_labels = np.array(self.train_dataset.targets)[list(self.dict_clients[self.client_id])].tolist()
		# for item in sorted(set(original_labels)):
		# 	print('Class %d has found %d' % (item, original_labels.count(item)))

		# ======= Load the global model to current local model ========= #
		for name, param in model.state_dict().items():
			self.local_model.state_dict()[name].copy_(param.clone())
		# ===== Define the optimization function for local training ==== #
		optimizer = torch.optim.Adam(self.local_model.parameters(), lr=self.conf['lr'])
		criterion = SCELoss(alpha=0.1, beta=1.0, num_classes=self.conf['n_class'])
		# ========= Perform local training ========= #
		self.local_model.train()
		for e in range(self.conf["local_epochs"]):
			for batch_id, batch in enumerate(self.train_loader):
				data, target = batch
				if torch.cuda.is_available():
					data = data.cuda()
					target = target.cuda()

				optimizer.zero_grad()
				output = self.local_model(data)
				if self.conf['loss'] == "sce":
					loss = criterion(output, target)
				else:
					loss = torch.nn.functional.cross_entropy(output, target)
				loss.backward()
				optimizer.step()
		diff = dict()
		for name, param in self.local_model.state_dict().items():
			diff[name] = (param - model.state_dict()[name])


		# == Perform local evaluation on test set === #
		# self.local_model.eval()
		# total_loss = 0.0
		# correct = 0
		# dataset_size = 0
		# for batch_id, batch in enumerate(self.eval_loader):
		# 	data, target = batch
		# 	dataset_size += data.size()[0]
		#
		# 	if torch.cuda.is_available():
		# 		data = data.cuda()
		# 		target = target.cuda()
		#
		# 	output = self.local_model(data)
		# 	total_loss += torch.nn.functional.cross_entropy(output, target, reduction='sum').item()  # sum up batch loss
		# 	pred = output.data.max(1)[1]  # get the index of the max log-probability
		# 	correct += pred.eq(target.data.view_as(pred)).cpu().sum().item()
		#
		# acc_test = float(correct) / float(dataset_size)
		# loss_test = total_loss / dataset_size
		# print("Evaluation on test data: Acc {} | Loss {}".format(acc_test, loss_test))
			
		return diff, len(self.train_indices)
		