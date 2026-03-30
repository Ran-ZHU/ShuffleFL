# -*- coding: utf-8 -*-
"""
@Time: 2023/4/24 7:34 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""

import torch
import numpy as np
from model.models import get_model
from torch.utils.data import DataLoader, Dataset, sampler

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

class Server(object):
	
	def __init__(self, conf, eval_dataset):
		self.conf = conf
		self.global_model = get_model(self.conf)
		if self.conf['type'] == "speech" or self.conf['type'] == "realworld":
			self.eval_loader = DataLoader(DatasetSpeech(eval_dataset, np.arange(len(eval_dataset))), batch_size=conf["batch_size"])
		else:
			self.eval_loader = torch.utils.data.DataLoader(eval_dataset, batch_size=self.conf["batch_size"], shuffle=False)

	def model_aggregate(self, diff_record):
		samples = []
		for i in range(len(diff_record)):
			samples.append(diff_record[i][1])
		prob_each_client = np.array(samples) / np.sum(samples)
		print('>>>>The number of samples per client:', samples)
		print('>>>>prob_each_client:', prob_each_client)

		for c in range(len(diff_record)):
			for name, data in self.global_model.state_dict().items():
				update_per_layer = diff_record[c][0][name] * prob_each_client[c]
				# if name == "classifier.1.weight":
				# 	print (update_per_layer)
				if data.type() != update_per_layer.type():
					data.add_(update_per_layer.to(torch.int64))
				else:
					data.add_(update_per_layer)
		# for name, params in self.global_model.state_dict().items():
		# 	if name == "classifier.1.weight":
		# 		print (params)

	def device_aggregate(self, diff_record_user, candidates_user):
		diff_record = {}
		for idx, user in enumerate(candidates_user):
			diff_tmp = diff_record_user[user]
			samples = []
			for i in range(len(diff_tmp)):
				samples.append(diff_tmp[i][1])
			prob_each_client = np.array(samples) / np.sum(samples)

			weight_accumulator = {}
			for name, params in self.global_model.state_dict().items():
				weight_accumulator[name] = torch.zeros_like(params)

			for d in range(len(diff_tmp)):
				for name, data in self.global_model.state_dict().items():
					update_per_layer = diff_tmp[d][0][name] * prob_each_client[d]

					if data.type() != update_per_layer.type():
						weight_accumulator[name].add_(update_per_layer.to(torch.int64))
					else:
						weight_accumulator[name].add_(update_per_layer)

			diff_record[idx] = (weight_accumulator, np.sum(samples))

		return diff_record



	def model_eval(self):
		self.global_model.eval()
		total_loss = 0.0
		correct = 0
		dataset_size = 0
		pred_list = []
		all_labels_list = []
		record_results = []

		for batch_id, batch in enumerate(self.eval_loader):
			data, target = batch
			dataset_size += data.size()[0]

			if torch.cuda.is_available():
				data = data.cuda()
				target = target.cuda()

			output = self.global_model(data)
			_, pred_record = torch.max(output, 1)
			pred_list.extend(pred_record.cpu().numpy())
			all_labels_list.extend(target.cpu().numpy())

			total_loss += torch.nn.functional.cross_entropy(output, target, reduction='sum').item()  # sum up batch loss
			pred = output.data.max(1)[1]  # get the index of the max log-probability
			correct += pred.eq(target.data.view_as(pred)).cpu().sum().item()

		acc = float(correct) / float(dataset_size)
		total_l = total_loss / dataset_size
		record_results.append(all_labels_list)
		record_results.append(pred_list)

		return acc, total_l, record_results