# -*- coding: utf-8 -*-
"""
@Time: 2023/4/25 10:13 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""
import csv
import os
import warnings

import librosa
import numba
import numpy as np

CLASSES = ['up', 'two', 'sheila', 'zero', 'yes', 'five', 'one', 'happy', 'marvin', 'no', 'go', 'seven',
		   'eight', 'tree', 'stop', 'down', 'forward', 'learn', 'house', 'three', 'six', 'backward', 'dog',
		   'cat', 'wow', 'left', 'off', 'on', 'four', 'visual', 'nine', 'bird', 'right', 'follow', 'bed']

class SPEECH():
	"""
	Args:
		root (string): Root directory of dataset where "Speech/processed/training.pt" and "Speech/processed/test.pt" exist.
		train (bool, optional): If True, downloads the dataset from "training.pt", otherwise from "test.pt".
		download (bool, optional): If True, donloads the dataset from the internet and puts it in root directory. If dataset
			is already downloaded, it is not downloaded again.
		transform (callable, optional): A function/transform that takes in an PIL image and returns a transfromed version.
			E.g., "transfroms.RandomCrop"
		target_transfrom (callable, optional): A function/transfrom that takes in the target and transforms it.

	"""

	training_file = 'train'
	test_file = 'test'
	classes = []

	def __init__(self, root, train=True, transform=None, target_transform=None, num_classes=len(CLASSES), classes=CLASSES):
		self.root = root
		self.train = train
		self.transform = transform
		self.target_transform = target_transform

		self.classMapping = {classes[i]: i for i in range(len(classes))}

		if self.train:
			self.data_file = self.training_file
		else:
			self.data_file = self.test_file

		self.path = os.path.join(self.processed_folder, self.data_file)
		# load data and targets
		self.data, self.targets = self.load_file_from_pyramid(self.path)

		self.data_dir = os.path.join(self.root, self.data_file)

	def __getitem__(self, index):
		"""
		Args:
			index (int): Index
		Returns:
			tuple: (image, target) where target is index of the target class.
		"""
		path, target = self.data[index], int(self.targets[index])
		data = {'path': os.path.join(self.data_dir, path), 'target': target}

		if self.transform is not None:
			data = self.transform(data)

		return data['input'], data['target']

	def __len__(self):
		return len(self.data)

	def _check_exists(self):
		return (os.path.exists(os.path.join(self.processed_folder,
											self.data_file)))

	def load_meta_data(self, path):
		data_to_label = {}
		with open(path) as csv_file:
			csv_reader = csv.reader(csv_file, delimiter=',')
			line_count = 0
			for row in csv_reader:
				if line_count != 0:
					data_to_label[row[1]] = self.classMapping[row[-2]]
				line_count += 1

		return data_to_label

	def load_file(self, path):
		rawData, rawTags = [], []
		# load meta file to get labels
		classMapping = self.load_meta_data(os.path.join(
			self.processed_folder, 'client_data_mapping', self.data_file + '.csv'))

		for imgFile in list(classMapping.keys()):
			rawData.append(imgFile)
			rawTags.append(classMapping[imgFile])

		return rawData, rawTags

	def load_file_from_pyramid(self, path):
		rawData, rawTags = [], []
		audioFiles = os.scandir(path)
		for idx, audio in enumerate(audioFiles):
			audio = audio.name
			classTag = audio.split('_')[0]
			if classTag in self.classMapping:
				rawData.append(audio)
				rawTags.append(self.classMapping[classTag])
		return rawData, rawTags


class BackgroundNoiseDataset():
    """Dataset for silence / background noise."""

    def __init__(self, folder, transform=None, sample_rate=16000, sample_length=1):
        audio_files = [d for d in os.listdir(folder) if d.endswith('.wav')]
        samples = []
        for f in audio_files:
            path = os.path.join(folder, f)
            s, sr = librosa.load(path)
            samples.append(s)

        samples = np.hstack(samples)
        c = int(sample_rate * sample_length)
        r = len(samples) // c
        self.samples = samples[:r*c].reshape(-1, c)
        self.sample_rate = sample_rate
        self.classes = CLASSES
        self.transform = transform
        self.path = folder

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        data = {'samples': self.samples[index],
                'sample_rate': self.sample_rate, 'target': 1, 'path': self.path}

        if self.transform is not None:
            data = self.transform(data)

        return data