# -*- coding: utf-8 -*-
"""
@Time: 2023/4/25 10:13 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""

import os
import librosa
import numpy as np
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from transforms_wav import ChangeSpeedAndPitchAudio, ChangeAmplitude, FixAudioLength, ToMelSpectrogram, LoadAudio, ToTensor
from transforms_stft import ToSTFT, StretchAudioOnSTFT, TimeshiftAudioOnSTFT, FixSTFTDimension, ToMelSpectrogramFromSTFT, DeleteSTFT, AddBackgroundNoiseOnSTFT

CLASSES = ['up', 'two', 'sheila', 'zero', 'yes', 'five', 'one', 'happy', 'marvin', 'no', 'go', 'seven',
		   'eight', 'tree', 'stop', 'down', 'forward', 'learn', 'house', 'three', 'six', 'backward', 'dog',
		   'cat', 'wow', 'left', 'off', 'on', 'four', 'visual', 'nine', 'bird', 'right', 'follow', 'bed']

def SPEECH(root, train=True, transform=None, target_transform=None, classes=CLASSES):
	training_file = 'train'
	test_file = 'test'
	classMapping = {classes[i]: i for i in range(len(classes))}

	if train:
		data_file = training_file
	else:
		data_file = test_file

	data_dir = os.path.join(root, data_file)
	# load data and targets
	data, targets = load_file(data_dir, classMapping)

	sample_path, sample_target = data[0], int(targets[0])
	sample = {'path': os.path.join(data_dir, sample_path), 'target': sample_target}

	if transform is not None:
		sample = transform(sample)
	print (sample)


def load_file(path, classMapping):
	rawData, rawTags = [], []
	audioFiles = os.scandir(path)
	print (audioFiles)
	for idx, audio in enumerate(audioFiles):
		audio = audio.name
		classTag = audio.split('_')[0]
		if classTag in classMapping.keys():
			rawData.append(audio)
			rawTags.append(classMapping[classTag])
	return rawData, rawTags


class BackgroundNoiseDataset():
    """Dataset for silence / background noise."""

    def __init__(self, folder, transform=None, sample_rate=16000, sample_length=1):
        audio_files = [d for d in os.listdir(folder) if d.endswith('.wav')]
        samples = []
        for f in audio_files:
            path = os.path.join(folder, f)
            s, sr = librosa.load(path, sample_rate)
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

if __name__ == '__main__':
	dir = './data/google_speech'
	bkg = '_background_noise_'
	data_aug_transform = transforms.Compose([ChangeAmplitude(), ChangeSpeedAndPitchAudio(), FixAudioLength(), ToSTFT(), StretchAudioOnSTFT(),TimeshiftAudioOnSTFT(), FixSTFTDimension()])
	bg_dataset = BackgroundNoiseDataset(os.path.join(dir, bkg), data_aug_transform)
	add_bg_noise = AddBackgroundNoiseOnSTFT(bg_dataset)
	train_feature_transform = transforms.Compose([ToMelSpectrogramFromSTFT(n_mels=32), DeleteSTFT(), ToTensor('mel_spectrogram', 'input')])
	train_dataset = SPEECH(dir, train=True, transform=transforms.Compose([LoadAudio(), data_aug_transform, add_bg_noise, train_feature_transform]))