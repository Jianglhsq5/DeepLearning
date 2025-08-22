import torch
import torch.nn as nn
from torch.utils.data import Dataset
import numpy as np


class TextCNNConfig(object):
    def __init__(self, batch_size, dropout_prob, embedding_size,
                 n_class, vocab_size, epochs, learn_rate, device) -> None:
        self.batch_size = batch_size
        self.dropout_prob = dropout_prob
        self.embedding_size = embedding_size
        self.n_class = n_class
        self.vocab_size = vocab_size
        self.epochs = epochs
        self.learn_rate = learn_rate
        self.device = device


class MyDataset(Dataset):
    def __init__(self, sentences, label):
        self.sentence = torch.tensor(np.array(sentences), dtype=torch.long)
        self.label = torch.tensor(np.array(label), dtype=torch.long)

    def __getitem__(self, index):
        label, sentence = self.label[index], self.sentence[index]
        return sentence, label

    def __len__(self):
        return len(self.sentence)


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_size, dropout_prob, n_class) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=3, kernel_size=(2, embedding_size)),
            nn.LeakyReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )
        self.fc = nn.Linear(in_features=3, out_features=n_class)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):
        '''
        param x: [batch_size, sequence_length]
        '''
        batch_size = x.size(0)
        x = self.embedding(x)
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.view(batch_size, -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x