from textCNN.model import *
import torch.optim as optim
import time
from torch.utils.data import DataLoader


def make_data(sentences, labels):
    inputs = []
    for sen in sentences:
        inputs.append([word2idx[n] for n in sen.split()])
    targets = []
    for out in labels:
        targets.append(out)
    return inputs, targets


if __name__ == '__main__':
    sentences = ["i love you", "he loves me", "she likes baseball", "i hate you", "sorry for that", "this is awful"]
    labels = [1, 1, 1, 0, 0, 0]

    word_list = " ".join(sentences).split()
    vocab = list(set(word_list))
    word2idx = {w: i for i, w in enumerate(vocab)}
    vocab_size = len(vocab)
    device = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")

    config = TextCNNConfig(batch_size=3, dropout_prob=0.1, embedding_size=2, n_class=2, vocab_size=vocab_size,
                           epochs=10, learn_rate=3e-4, device=device)

    inputs, targets = make_data(sentences=sentences, labels=labels)
    myDataset = MyDataset(inputs, targets)
    dataloader = DataLoader(myDataset, batch_size=config.batch_size, shuffle=True, num_workers=0)

    model = TextCNN(config.vocab_size, config.embedding_size, config.dropout_prob, config.n_class).to(config.device)
    optimizer = optim.Adam(model.parameters(), config.learn_rate)
    criterion = nn.CrossEntropyLoss().to(config.device)
    best_acc = 0.0
    model.train()
    for epoch in range(config.epochs):
        losses = 0.0
        start_time = time.time()
        for idx, (x, y) in enumerate(dataloader):
            x = x.to(config.device)
            y = y.to(config.device)
            pre = model(x)
            loss = criterion(pre, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses += loss.item()
            acc = (pre.argmax(1) == y).float().mean()
            print((f"Epoch: {epoch}, Batch[{idx}/{len(dataloader)}], "
                   f"Train loss :{loss.item():.3f}, Train acc: {acc:.3f}"))
        end_time = time.time()
        train_loss = losses / len(dataloader)
        print(f"Epoch: {epoch}, Train loss: {train_loss:.3f}, Epoch time = {(end_time - start_time):.3f}s")