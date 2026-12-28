import torchvision as thv
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch as th
import torchvision.transforms as T
from torch.utils.data import Subset, DataLoader

d = {}
d["train"] = thv.datasets.MNIST('./', download=True, train=True)
d["val"] = thv.datasets.MNIST('./', download=True, train=False)

#pull datasets into arrays
X_all = d["train"].data.numpy().astype(np.float32)
y_all = d["train"].targets.numpy()
X_val_all = d["val"].data.numpy().astype(np.float32)
y_val_all = d["val"].targets.numpy()

#take 50% of each class for training and validation
indices_train = []
indices_val = []
for i in range(10):
    indices_train.append(np.random.choice(np.where(y_all == i)[0], 3000, replace=False))
    indices_val.append(np.random.choice(np.where(y_val_all == i)[0], 500, replace=False))
indices_train = np.concatenate(indices_train)
indices_val = np.concatenate(indices_val)
np.random.shuffle(indices_train)
np.random.shuffle(indices_val)
X_train, Y_train = X_all[indices_train], y_all[indices_train]
X_val, Y_val = X_val_all[indices_val], y_val_all[indices_val]

#normalize data
mean = X_train.mean(axis=0) 
std = X_train.std(axis=0)
X_train = (X_train - mean) / (std + 1e-6) #1e-6 to prevent divide by 0
X_val = (X_val - mean) / (std + 1e-6)

#example plot to show datasets are accurate
def show_random(X, y, n=8):
    idx = np.random.choice(len(X), n, replace=False)
    fig, axes = plt.subplots(1, n, figsize=(2 * n, 2))
    for ax, i in zip(axes, idx):
        ax.imshow(X[i], cmap="gray")
        ax.set_title(y[i])
        ax.axis("off")
    plt.show()
#show_random(X_train, Y_train)

def affine(hin, w):
    return hin @ w

def embedding(images, w):
    B = images.shape[0]
    flattened = []
    for i in range(7):
        for j in range(7):
            patch = images[:, i*4:i*4+4, j*4:j*4+4]              # (B, 4, 4): this patch from every image
            flattened.append(affine(patch.reshape(B, 16), w))     # (B, 16) @ (16, 4) -> (B, 4)
    return np.stack(flattened, axis=1).reshape(B, 196) 

def relu(hin):
    return np.maximum(0, hin)

def rmsnorm(hin):
    return hin / np.sqrt(np.mean(hin**2, axis=-1, keepdims=True) + 1e-6)

def softmax(hin):
    hin = hin - hin.max(axis=-1, keepdims=True)   # stability: exp of large numbers overflows
    e = np.exp(hin)
    return e / e.sum(axis=-1, keepdims=True)

def crossentropyloss(probabilities, labels):
    b = probabilities.shape[0]
    correct = probabilities[np.arange(b), labels]
    return -np.mean(np.log(correct + 1e-12))

def init():
    w, dw = {}, {}  
    w["we"] = np.random.randn(16, 4) * np.sqrt(1.0 / 16)  # embed weights
    w["w1"] = np.random.randn(196, 196) * np.sqrt(2.0 / 196)  # block 1
    w["w2"] = np.random.randn(196, 196) * np.sqrt(2.0 / 196)  # block 2
    w["wo"] = np.random.randn(196, 10) * np.sqrt(1.0 / 196)  #last affine weights
    for k in w:
        dw[k] = 0. * w[k] #initialize the weight gradients too
    return w, dw

def f(w, x, buf):
    buf["x"] = x #store all images
    he = embedding(x, w["we"])
    buf["he"] = he

    #first pass
    affined1 = affine(he, w["w1"]) #affine
    buf["affined1"] = affined1
    relued1 = relu(affined1) #relu
    buf["relued1"] = relued1
    inner_normed1 = rmsnorm(relued1) # inner norm
    buf["inner_normed1"] = inner_normed1
    resconnected1 = he + inner_normed1 # residual connection
    buf["resconnected1"] = resconnected1
    h1 = rmsnorm(resconnected1) # outer norm
    buf["h1"] = h1

    #second pass
    affined2 = affine(h1, w["w2"]) #affine
    buf["affined2"] = affined2
    relued2 = relu(affined2) #relu
    buf["relued2"] = relued2
    inner_normed2 = rmsnorm(relued2) # inner norm
    buf["inner_normed2"] = inner_normed2
    resconnected2 = h1 + inner_normed2 # residual connection
    buf["resconnected2"] = resconnected2
    h2 = rmsnorm(resconnected2) # outer norm
    buf["h2"] = h2

    h3 = affine(h2, w["wo"])
    buf["h3"] = h3
    yhat = softmax(h3)
    buf["yhat"] = yhat
    return yhat

def df(w, x, y, yhat, dw, buf):
    loss = crossentropyloss(yhat, y)
    num_images = yhat.shape[0]

    #fuse dldyhat and dyhatdh3 for easier solution yhat - y
    dldh3 = yhat.copy()
    dldh3[np.arange(num_images), y] -= 1
    dldh3 /= num_images

    dh3dh2 = w["wo"]
    dh3dwo = buf["h2"]
    dldh2 = dldh3 @ dh3dh2.T
    dw["wo"] = dh3dwo.T @ dldh3 #dldwo

    #block 2
    r = np.sqrt(np.mean(buf["resconnected2"]**2, axis=-1, keepdims=True) + 1e-6)
    dldrescon2 = (dldh2 - buf["h2"] * np.mean(dldh2 * buf["h2"], axis=-1, keepdims=True)) / r

    dldinnorm2 = dldrescon2
    dldh1 = dldrescon2.copy()

    r = np.sqrt(np.mean(buf["relued2"]**2, axis=-1, keepdims=True) + 1e-6)
    dldrelu2 = (dldinnorm2 - buf["inner_normed2"] * np.mean(dldinnorm2 * buf["inner_normed2"], axis=-1, keepdims=True)) / r

    drelu2daff2 = buf["affined2"] > 0
    dldaff2 = dldrelu2 * drelu2daff2

    daff2dh1 = w["w2"]
    daff2dw2 = buf["h1"]
    dw["w2"]  = daff2dw2.T @ dldaff2 #dldw2
    dldh1  = dldh1 + dldaff2 @ daff2dh1.T  #this dldh1 from the previous point (line 137 due to rescon)

    #block 1
    r = np.sqrt(np.mean(buf["resconnected1"]**2, axis=-1, keepdims=True) + 1e-6)
    dldrescon1 = (dldh1 - buf["h1"] * np.mean(dldh1 * buf["h1"], axis=-1, keepdims=True)) / r

    dldinnorm1 = dldrescon1
    dldhe = dldrescon1.copy()

    r = np.sqrt(np.mean(buf["relued1"]**2, axis=-1, keepdims=True) + 1e-6)
    dldrelu1 = (dldinnorm1 - buf["inner_normed1"] * np.mean(dldinnorm1 * buf["inner_normed1"], axis=-1, keepdims=True)) / r

    drelu1daff1 = buf["affined1"] > 0
    dldaff1 = dldrelu1 * drelu1daff1

    daff1dhe = w["w1"]
    daff1dw1 = buf["he"]
    dw["w1"]  = daff1dw1.T @ dldaff1 #dldw1
    dldhe  = dldhe + dldaff1 @ daff1dhe.T  #this dldhe from the previous point (line 155 due to rescon)

    #embed
    dw["we"] = np.zeros_like(w["we"]) #dhedwe
    dhe_patches = dldhe.reshape(num_images, 49, 4) #reshape into patches
    k = 0
    for i in range(7):
        for j in range(7):
            patch = x[:, i*4:i*4+4, j*4:j*4+4].reshape(num_images, 16) #reshape each patch into 16 points
            dw["we"] += patch.T @ dhe_patches[:, k]
            k += 1
    return loss

#part B
#setup
xsubset, ysubset = X_train[:128], Y_train[:128]
buf = {}
w, dw = init()
yhat = f(w, xsubset, buf)
loss = df(w, xsubset, ysubset, yhat, dw, buf)

maxdiff = 0.0
e = 1e-3
for k in w:
    for n in range(min(1000, w[k].size)): #need to use min of those because some weight matrices dont have 1000 entries
        randxcoord = np.random.randint(w[k].shape[0])
        randycoord = np.random.randint(w[k].shape[1])        #generate random coords to change in the weight
        wcopy = w[k][randxcoord, randycoord]             #save a backup
        w[k][randxcoord, randycoord] = wcopy + e        #the positive summed one
        lplus  = crossentropyloss(f(w, xsubset, {}), ysubset)
        w[k][randxcoord, randycoord] = wcopy - e       #the negative summed one
        lminus = crossentropyloss(f(w, xsubset, {}), ysubset)
        w[k][randxcoord, randycoord] = wcopy         #revert w
        dw_finite = (lplus - lminus) / (2 * e)              #do the finite differences
        errordiff = abs(dw[k][randxcoord, randycoord] - dw_finite)     #find the difference compared to og
        maxdiff = max(maxdiff, errordiff)              #see if bigger or smaller than maxdiff
print(f"max discrepancy: {maxdiff:.2e}")

#part c
epochs = 100
batch_size = 128
lr = 0.1
w, dw = init()

history = [] #tracks the loss at each epoch
def evaluate(w, X, Y, chunk=1000):  #chunk 1000 due to memory contraints
    total_loss, correct = 0.0, 0
    for chunk_start in range(0, len(X), chunk):
        x_chunk, y_chunk = X[chunk_start:chunk_start+chunk], Y[chunk_start:chunk_start+chunk]
        yhat = f(w, x_chunk, {})    #a forward pass to see the prediction with the current weights
        total_loss += crossentropyloss(yhat, y_chunk) * len(x_chunk)   # undo the mean and sum loss
        correct += (yhat.argmax(axis=1) == y_chunk).sum()     #sum number of correct
    return total_loss / len(X), 1 - correct / len(X)         #loss, error

for epoch in range(epochs):
    shuffled_dataset = np.random.permutation(len(X_train))
    for batch_start in range(0, len(X_train), batch_size):
        batch_index = shuffled_dataset[batch_start:batch_start + batch_size]
        x, y = X_train[batch_index], Y_train[batch_index]
        buf = {}
        for k in dw:    #reset gradients
            dw[k] = 0 * dw[k]
        yhat = f(w, x, buf) #forward
        loss = df(w, x, y, yhat, dw, buf) #backward
        for k in w: #update weights
            w[k] -= lr * dw[k]

    #for checking progress
    if epoch % 5 == 0 or epoch == epochs - 1:
        history.append((epoch, *evaluate(w, X_train, Y_train), *evaluate(w, X_val, Y_val)))

h = np.array(history)
epoch, trainingloss, trainingerr, validationloss, validationerr = h[:,0], h[:,1], h[:,2], h[:,3], h[:,4]

#plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(epoch, trainingloss, label="train")
ax1.plot(epoch, validationloss, label="val")
ax1.set_xlabel("epoch"); ax1.set_ylabel("cross-entropy loss")
ax1.set_title("Loss"); ax1.legend(); ax1.grid(alpha=0.3)
ax2.plot(epoch, trainingerr * 100, label="train")
ax2.plot(epoch, validationerr * 100, label="val")
ax2.axhline(3.5, ls="--", c="gray", label="3.5% target")
ax2.set_xlabel("epoch"); ax2.set_ylabel("error (%)")
ax2.set_title("Error"); ax2.legend(); ax2.grid(alpha=0.3)
plt.tight_layout(); plt.show()

#part d
history_torch = [] #tracks the loss at each epoch
def evaluate_torch(w, X, Y, chunk=1000): #chunk 1000 due to memory contraints
    total, correct = 0.0, 0
    with th.no_grad():
        for chunk_start in range(0, len(X), chunk):
            logp = f_torch(w, X[chunk_start:chunk_start+chunk]) #a forward pass to see the prediction with the current weights
            #ftorch returns logged probabilities
            total += F.nll_loss(logp, Y[chunk_start:chunk_start+chunk], reduction="sum").item() #negative log likelihood loss
            correct += (logp.argmax(1) == Y[chunk_start:chunk_start+chunk]).sum().item()
    return total/len(X), 1 - correct/len(X) #loss, error

def init_torch():
    w = {}
    w["we"] = (th.randn(4, 16) * (1.0/16)**0.5).requires_grad_(True) #scale the weight layers so they are not too big
    w["w1"] = (th.randn(196, 196) * (2.0/196)**0.5).requires_grad_(True)  # block 1
    w["w2"] = (th.randn(196, 196) * (2.0/196)**0.5).requires_grad_(True)  # block 2
    w["wo"] = (th.randn(10, 196) * (1.0/196)**0.5).requires_grad_(True)
    return w

def f_torch(w,x):
    num_images = x.shape[0]
    patches = []
    for i in range(7):
        for j in range(7):
            patch = x[:, i*4:i*4+4, j*4:j*4+4].reshape(num_images, 16)
            patches.append(F.linear(patch, w["we"]))
    h = th.stack(patches, dim=1).flatten(1) 
    for i in (1, 2): #2 blocks
        h = h + F.rms_norm(F.relu(F.linear(h, w[f"w{i}"])), (h.size(-1), ), eps=1e-6)
        h = F.rms_norm(h, (h.size(-1), ), eps=1e-6)
    return F.log_softmax(F.linear(h, w["wo"]), dim=-1)

def df_torch(w, x, y):
    ell = F.nll_loss(f_torch(w, x), y) #contains the forward to compute yhat
    ell.backward() #the backprop
    return ell.item() #loss

#setup
X_torch = th.from_numpy(X_train).float()
Y_torch = th.from_numpy(Y_train).long()
X_val_torch = th.from_numpy(X_val).float()
Y_val_torch = th.from_numpy(Y_val).long()
lr, batch_size, epochs = 0.1, 128, 100
w_torch = init_torch()

for i in range(epochs):
    shuffled_dataset = th.randperm(len(X_torch))
    for batch_start in range(0, len(X_torch), batch_size):
        batch_index = shuffled_dataset[batch_start:batch_start + batch_size]
        for k in w_torch:
            if w_torch[k].grad is not None:
                w_torch[k].grad.zero_()        #initialize weights to 0
        loss = df_torch(w_torch, X_torch[batch_index], Y_torch[batch_index])  #df_torch contains the forward pass in the function
        with th.no_grad(): #turns off autograd tracking
            for k in w_torch: #update weights
                w_torch[k] -= lr * w_torch[k].grad
    #for checking progress
    if i % 5 == 0 or i == epochs - 1:
        history_torch.append((i, *evaluate_torch(w_torch, X_torch, Y_torch),
                                 *evaluate_torch(w_torch, X_val_torch, Y_val_torch)))

h = np.array(history_torch)
epoch, trainingloss, trainingerr, validationloss, validationerr = h[:,0], h[:,1], h[:,2], h[:,3], h[:,4]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(epoch, trainingloss, label="train")
ax1.plot(epoch, validationloss, label="val")
ax1.set_xlabel("epoch"); ax1.set_ylabel("cross-entropy loss")
ax1.set_title("PyTorch: Loss"); ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(epoch, trainingerr * 100, label="train")
ax2.plot(epoch, validationerr * 100, label="val")
ax2.axhline(3.5, ls="--", c="gray", label="3.5% target")
ax2.set_xlabel("epoch"); ax2.set_ylabel("error (%)")
ax2.set_title("PyTorch: Error"); ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout(); plt.show()

#part E
#Define transforms
tf_train = T.Compose([
    T.RandomCrop(28, padding=4),
    T.ToTensor(),
    T.Normalize(mean=(0.13,), std=(0.31,)),
])
tf_val = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=(0.13,), std=(0.31,)),
])
#apply transforms to full dataset
train_full = thv.datasets.MNIST('./', download=True, train=True,  transform=tf_train)
val_full   = thv.datasets.MNIST('./', download=True, train=False, transform=tf_val)

#3000/500 from each class, indices_train and val from beginning
train_dataset = Subset(train_full, indices_train)
val_dataset   = Subset(val_full,   indices_val)

#setup the dataloader with shuffling and batch size (eval batch size is arbitrary)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=1000, shuffle=False)

#modified part D code
history_augmented = [] #tracks the loss at each epoch
def evaluate_loader(w, loader): #loader contains the chunking info now
    total, correct, n = 0.0, 0, 0
    with th.no_grad():
        for xbatch, ybatch in loader:
            logp = f_torch(w, xbatch.squeeze(1)) #a forward pass to see the prediction with the current weights
            #ftorch returns logged probabilities
            #squeeze to remove the channel dimension
            total += F.nll_loss(logp, ybatch, reduction="sum").item() #negative log likelihood loss
            correct += (logp.argmax(1) == ybatch).sum().item()
            n += len(ybatch)
    return total/n, 1 - correct/n #loss, error

lr, batch_size, epochs = 0.16, 128, 100
w_torch = init_torch()
for epoch in range(epochs):
    for xbatch, ybatch in train_loader: #loaders manage batches
        xbatch = xbatch.squeeze(1) #remove the extra dimension 
        for k in w_torch:
            if w_torch[k].grad is not None:
                w_torch[k].grad.zero_()
        df_torch(w_torch, xbatch, ybatch)
        with th.no_grad():
            for k in w_torch:
                w_torch[k] -= lr * w_torch[k].grad

    #for checking progress, keep all print statements because this one takes a while
    if epoch % 5 == 0 or epoch == epochs - 1:
        trainingloss, trainingerr = evaluate_loader(w_torch, train_loader)
        validationloss, validationerr = evaluate_loader(w_torch, val_loader)
        history_augmented.append((epoch, trainingloss, trainingerr, validationloss, validationerr))
        print(f"epoch {epoch:3d}: train loss {trainingloss:.4f} err {trainingerr:.2%} | "
              f"val loss {validationloss:.4f} err {validationerr:.2%}")


