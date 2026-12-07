## Shared setup cell

The first code cell of every notebook is the same shared setup cell. It makes sure all four exercises use identical data, seed and training code, so that results are comparable. Do not edit it.

| Part | Purpose |
|---|---|
| Seed and device | Fixes randomness and uses a GPU when available |
| Data and split | Loads CIFAR-10, normalises it, and creates the fixed 45,000 / 5,000 / 10,000 split |
| Data loaders | Feed the data in batches of 128 |
| `run_epoch`, `fit` | Train and evaluate a model with the shared training settings |
| `count_params`, `plot_history` | Count trainable parameters and plot loss and accuracy curves |

**Seed and device**
```python
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```
Gives repeatable runs (up to small GPU variation) and runs on a GPU if one exists.

**Normalisation and data split**
```python
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
base_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

perm = torch.randperm(50000, generator=torch.Generator().manual_seed(SEED)).tolist()
train_idx, val_idx = perm[:45000], perm[45000:]
```
Per-channel normalisation helps training. The seeded shuffle gives the same 45,000 training and 5,000 validation images in every notebook. The 10,000 test images are kept separate and used only for final evaluation.

**Data loaders**
```python
train_loader = DataLoader(Subset(full_train, train_idx), batch_size=128, shuffle=True, num_workers=2)
val_loader   = DataLoader(Subset(full_train, val_idx), batch_size=128, num_workers=2)
test_loader  = DataLoader(test_set, batch_size=128, num_workers=2)
```

**Training and evaluation**
```python
def run_epoch(model, loader, criterion, optimizer=None): ...   # trains if an optimizer is given, otherwise evaluates
def fit(model, train_loader, val_loader, epochs=20, lr=1e-3): ...   # Adam, cross-entropy, returns loss/accuracy history
```
`fit` records training and validation loss and accuracy for every epoch. After training, `run_epoch` without an optimizer evaluates a model in evaluation mode (for example with dropout off).

**Helpers**
```python
count_params(model)          # number of trainable parameters
plot_history(history, title) # training/validation loss and accuracy curves
```

**Self-check.** The cell prints `45000 5000 10000` (training, validation and test sizes). If it prints anything else, the setup was changed.

Not in the shared cell: the models (MLP and CNN variants), the augmentation pipeline (Exercise 3), and the width and depth settings (Exercise 4). These are defined in each exercise's own notebook.
