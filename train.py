# train.py
import os, argparse, time, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset_loader import EffectsDataset, PARAM_ORDER, EFFECTS
from models import CNN2D, CRNN, TCNN, ResNetAudio
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

torch.backends.cudnn.benchmark = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# loss weighting
W_PRES = 1.0
W_CHAIN = 2.0
W_PARAMS = 0.5

# feature -> freq bins (used for TCNN)
FEATURE_FREQ_BINS = {"mel": 128, "mfcc": 40, "chroma": 12}

def collate_fn(batch):
    Xs, pres, chain, params = zip(*batch)
    Xs = torch.stack(Xs)
    pres = torch.stack(pres)
    chain = torch.stack(chain)
    params = torch.stack(params)
    return Xs, pres, chain, params

def compute_losses(preds, targets):
    pres_logits, chain_logits, params_pred = preds
    pres_t, chain_t, params_t = targets
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    loss_pres = bce(pres_logits, pres_t)
    chain_loss = 0.0
    for i in range(chain_logits.shape[1]):
        chain_loss = chain_loss + ce(chain_logits[:,i,:], chain_t[:,i])
    loss_params = mse(params_pred, params_t)
    total = W_PRES*loss_pres + W_CHAIN*chain_loss + W_PARAMS*loss_params
    return total, {"pres":loss_pres.item(), "chain":chain_loss.item(), "params":loss_params.item()}

# metrics helpers
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

def evaluate_model(model, loader):
    model.eval()
    all_pres_t, all_pres_p = [], []
    all_chain_t, all_chain_p = [], []
    all_params_t, all_params_p = [], []
    total_loss = 0.0
    n = 0
    with torch.no_grad():
        for X, pres, chain, params in loader:
            X = X.to(DEVICE); pres = pres.to(DEVICE); chain = chain.to(DEVICE); params = params.to(DEVICE)
            pres_logits, chain_logits, params_pred = model(X)
            loss, _ = compute_losses((pres_logits, chain_logits, params_pred), (pres, chain, params))
            total_loss += loss.item() * X.size(0)
            all_pres_t.append(pres.cpu().numpy())
            all_pres_p.append((torch.sigmoid(pres_logits).cpu().numpy() > 0.5).astype(int))
            chain_preds = torch.argmax(chain_logits, dim=2).cpu().numpy()
            all_chain_p.append(chain_preds)
            all_chain_t.append(chain.cpu().numpy())
            all_params_p.append(params_pred.cpu().numpy())
            all_params_t.append(params.cpu().numpy())
            n += X.size(0)
    avg_loss = total_loss / n
    all_pres_t = np.vstack(all_pres_t)
    all_pres_p = np.vstack(all_pres_p)
    all_chain_t = np.vstack(all_chain_t)
    all_chain_p = np.vstack(all_chain_p)
    all_params_t = np.vstack(all_params_t)
    all_params_p = np.vstack(all_params_p)
    prec, rec, f1, _ = precision_recall_fscore_support(all_pres_t, all_pres_p, average='macro', zero_division=0)
    cms = {}
    for i,e in enumerate(EFFECTS):
        cms[e] = confusion_matrix(all_pres_t[:,i], all_pres_p[:,i]).tolist()
    pres_equal = np.all(all_pres_t == all_pres_p, axis=1)
    chain_equal = np.all(all_chain_t == all_chain_p, axis=1)
    exact_match = float(np.mean(np.logical_and(pres_equal, chain_equal).astype(float)))
    mae = np.mean(np.abs(all_params_p - all_params_t))
    rmse = np.sqrt(np.mean((all_params_p - all_params_t)**2))
    metrics = {
        "loss": avg_loss,
        "presence_f1_macro": float(f1),
        "presence_precision_macro": float(prec),
        "presence_recall_macro": float(rec),
        "exact_chain_match": float(exact_match),
        "param_mae": float(mae),
        "param_rmse": float(rmse),
        "confusion_matrices": cms
    }
    return metrics

def plot_history(history, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(8,5))
    plt.plot(history['train_loss'], label='train_loss')
    plt.plot(history['val_loss'], label='val_loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'loss_curve.png'))
    plt.close()
    plt.figure(figsize=(8,5))
    plt.plot(history['train_presence_acc'], label='train_presence_acc')
    plt.plot(history['val_presence_acc'], label='val_presence_acc')
    plt.plot(history['train_chain_acc'], label='train_chain_acc')
    plt.plot(history['val_chain_acc'], label='val_chain_acc')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'acc_curve.png'))
    plt.close()

def compute_presence_chain_acc_from_batch(pres_logits, chain_logits, pres_t, chain_t):
    pres_p = (torch.sigmoid(pres_logits) > 0.5).int()
    pres_equal = (pres_p == pres_t.int()).all(dim=1).float()
    chain_p = torch.argmax(chain_logits, dim=2)
    chain_equal = (chain_p == chain_t).all(dim=1).float()
    return pres_equal.mean().item(), chain_equal.mean().item()

def train_one_model(model, train_loader, val_loader, out_dir, epochs=40, lr=1e-3, grad_accum=2):
    model = model.to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(1, epochs))
    # robust GradScaler creation (new & old APIs)
    try:
        scaler = torch.amp.GradScaler(device_type="cuda")
    except Exception:
        scaler = torch.cuda.amp.GradScaler()
    best_exact = -1.0
    history = {'train_loss':[], 'val_loss':[], 'train_presence_acc':[], 'val_presence_acc':[], 'train_chain_acc':[], 'val_chain_acc':[]}

    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        running_samples = 0
        running_pres_acc = 0.0
        running_chain_acc = 0.0
        optim.zero_grad()
        for step, (X, pres, chain, params) in enumerate(train_loader):
            X = X.to(DEVICE); pres = pres.to(DEVICE); chain = chain.to(DEVICE); params = params.to(DEVICE)
            # robust autocast
            try:
                autocast = torch.amp.autocast(device_type="cuda")
            except Exception:
                autocast = torch.cuda.amp.autocast()
            with autocast:
                pres_logits, chain_logits, params_pred = model(X)
                loss, comps = compute_losses((pres_logits, chain_logits, params_pred), (pres, chain, params))
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad()
            running_loss += loss.item() * X.size(0) * grad_accum
            running_samples += X.size(0)
            with torch.no_grad():
                pres_acc_b, chain_acc_b = compute_presence_chain_acc_from_batch(pres_logits, chain_logits, pres, chain)
                running_pres_acc += pres_acc_b * X.size(0)
                running_chain_acc += chain_acc_b * X.size(0)

        train_loss = running_loss / running_samples
        train_pres_acc = running_pres_acc / running_samples
        train_chain_acc = running_chain_acc / running_samples

        # validation
        val_metrics = evaluate_model(model, val_loader)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_metrics['loss'])
        history['train_presence_acc'].append(train_pres_acc)
        history['val_presence_acc'].append(val_metrics['presence_f1_macro'])
        history['train_chain_acc'].append(train_chain_acc)
        history['val_chain_acc'].append(val_metrics['exact_chain_match'])

        print(f"Epoch {epoch} train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
              f"train_pres_acc={train_pres_acc:.4f} val_pres_f1={val_metrics['presence_f1_macro']:.4f} "
              f"exact_chain={val_metrics['exact_chain_match']:.4f} param_mae={val_metrics['param_mae']:.4f}")

        # checkpoint by exact match
        if val_metrics['exact_chain_match'] > best_exact:
            best_exact = val_metrics['exact_chain_match']
            torch.save({
                'model_state': model.state_dict(),
                'optimizer_state': optim.state_dict(),
                'epoch': epoch,
                'best_exact': best_exact
            }, os.path.join(out_dir, "best_exact_match.pth"))
        scheduler.step()

    plot_history(history, out_dir)
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f)
    print("Training finished. Best exact match:", best_exact)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", required=True, choices=["mel","mfcc","chroma"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    dataset = EffectsDataset(feature_dir="features", metadata_path=os.path.join("processed_dataset_v2","metadata.json"), feature=args.feature)
    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=max(1, args.num_workers//2), pin_memory=True)

    # model instantiation: TCNN needs freq_bins per feature
    freq_bins = FEATURE_FREQ_BINS[args.feature]
    models = {
        "CNN2D": CNN2D(in_channels=1),
        "CRNN": CRNN(in_channels=1),
        "TCNN": TCNN(in_channels=1, freq_bins=freq_bins),
        "ResNet": ResNetAudio()
    }

    out_base = os.path.join("models", args.feature)
    os.makedirs(out_base, exist_ok=True)

    for name, model in models.items():
        out_dir = os.path.join(out_base, name)
        ckpt_path = os.path.join(out_dir, "best_exact_match.pth")

        if os.path.exists(ckpt_path):
            print(f"Skipping {name} — checkpoint already exists.")
            continue

        print("Training model:", name)
        os.makedirs(out_dir, exist_ok=True)
        train_one_model(model, train_loader, val_loader, out_dir,
                        epochs=args.epochs, lr=args.lr, grad_accum=args.grad_accum)

if __name__ == "__main__":
    main()
