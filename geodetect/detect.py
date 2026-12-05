"""Detection step: calibration / evaluation split, AUC and FPR95."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def _seed():
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def _xy(clean, adv):
    return torch.cat((clean, adv)), torch.cat((torch.zeros(len(clean)), torch.ones(len(adv))))


def _metrics(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return 100 * roc_auc_score(y, s), 100 * fpr[np.where(tpr >= 0.95)[0][0]]


def threshold_detector(clean, adv, split=True):
    """k-NN (split=True), Mahalanobis and KDE (split=False: the scores already come from
    the 20% evaluation split). Returns (AUC, FPR95) in percent."""
    _seed()
    x, y = _xy(clean.reshape(-1), adv.reshape(-1))
    if split:
        _, x, _, y = train_test_split(x, y, test_size=0.2)
    return _metrics(y, x)


def adaptive_threshold_detector(clean, adv, clean_adaptive, adv_adaptive):
    """k-NN under the adaptive attack (Table 3): as in the notebook used for the paper,
    the non-adaptive scores are split first (this only advances the random state) and
    the AUC is computed on the 20% split of the adaptive scores."""
    _seed()
    x, y = _xy(clean.reshape(-1), adv.reshape(-1))
    train_test_split(x, y, test_size=0.2)
    x, y = _xy(clean_adaptive.reshape(-1), adv_adaptive.reshape(-1))
    _, x, _, y = train_test_split(x, y, test_size=0.2)
    return _metrics(y, x)


def mcm_detector(clean, adv):
    """MCM baseline; clean is the positive class and the second value is
    1 - TPR at 5% FPR, as computed for Table 1."""
    _seed()
    x, y = _xy(clean.reshape(-1), adv.reshape(-1))
    y = 1 - y
    _, x, _, y = train_test_split(x, y, test_size=0.2)
    fpr, tpr, _ = roc_curve(y, x)
    return 100 * roc_auc_score(y, x), 100 * (1 - tpr[np.argmin(np.abs(fpr - 0.05))])


class LIDClassifier(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, 24)
        self.linear2 = nn.Linear(24, 12)
        self.linear3 = nn.Linear(12, 6)
        self.linear4 = nn.Linear(6, 1)

    def forward(self, x):
        x = torch.relu(self.linear1(x))
        x = torch.relu(self.linear2(x))
        x = torch.relu(self.linear3(x))
        return torch.sigmoid(self.linear4(x))


def lid_detector(clean, adv, columns, test_clean=None, test_adv=None):
    """Train on 80% of (clean, adv) and test on the rest, or, for the adaptive attacks,
    on 20% of (test_clean, test_adv)."""
    _seed()
    x, y = _xy(clean[:, columns], adv[:, columns])
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2)
    if test_clean is not None:
        x, y = _xy(test_clean[:, columns], test_adv[:, columns])
        _, x_te, _, y_te = train_test_split(x, y, test_size=0.2)
    scaler = MinMaxScaler().fit(x_tr)
    x_tr = torch.tensor(scaler.transform(x_tr), dtype=torch.float32)
    x_te = torch.tensor(scaler.transform(x_te), dtype=torch.float32)
    keep = ~x_tr.isnan().any(dim=1)
    x_tr, y_tr = x_tr[keep], y_tr[keep]
    keep = ~x_te.isnan().any(dim=1)
    x_te, y_te = x_te[keep], y_te[keep]

    model = LIDClassifier(len(columns))
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=128, shuffle=True)
    for _ in range(30):
        for inputs, labels in loader:
            optimizer.zero_grad()
            criterion(model(inputs).squeeze(1), labels).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return _metrics(y_te, model(x_te).squeeze(1).numpy())
