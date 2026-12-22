"""Small classifiers not available in scikit-learn as-is."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.mixture import GaussianMixture


class GMMClassifier(BaseEstimator, ClassifierMixin):
    """One Gaussian mixture per class; predicts the class with the highest log-likelihood.

    This is the classic generative SER setup (one GMM per emotion). Equal class
    priors are used so that class imbalance does not decide the prediction.
    """

    def __init__(self, n_components: int = 2, covariance_type: str = "diag", random_state: int = 0):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = []
        for c in self.classes_:
            Xc = X[y == c]
            k = min(self.n_components, max(1, len(Xc) // 10))
            gm = GaussianMixture(n_components=k, covariance_type=self.covariance_type,
                                 reg_covar=1e-3, random_state=self.random_state)
            self.models_.append(gm.fit(Xc))
        return self

    def _loglik(self, X):
        return np.column_stack([m.score_samples(X) for m in self.models_])

    def predict_proba(self, X):
        ll = self._loglik(X)
        ll -= ll.max(axis=1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self._loglik(X), axis=1)]


class ScorePassThrough(BaseEstimator, ClassifierMixin):
    """A "classifier" that returns given class scores as probabilities (for zero-shot models).

    The feature columns must already be the scores of `classes` in that order.
    Raw scores are renormalized over these columns; standardized input (speaker
    normalization makes negative values) goes through a softmax instead, row by row.
    """

    def __init__(self, classes=("Angry", "Calm", "Happy", "Sad")):
        self.classes = classes
        self.classes_ = np.asarray(classes)

    def fit(self, X=None, y=None):
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        e = np.exp(X - X.max(axis=1, keepdims=True))
        soft = e / e.sum(axis=1, keepdims=True)
        raw = X / np.maximum(X.sum(axis=1, keepdims=True), 1e-12)
        return np.where((X < 0).any(axis=1, keepdims=True), soft, raw)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class LayerWeightedClassifier(BaseEstimator, ClassifierMixin):
    """Linear classifier on a learned weighted sum of encoder layers (as in the SUPERB benchmark).

    Input is (n, L*D) from select_layers(..., "all"). Each layer is standardized, the layers are
    mixed with softmax weights that are learned together with a linear softmax head, and classes
    are balanced in the loss. Trained with PyTorch (full batch, Adam); the trained weights are kept
    as numpy arrays, so a saved model predicts without torch.
    """

    def __init__(self, n_layers=13, weight_decay=1e-3, epochs=300, lr=1e-2, seed=0):
        self.n_layers = n_layers
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def _layers(self, X):
        X = np.asarray(X, dtype=np.float32)
        return X.reshape(len(X), self.n_layers, -1)

    def fit(self, X, y, sample_weight=None):
        import torch

        torch.manual_seed(self.seed)
        H = self._layers(X)
        self.mean_ = H.mean(axis=0)
        self.std_ = np.where(H.std(axis=0) > 1e-6, H.std(axis=0), 1.0)
        H = (H - self.mean_) / self.std_
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        counts = np.bincount(yi, minlength=len(self.classes_))
        cw = torch.tensor(len(yi) / (len(self.classes_) * counts), dtype=torch.float32)
        Ht, yt = torch.tensor(H), torch.tensor(yi)
        logits_w = torch.zeros(self.n_layers, requires_grad=True)
        head = torch.nn.Linear(H.shape[2], len(self.classes_))
        opt = torch.optim.Adam([logits_w, *head.parameters()], lr=self.lr)
        loss_fn = torch.nn.CrossEntropyLoss(weight=cw)
        for _ in range(self.epochs):
            opt.zero_grad()
            mix = torch.einsum("l,nld->nd", torch.softmax(logits_w, 0), Ht)
            loss = loss_fn(head(mix), yt) + self.weight_decay * head.weight.pow(2).sum()
            loss.backward()
            opt.step()
        self.layer_weights_ = torch.softmax(logits_w, 0).detach().numpy()
        self.coef_ = head.weight.detach().numpy()
        self.intercept_ = head.bias.detach().numpy()
        return self

    def predict_proba(self, X):
        H = (self._layers(X) - self.mean_) / self.std_
        z = np.einsum("l,nld->nd", self.layer_weights_, H) @ self.coef_.T + self.intercept_
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
