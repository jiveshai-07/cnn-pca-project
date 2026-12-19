"""A small CNN implemented from scratch in NumPy (conv -> pool -> conv -> dense -> softmax)."""
import numpy as np


def _im2col(x, k, pad):
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ho, wo = h + 2 * pad - k + 1, w + 2 * pad - k + 1
    cols = np.empty((n, c, k, k, ho, wo), dtype=x.dtype)
    for i in range(k):
        for j in range(k):
            cols[:, :, i, j] = xp[:, :, i:i + ho, j:j + wo]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * ho * wo, c * k * k), ho, wo


def _col2im(dcols, shape, k, pad):
    n, c, h, w = shape
    ho, wo = h + 2 * pad - k + 1, w + 2 * pad - k + 1
    d = dcols.reshape(n, ho, wo, c, k, k).transpose(0, 3, 4, 5, 1, 2)
    dxp = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=dcols.dtype)
    for i in range(k):
        for j in range(k):
            dxp[:, :, i:i + ho, j:j + wo] += d[:, :, i, j]
    return dxp[:, :, pad:pad + h, pad:pad + w]


def conv_forward(x, W, b, pad=1):
    f, c, k, _ = W.shape
    cols, ho, wo = _im2col(x, k, pad)
    out = cols @ W.reshape(f, -1).T + b
    out = out.reshape(x.shape[0], ho, wo, f).transpose(0, 3, 1, 2)
    return out, (cols, x.shape, k, pad)


def conv_backward(dout, cache, W, need_dx=True):
    cols, xshape, k, pad = cache
    f = W.shape[0]
    d2 = dout.transpose(0, 2, 3, 1).reshape(-1, f)
    dW = (d2.T @ cols).reshape(W.shape)
    db = d2.sum(0)
    dx = _col2im(d2 @ W.reshape(f, -1), xshape, k, pad) if need_dx else None
    return dx, dW, db


def pool_forward(x):
    n, c, h, w = x.shape
    xr = x.reshape(n, c, h // 2, 2, w // 2, 2)
    out = xr.max(axis=(3, 5))
    return out, (xr, out, x.shape)


def pool_backward(dout, cache):
    xr, out, shape = cache
    mask = xr == out[:, :, :, None, :, None]
    cnt = mask.sum(axis=(3, 5), keepdims=True)
    dxr = mask * dout[:, :, :, None, :, None] / cnt
    return dxr.reshape(shape)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class CNN:
    """Input (N,1,8,8) -> Conv(8)->ReLU->MaxPool -> Conv(16)->ReLU -> Flatten(256)
    -> Dense(128, feature layer)->ReLU -> Dense(10)."""

    FEATURE_DIM = 128
    FLAT_DIM = 256

    def __init__(self, seed=0, n_classes=10):
        rng = np.random.default_rng(seed)

        def he(shape, fan_in):
            return rng.normal(0, np.sqrt(2.0 / fan_in), shape)

        self.p = {
            "W1": he((8, 1, 3, 3), 9), "b1": np.zeros(8),
            "W2": he((16, 8, 3, 3), 72), "b2": np.zeros(16),
            "W3": he((256, 128), 256), "b3": np.zeros(128),
            "W4": he((128, n_classes), 128), "b4": np.zeros(n_classes),
        }

    # ---- forward ----
    def _forward(self, x):
        p, c = self.p, {}
        c1, c["conv1"] = conv_forward(x, p["W1"], p["b1"])
        r1 = np.maximum(c1, 0); c["c1"] = c1
        p1, c["pool"] = pool_forward(r1)
        c2, c["conv2"] = conv_forward(p1, p["W2"], p["b2"])
        r2 = np.maximum(c2, 0); c["c2"] = c2
        flat = r2.reshape(x.shape[0], -1); c["r2shape"] = r2.shape; c["flat"] = flat
        z3 = flat @ p["W3"] + p["b3"]; c["z3"] = z3
        h = np.maximum(z3, 0); c["h"] = h
        return h @ p["W4"] + p["b4"], c

    def logits(self, x, bs=512):
        return np.vstack([self._forward(x[i:i + bs])[0] for i in range(0, len(x), bs)])

    def predict(self, x):
        return self.logits(x).argmax(1)

    def conv1_maps(self, x):
        """ReLU feature maps of the first conv layer, shape (N, 8, 8, 8)."""
        _, c = self._forward(x)
        return np.maximum(c["c1"], 0)

    def features(self, x, layer="fc", bs=512):
        """layer='fc' -> 128-D penultimate features; layer='flat' -> 256-D last conv features."""
        out = []
        for i in range(0, len(x), bs):
            _, c = self._forward(x[i:i + bs])
            out.append(c["h"] if layer == "fc" else c["flat"])
        return np.vstack(out)

    # ---- training ----
    def fit(self, Xtr, ytr, Xte, yte, epochs=40, bs=32, lr=2e-3, seed=0, verbose=True):
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(x) for k, x in self.p.items()}
        t, hist = 0, []
        for ep in range(1, epochs + 1):
            perm = rng.permutation(len(Xtr))
            losses = []
            for i in range(0, len(Xtr), bs):
                idx = perm[i:i + bs]
                xb, yb = Xtr[idx], ytr[idx]
                logits, c = self._forward(xb)
                pr = softmax(logits)
                losses.append(-np.log(pr[np.arange(len(yb)), yb] + 1e-12).mean())
                dl = pr.copy(); dl[np.arange(len(yb)), yb] -= 1; dl /= len(yb)
                g = {}
                g["W4"] = c["h"].T @ dl; g["b4"] = dl.sum(0)
                dh = (dl @ self.p["W4"].T) * (c["z3"] > 0)
                g["W3"] = c["flat"].T @ dh; g["b3"] = dh.sum(0)
                dr2 = (dh @ self.p["W3"].T).reshape(c["r2shape"]) * (c["c2"] > 0)
                dp1, g["W2"], g["b2"] = conv_backward(dr2, c["conv2"], self.p["W2"])
                dr1 = pool_backward(dp1, c["pool"]) * (c["c1"] > 0)
                _, g["W1"], g["b1"] = conv_backward(dr1, c["conv1"], self.p["W1"], need_dx=False)
                t += 1
                for k in self.p:
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                    mh, vh = m[k] / (1 - 0.9 ** t), v[k] / (1 - 0.999 ** t)
                    self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
            tr_acc = (self.predict(Xtr) == ytr).mean()
            te_acc = (self.predict(Xte) == yte).mean()
            hist.append({"epoch": ep, "loss": float(np.mean(losses)),
                         "train_acc": float(tr_acc), "test_acc": float(te_acc)})
            if verbose:
                print(f"epoch {ep:02d} loss {hist[-1]['loss']:.4f} train {tr_acc:.4f} test {te_acc:.4f}")
        return hist

    def save(self, path):
        np.savez(path, **self.p)

    @classmethod
    def load(cls, path):
        net = cls()
        d = np.load(path)
        net.p = {k: d[k] for k in d.files}
        return net
