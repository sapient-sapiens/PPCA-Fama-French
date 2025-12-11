import numpy as np 

rng = np.random.default_rng(seed = 42) 

# Do in numpy cuz no gradient descnet or anything... 

class PPCA: 
    def __init__(self, d, k, iter = 100): 
        self.d = d 
        self.k = k 
        self.iter = iter 
        self.w = rng.normal(-1, 1, (d, k))
        self.sigma = 0.5 
        self.mean = rng.normal(-1, 1, d) 
    def fit(self, x):
        d, n = x.shape
        self.d = d
        self.mean = np.nanmean(x, axis=1, keepdims=True) # nans 
        Xc = x - self.mean
        k = self.k
        for _ in range(self.iter):
            S_k = self.w.T @ self.w + self.sigma * np.eye(k)
            M = np.linalg.solve(S_k, self.w.T)
            Ez = M @ Xc
            Sigma_z = np.eye(k) - M @ self.w
            Exz = Xc @ Ez.T
            Ezz = Ez @ Ez.T + n * Sigma_z
            self.w = Exz @ np.linalg.inv(Ezz)
            XtX = np.sum(Xc * Xc)
            term2 = 2.0 * np.trace(self.w.T @ Exz)
            term3 = np.trace((self.w.T @ self.w) @ Ezz)
            self.sigma = (XtX - term2 + term3) / (n * d)
        self.mean = self.mean.reshape(d,)

    def predict(self, x):
        W = self.w
        d, k = W.shape[0], W.shape[1]
        mu = self.mean.reshape(d, 1)
        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape(d, 1)
        assert x.shape[0] == d, f"expected first dim {d}, got {x.shape}"
        Xc = x - mu
        S_k = W.T @ W + (self.sigma) * np.eye(k)
        M   = np.linalg.solve(S_k, W.T)
        Ez = M @ Xc
        return Ez[:, 0] if Ez.shape[1] == 1 else Ez

