"""Meta-visualization of Ma, Sun, and Zou (2023), read by figures/example_groups.py, which defines the names that are used here."""


def meta(X):  # Ma, Sun, Zou 2023, written from the formulas in the paper
    n = len(X)
    k = min(50, n - 1, X.shape[1])
    C = PCA(k, random_state=0).fit_transform(X)
    nn = min(15, n - 1)
    g = 1 / np.median(pdist(C, "sqeuclidean"))
    f = [
        lambda: C[:, :2],
        lambda: MDS(2, random_state=0, n_init=1, max_iter=100).fit_transform(C),
        lambda: Isomap(n_neighbors=nn).fit_transform(C),
        lambda: LocallyLinearEmbedding(n_neighbors=nn, random_state=0).fit_transform(C),
        lambda: SpectralEmbedding(2, n_neighbors=nn, affinity="nearest_neighbors", random_state=0).fit_transform(C),
        lambda: KernelPCA(2, kernel="rbf", gamma=g).fit_transform(C),
        lambda: KernelPCA(2, kernel="rbf", gamma=4 * g).fit_transform(C),
        lambda: q.tsne(C),
        lambda: TSNE(2, perplexity=10, init="pca", random_state=0).fit_transform(C),
        lambda: umap.UMAP(random_state=0, n_neighbors=nn).fit_transform(C),
        lambda: umap.UMAP(random_state=0, n_neighbors=min(30, n - 1)).fit_transform(C),
    ]
    D = []
    for h in f:
        try:
            Y = np.asarray(h(), float)
            d = cdist(Y, Y)
            D.append(d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)) if np.isfinite(Y).all() else None
        except Exception:
            pass
    D = np.array(D)
    M = np.empty((n, n))
    for i in range(n):
        G = D[:, i] @ D[:, i].T
        s = np.abs(np.linalg.eigh(G)[1][:, -1])
        M[i] = s @ D[:, i] / s.sum()
    M = (M + M.T) / 2
    np.fill_diagonal(M, 0)
    return umap.UMAP(random_state=0, n_neighbors=nn, metric="precomputed").fit_transform(M)


def go(*a):
    pass
