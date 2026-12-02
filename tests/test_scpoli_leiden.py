import numpy as np
import pytest
import scanpy as sc
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from scarches.models.scpoli import scPoli
from scarches.trainers.scpoli._utils import leiden_clusters

FLAVORS = [None, "leidenalg", "igraph", "rapids"]


@pytest.mark.parametrize("flavor", FLAVORS)
def test_leiden_clusters(flavor):
    if flavor == "rapids":
        pytest.importorskip("rapids_singlecell")
    latent, truth = make_blobs(n_samples=2000, n_features=10, centers=6, random_state=0)
    labels = leiden_clusters(latent.astype(np.float32), resolution=0.1, flavor=flavor)
    assert labels.shape == (2000,)
    assert adjusted_rand_score(truth, labels) > 0.9


def test_leiden_clusters_unknown_flavor():
    with pytest.raises(ValueError, match="leiden_flavor"):
        leiden_clusters(np.zeros((10, 2), dtype=np.float32), resolution=1, flavor="louvain")


def test_scpoli_unlabeled_prototypes_igraph():
    rng = np.random.default_rng(0)
    cell_type = rng.integers(0, 3, 600)
    rates = rng.gamma(1, 2, size=(3, 100))
    adata = sc.AnnData(rng.poisson(rates[cell_type]).astype(np.float32))
    adata.obs["batch"] = np.repeat(["a", "b"], 300)
    adata.obs["cell_type"] = cell_type.astype(str)
    model = scPoli(
        adata, condition_keys="batch", cell_type_keys="cell_type", labeled_indices=list(range(300))
    )
    model.train(n_epochs=2, pretraining_epochs=1, leiden_flavor="igraph", clustering_res=0.5)
    assert len(model.prototypes_unlabeled_["mean"]) > 0
