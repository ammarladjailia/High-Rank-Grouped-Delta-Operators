"""MNIST runs (Revision 3) with the exact canonical CIFAR-10 pipeline of train.py / evaluate.py.

train.py and evaluate.py are reused unchanged: only their dataset and transforms are
swapped for MNIST inside this process.

Protocol (identical to CIFAR-10 except where stated):
  * same architectures and parameter counts as the CIFAR-10 runs: the grey-level
    image is repeated on 3 channels (as in the original JMLR suite), native 28x28;
  * no data augmentation (no crop/flip for digits); MNIST mean/std normalization;
  * 10% validation split of the 60,000 training images (6,000), same seeded split code;
  * SGD, lr 0.1, momentum 0.9, wd 5e-4, cosine schedule, grad clip 1.0, batch 128;
  * 20 epochs (configs/mnist_*.yaml);
  * checkpoint_best.pt selected on validation accuracy, then evaluated once on the
    10,000-image MNIST test set (result.json).

Usage: python train_mnist.py --config configs/mnist_beta_02.yaml [--seeds 42] [--dry-run]
"""
import sys
import types

import torch
import torchvision
import torchvision.transforms as T

import train
import evaluate

MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)


def _mnist_transform():
    return T.Compose([
        T.ToTensor(),
        T.Normalize(MNIST_MEAN, MNIST_STD),
        T.Lambda(lambda x: x.repeat(3, 1, 1)),  # [1,28,28] -> [3,28,28]
    ])


class _TransformsShim(types.SimpleNamespace):
    """Every Compose(...) built by train.py / evaluate.py becomes the MNIST transform."""

    def __getattr__(self, name):
        return getattr(T, name)

    @staticmethod
    def Compose(_ignored):
        return _mnist_transform()


def _mnist_dataset(root, train=True, download=True, transform=None):
    return torchvision.datasets.MNIST(root=root, train=train, download=download, transform=transform)


class _DatasetsShim(types.SimpleNamespace):
    def __getattr__(self, name):
        return getattr(torchvision.datasets, name)

    CIFAR10 = staticmethod(_mnist_dataset)


class _TorchvisionShim(types.SimpleNamespace):
    def __getattr__(self, name):
        return getattr(torchvision, name)


def install_mnist_shims():
    tv = _TorchvisionShim(datasets=_DatasetsShim())
    for mod in (train, evaluate):
        mod.torchvision = tv
        mod.transforms = _TransformsShim()


if __name__ == "__main__":
    install_mnist_shims()
    args_cfg = sys.argv[sys.argv.index("--config") + 1]
    cfg = train.load_config(args_cfg)
    assert cfg["dataset"]["name"] == "MNIST", f"{args_cfg} is not an MNIST config"
    # same CLI as train.py
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()
    seeds = args.seeds if args.seeds else cfg["experiment"]["seeds"]
    for seed in seeds:
        train.run_one_seed(cfg, seed, args)
        if args.dry_run:
            break
