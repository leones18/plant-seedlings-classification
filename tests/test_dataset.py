import torch
from PIL import Image
from torch.utils.data import DataLoader

from plant_seedlings.data.dataloaders import build_dataloaders
from plant_seedlings.data.dataset import PlantSeedlingsDataset, UnlabeledImageDataset
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import make_split
from plant_seedlings.data.transforms import build_eval_transform

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def test_dataset_items(train_dir):
    tr, _ = make_split(index_image_folder(train_dir))
    ds = PlantSeedlingsDataset(tr, train_dir, transform=build_eval_transform(32, MEAN, STD))
    assert len(ds) == len(tr)
    x, y = ds[0]
    assert x.shape == (3, 32, 32) and x.dtype == torch.float32
    assert y == tr.iloc[0]["label_idx"]


def test_rgba_images_are_converted(train_dir):
    df = index_image_folder(train_dir)
    rgba = [p for p in df["filepath"] if Image.open(train_dir / p).mode == "RGBA"]
    assert rgba, "fixture should contain RGBA images"
    tr, _ = make_split(df)
    ds = PlantSeedlingsDataset(tr, train_dir, transform=None)
    assert all(ds[i][0].mode == "RGB" for i in range(len(ds)))


def test_batching(train_dir):
    tr, _ = make_split(index_image_folder(train_dir))
    ds = PlantSeedlingsDataset(tr, train_dir, transform=build_eval_transform(32, MEAN, STD))
    x, y = next(iter(DataLoader(ds, batch_size=8)))
    assert x.shape == (8, 3, 32, 32) and y.shape == (8,)


def test_unlabeled_dataset(synthetic_root):
    ds = UnlabeledImageDataset(synthetic_root / "test", transform=build_eval_transform(32, MEAN, STD))
    x, name = ds[0]
    assert x.shape == (3, 32, 32) and name.endswith(".png")


def test_build_dataloaders(smoke_cfg):
    bundle = build_dataloaders(smoke_cfg)
    assert len(bundle.class_names) == 12
    assert set(bundle.train_df["filepath"]).isdisjoint(bundle.val_df["filepath"])
    # validation loader: fixed order, eval transform without randomness
    assert not isinstance(bundle.val_loader.sampler, torch.utils.data.RandomSampler)
    xb1, _ = next(iter(bundle.val_loader))
    xb2, _ = next(iter(bundle.val_loader))
    assert torch.equal(xb1, xb2)


def test_max_samples_per_class_never_mixes_splits(smoke_cfg):
    smoke_cfg["data"]["max_samples_per_class"] = 2
    bundle = build_dataloaders(smoke_cfg)
    assert bundle.train_df["label"].value_counts().max() <= 2
    assert set(bundle.train_df["split"]) == {"train"} and set(bundle.val_df["split"]) == {"val"}
