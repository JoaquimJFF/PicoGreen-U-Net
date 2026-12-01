# Made using AI for mathematical refinement!

import numpy as np
from scipy import ndimage as ndi

def split_folds(
    images,
    masks,
    n_folds: int = 5,
    seed: int = 0
    ):
    """Splits images and masks into n_folds disjoint sets (k-fold).

    images, masks: lists or object arrays containing individual images
        and masks. Their spatial dimensions may differ.
    n_folds: number of sets; when the number of samples is not divisible
        by n_folds, the first sets receive one extra sample.
    seed: makes the split reproducible.

    Returns x, y, indexes, three lists with n_folds items each.
    """

    images = list(images)
    masks = list(masks)

    if len(images) != len(masks):
        raise ValueError(
            f"images ({len(images)}) and masks ({len(masks)}) differ in size."
        )

    n_samples = len(images)

    if not 2 <= n_folds <= n_samples:
        raise ValueError(
            f"n_folds must be between 2 and the number of samples "
            f"({n_samples})."
        )

    order = np.random.default_rng(seed).permutation(n_samples)
    indexes = [np.sort(part) for part in np.array_split(order, n_folds)]

    x = [[images[i] for i in part] for part in indexes]
    y = [[masks[i] for i in part] for part in indexes]

    return x, y, indexes
    

def unet_weight_map(
    mask,
    w0: float = 10.0,
    sigma: float = 5.0,
    nucleus_class: int = 1
    ):
    """Pixel-wise loss weight map of the U-Net paper (Ronneberger, 2015).

        w(x) = wc(x) + w0 * exp(-(d1(x) + d2(x))**2 / (2 * sigma**2))

    mask: 2D class image (0 = background, 1 = nucleus, 2 = boundary).
        No instance ids are needed: the boundary class separates touching
        nuclei, so each connected component of the nucleus class (4
        neighbours) is taken as one nucleus. If some nuclei were not
        separated by a boundary, they merge into a single component.
    w0, sigma: strength and range of the border term. The paper uses
        w0 = 10 and sigma ~ 5 pixels; sigma is in PIXELS, so adapt it to
        your resolution.
    d1, d2: distance (pixels) from x to the nearest and to the second
        nearest nucleus. The term acts on every pixel outside the nuclei,
        that is, on the background and on the boundary class.
    wc: class-balancing term, the inverse of the class frequency in the
        image, scaled so that its mean is 1 (the paper does not detail it).
    nucleus_class: value of the nucleus class in the mask.

    Returns a float32 array with the shape of mask.
    """

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("mask must be a 2D class image.")
    if not np.isin(mask, (0, 1, 2)).all():
        raise ValueError("mask must contain only the classes 0, 1 and 2.")

    # Nuclei as connected components of the nucleus class
    instances, n_nuclei = ndi.label(mask == nucleus_class)

    # Class-balancing term wc(x)
    values, inverse, counts = np.unique(
        mask, return_inverse=True, return_counts=True
    )
    class_weights = mask.size / (len(values) * counts)
    wc = class_weights[inverse].reshape(mask.shape)

    # Border term: the two smallest distances to the nuclei, kept on the fly
    border = np.zeros(mask.shape, dtype=np.float32)

    if n_nuclei >= 2:
        d1 = np.full(mask.shape, np.inf, dtype=np.float32)
        d2 = np.full(mask.shape, np.inf, dtype=np.float32)

        for nucleus_id in range(1, n_nuclei + 1):
            dist = ndi.distance_transform_edt(instances != nucleus_id)
            dist = dist.astype(np.float32)
            d2 = np.minimum(d2, np.maximum(d1, dist))
            d1 = np.minimum(d1, dist)

        border = w0 * np.exp(-((d1 + d2) ** 2) / (2 * sigma ** 2))
        border = border * (instances == 0)

    return (wc + border).astype(np.float32)


def unet_weight_maps(
    masks,
    w0: float = 10.0,
    sigma: float = 5.0,
    nucleus_class: int = 1
    ):
    """Applies unet_weight_map to every mask of an (N, H, W) array.

    Returns a float32 array (N, H, W), aligned with masks. Compute it once
    per dataset (about half a second per 512x512 image with ~60 nuclei)
    and keep it aligned with the images.
    """

    masks = np.asarray(masks)

    weights = [
        unet_weight_map(single, w0, sigma, nucleus_class)
        for single in masks
    ]

    return np.stack(weights).astype(np.float32)