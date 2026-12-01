import os
from skimage import transform
import numpy as np

from cellprofiler_core.image import Image, ImageSetList
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.object import ObjectSet
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.preferences import set_headless
from cellprofiler_core.workspace import Workspace

from cellprofiler.modules import threshold
from cellprofiler.modules.identifyprimaryobjects import (
    FH_THRESHOLDING,
    UN_NONE,
    WA_NONE,
    IdentifyPrimaryObjects
)


###############################################################################
####                            Configuration                              ####
###############################################################################

TEST_IMAGES_PATH = "data/X_test.npy"
LABELS_OUTPUT_PATH = "logs/cellprofiler_labels.npy"
MASK_OUTPUT_PATH = "logs/cellprofiler_nucleus_mask.npy"

MODEL_SIZE = (512, 512)

# Typical nucleus diameter range, in pixels. Objects outside this range
# are discarded. Adjust to the real nuclei of the dataset.
MIN_DIAMETER_PX = 10
MAX_DIAMETER_PX = 100

INPUT_NAME = "CP_Input"
OBJECTS_NAME = "Nucleos"

os.makedirs("logs", exist_ok=True)


###############################################################################
####                         Auxiliary Functions                           ####
###############################################################################

def load_test_images(path, expected_shape):
    """Load the test images as a float32 stack of shape (N, H, W)."""

    data = np.load(path, allow_pickle=True)

    images = []

    for index, item in enumerate(data):

        image = np.asarray(item, dtype=np.float32)

        if image.ndim == 3 and image.shape[-1] == 1:
            image = image[..., 0]

        image = unet_image_resize(
            image,
            expected_shape,
            is_mask=False
        )

        if image.shape != tuple(expected_shape):
            raise ValueError(
                f"Image {index} has shape {image.shape}; "
                f"expected {tuple(expected_shape)}."
            )

        if not np.isfinite(image).all():
            raise ValueError(
                f"Image {index} contains NaN or infinite values."
            )

        images.append(image)

    if len(images) == 0:
        raise ValueError("The test set is empty.")

    return np.stack(images)


def normalize_minmax(image):
    """Scale one image to [0, 1], as GrandUNet._prepare_x does."""

    low = image.min()
    high = image.max()

    return (image - low) / max(float(high - low), 1e-8)

def unet_image_resize(image, target_shape, is_mask=False):
    """Resize an image or mask to the model's input dimensions."""

    image = np.asarray(image)

    if image.ndim < 2:
        raise ValueError("Image must have at least two dimensions.")

    target_shape = tuple(target_shape)
    shape = target_shape + tuple(image.shape[2:])

    if shape == image.shape:
        return image

    return transform.resize(
        image,
        shape,
        order=0 if is_mask else 1,
        preserve_range=True,
        anti_aliasing=not is_mask
    )

###############################################################################
####                         IdentifyPrimaryObjects                        ####
###############################################################################

def build_identify_primary_objects():
    """Create the module and a pipeline that contains it."""

    set_headless()

    module = IdentifyPrimaryObjects()

    module.x_name.value = INPUT_NAME
    module.y_name.value = OBJECTS_NAME

    module.size_range.value = (MIN_DIAMETER_PX, MAX_DIAMETER_PX)
    module.exclude_size.value = True
    module.exclude_border_objects.value = False

    module.use_advanced.value = True

    # Global Otsu threshold, no correction factor.
    module.threshold.threshold_scope.value = threshold.TS_GLOBAL
    module.threshold.global_operation.value = threshold.TM_OTSU
    module.threshold.threshold_correction_factor.value = 1.0

    # Touching nuclei are not split by intensity peaks or by shape.
    module.unclump_method.value = UN_NONE
    module.watershed_method.value = WA_NONE

    module.fill_holes.value = FH_THRESHOLDING

    pipeline = Pipeline()

    # add_module places the module according to its module number.
    module.set_module_num(1)
    pipeline.add_module(module)

    return pipeline, module


def identify_objects(pipeline, module, image):
    """Run the module on one normalized image; return an int32 label map."""

    image_set_list = ImageSetList()

    image_set = image_set_list.get_image_set(0)
    image_set.add(INPUT_NAME, Image(image))

    object_set = ObjectSet()

    workspace = Workspace(
        pipeline,
        module,
        image_set,
        object_set,
        Measurements(),
        image_set_list
    )

    module.run(workspace)

    objects = object_set.get_objects(OBJECTS_NAME)

    return np.asarray(objects.segmented, dtype=np.int32)


###############################################################################
####                              Execution                                ####
###############################################################################

images = load_test_images(TEST_IMAGES_PATH, MODEL_SIZE)

pipeline, module = build_identify_primary_objects()

labels = np.zeros(images.shape, dtype=np.int32)

for index, image in enumerate(images):

    labels[index] = identify_objects(
        pipeline,
        module,
        normalize_minmax(image)
    )

    n_objects = int(labels[index].max())

    print(f"Image {index + 1}/{len(images)}: {n_objects} objects")

# Class 1 is nucleus in the U-Net label convention (0 background,
# 1 nucleus, 2 boundary). The boundary is not produced by this baseline.
nucleus_mask = (labels > 0).astype(np.uint8)

np.save(LABELS_OUTPUT_PATH, labels)
np.save(MASK_OUTPUT_PATH, nucleus_mask)

print(f"\nBaseline saved to {LABELS_OUTPUT_PATH} and {MASK_OUTPUT_PATH}.")
