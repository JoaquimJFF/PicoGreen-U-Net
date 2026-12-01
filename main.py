# Made using AI over a preliminary human code!

import os
from datetime import datetime

import keras
import numpy as np
import pandas as pd

from unet.aumentacao import gerar_dataset_aumentado
from unet.aux_functions import split_folds, unet_weight_maps
from unet.classify_pixels_unet import GrandUNet


###############################################################################
####                            Configuration                              ####
###############################################################################

RANDOM_SEED = 6

NUM_FOLDS = 5
NUM_TYPES_AUGMENTATIONS = 7

MODEL_SIZE = (512, 512)

PATIENCE = 10
LR_PHASE_1 = 1e-4
LR_PHASE_2 = 1e-5

batch_size = 4

epochs_phase_1 = 30
epochs_phase_2 = 20

dropout_values = [0, 0.1, 0.2, 0.3]

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("logs", exist_ok=True)


###############################################################################
####                         Auxiliary Functions                           ####
###############################################################################

def numeric_batch(data, dtype, name):
    """Convert a collection of equally shaped arrays into a numeric batch."""

    if isinstance(data, np.ndarray) and data.dtype != object:
        result = np.asarray(data, dtype=dtype)

    else:
        result = np.stack(
            [np.asarray(item) for item in data]
        ).astype(dtype)

    if result.ndim < 3:
        raise ValueError(
            f"{name} has an unexpected shape: {result.shape}"
        )

    if not np.isfinite(result).all():
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )

    return result


def validate_image_mask_pair(images, masks, name):

    if len(images) != len(masks):
        raise ValueError(
            f"{name}: different numbers of images and masks."
        )

    if images.shape[1:3] != masks.shape[1:3]:
        raise ValueError(
            f"{name}: image and mask spatial dimensions differ."
        )


###############################################################################
####                          Load Original Data                            ####
###############################################################################

keras.utils.set_random_seed(RANDOM_SEED)

recom_images = np.load(
    "data/X_train.npy",
    allow_pickle=True
)

recom_masks = np.load(
    "data/y_train.npy",
    allow_pickle=True
)

true_images = np.load(
    "data/X_test.npy",
    allow_pickle=True
)

true_masks = np.load(
    "data/y_test.npy",
    allow_pickle=True
)


###############################################################################
####                         Resize All Images                             ####
###############################################################################

shapeist_nutshell = GrandUNet()

shapeist_nutshell.unet_initialize(
    MODEL_SIZE,
    load_weights=False
)

recom_images = np.stack([
    shapeist_nutshell.unet_image_resize(image)
    for image in recom_images
]).astype(np.float32)

recom_masks = np.stack([
    shapeist_nutshell.unet_image_resize(
        mask,
        is_mask=True
    )
    for mask in recom_masks
]).astype(np.uint8)

true_images = np.stack([
    shapeist_nutshell.unet_image_resize(image)
    for image in true_images
]).astype(np.float32)

true_masks = np.stack([
    shapeist_nutshell.unet_image_resize(
        mask,
        is_mask=True
    )
    for mask in true_masks
]).astype(np.uint8)

del shapeist_nutshell

validate_image_mask_pair(
    recom_images,
    recom_masks,
    "Training dataset"
)

validate_image_mask_pair(
    true_images,
    true_masks,
    "External dataset"
)

if not set(np.unique(recom_masks)).issubset({0, 1, 2}):
    raise ValueError("Training masks contain unexpected class labels.")

if not set(np.unique(true_masks)).issubset({0, 1, 2}):
    raise ValueError("External masks contain unexpected class labels.")

if len(true_images) == 0:
    raise ValueError("External dataset is empty.")


###############################################################################
####                      Split Original Data into Folds                   ####
###############################################################################

x_trains, y_trains, indexes = split_folds(
    recom_images,
    recom_masks,
    n_folds=NUM_FOLDS,
    seed=RANDOM_SEED
)

if len(x_trains) != NUM_FOLDS or len(y_trains) != NUM_FOLDS:
    raise ValueError("split_folds returned an unexpected number of folds.")

# Ensure that every fold is a numeric array, not an object array.
x_trains = [
    numeric_batch(fold, np.float32, f"x_trains[{i}]")
    for i, fold in enumerate(x_trains)
]

y_trains = [
    numeric_batch(fold, np.uint8, f"y_trains[{i}]")
    for i, fold in enumerate(y_trains)
]

for i in range(NUM_FOLDS):

    validate_image_mask_pair(
        x_trains[i],
        y_trains[i],
        f"Fold {i}"
    )

    if not set(np.unique(y_trains[i])).issubset({0, 1, 2}):
        raise ValueError(
            f"Fold {i} contains unexpected class labels."
        )


###############################################################################
####                         Grid Search and CV                            ####
###############################################################################

results = []
histories = []

for dropout_v in dropout_values:

    print(f"\n{'=' * 70}")
    print(f"Dropout: {dropout_v}")
    print(f"{'=' * 70}")

    for i in range(NUM_FOLDS):

        print(f"\nFold {i + 1}/{NUM_FOLDS}")

        # The validation fold remains completely unaugmented.
        x_val = x_trains[i]
        y_val = y_trains[i]

        # All other folds are used for training.
        others = [
            j for j in range(NUM_FOLDS)
            if j != i
        ]

        x_fit_original = np.concatenate(
            [x_trains[j] for j in others],
            axis=0
        )

        y_fit_original = np.concatenate(
            [y_trains[j] for j in others],
            axis=0
        )

        # Keep augmentation reproducible across dropout values.
        keras.utils.set_random_seed(RANDOM_SEED + i)

        x_fit, y_fit = gerar_dataset_aumentado(
            x_fit_original,
            y_fit_original,
            n_aumentacoes=NUM_TYPES_AUGMENTATIONS
        )

        x_fit = numeric_batch(
            x_fit,
            np.float32,
            "x_fit"
        )

        y_fit = numeric_batch(
            y_fit,
            np.uint8,
            "y_fit"
        )

        validate_image_mask_pair(
            x_fit,
            y_fit,
            "Augmented training dataset"
        )

        if not set(np.unique(y_fit)).issubset({0, 1, 2}):
            raise ValueError(
                "Augmented masks contain unexpected class labels."
            )

        # Compute weights after augmentation, so every augmented mask
        # receives its own corresponding weight map.
        w_fit = np.asarray(
            unet_weight_maps(y_fit),
            dtype=np.float32
        )

        if w_fit.shape != y_fit.shape:
            raise ValueError(
                f"Weight maps have shape {w_fit.shape}; "
                f"expected {y_fit.shape}."
            )

        if not np.isfinite(w_fit).all():
            raise ValueError("Weight maps contain NaN or infinite values.")

        tag = f"{RUN_ID}_drop{dropout_v}_fold{i}"

        checkpoint_phase_1 = (
            f"checkpoints/{tag}_phase1.weights.h5"
        )

        checkpoint_phase_2 = (
            f"checkpoints/{tag}_phase2.weights.h5"
        )

        csv_phase_1 = f"logs/{tag}_phase1.csv"
        csv_phase_2 = f"logs/{tag}_phase2.csv"

        # Reset model initialization seed.
        keras.utils.set_random_seed(RANDOM_SEED)

        candidate_model = GrandUNet(
            batch_size=batch_size,
            dropout=dropout_v
        )

        candidate_model.unet_initialize(
            MODEL_SIZE,
            weights_filename="model.h5",
            load_weights=True,
            automated_shape_adjustment=True
        )

        #######################################################################
        # Phase 1: decoder training, encoder and bottleneck frozen
        #######################################################################

        candidate_model.transfer_learning_mode(
            activate=True,
            unfreezed_layers=["decoder"],
            learning_rate=LR_PHASE_1,
            freeze_encoder_bn=True
        )

        candidate_model.train_model(
            x_fit,
            y_fit,
            x_val,
            y_val,
            epochs=epochs_phase_1,
            patience=PATIENCE,
            checkpoint_path=checkpoint_phase_1,
            csv_path=csv_phase_1,
            w_train=w_fit,
            verbose=2
        )

        #######################################################################
        # Phase 2: all convolutional blocks unfrozen
        #######################################################################

        candidate_model.transfer_learning_mode(
            activate=True,
            unfreezed_layers=["all"],
            learning_rate=LR_PHASE_2,
            freeze_encoder_bn=True
        )

        candidate_model.train_model(
            x_fit,
            y_fit,
            x_val,
            y_val,
            epochs=epochs_phase_2,
            patience=PATIENCE,
            checkpoint_path=checkpoint_phase_2,
            csv_path=csv_phase_2,
            w_train=w_fit,
            verbose=2
        )

        #######################################################################
        # Extract best validation result from phase 2
        #######################################################################

        history = candidate_model.history_df

        last_phase = history[
            history["phase"] == history["phase"].max()
        ]

        if last_phase.empty or not last_phase["val_loss"].notna().any():
            raise RuntimeError(
                f"No valid validation history for {tag}."
            )

        best = last_phase.loc[
            last_phase["val_loss"].idxmin()
        ]

        results.append({
            "dropout": dropout_v,
            "fold": i,
            "best_epoch": int(best["epoch"]),
            "val_loss": float(best["val_loss"]),
            "miou": float(best["val_miou"]),
            "iou_nucleus": float(best["val_iou_nucleus"]),
            "iou_boundary": float(best["val_iou_boundary"])
        })

        histories.append(
            history.assign(
                dropout=dropout_v,
                fold=i
            )
        )

        # Release model resources before the next run.
        del candidate_model
        keras.backend.clear_session()


###############################################################################
####                          Save CV Results                              ####
###############################################################################

cv_results = pd.DataFrame(results)

cv_history = pd.concat(
    histories,
    ignore_index=True
)

cv_results.to_csv(
    f"logs/{RUN_ID}_cv_results.csv",
    index=False
)

cv_history.to_csv(
    f"logs/{RUN_ID}_cv_history.csv",
    index=False
)


###############################################################################
####                       Summarize Grid Search                           ####
###############################################################################

summary = cv_results.groupby("dropout")[
    [
        "val_loss",
        "miou",
        "iou_nucleus",
        "iou_boundary"
    ]
].agg(["mean", "std"])

print("\nCross-validation summary:")
print(summary)

# Select dropout according to mean validation loss.
mean_val_loss = cv_results.groupby("dropout")[
    "val_loss"
].mean()

best_dropout = mean_val_loss.idxmin()

# Select the best individual fold for this dropout.
best_run = (
    cv_results[cv_results["dropout"] == best_dropout]
    .sort_values("val_loss")
    .iloc[0]
)

best_fold = int(best_run["fold"])

best_tag = (
    f"{RUN_ID}_drop{best_dropout}_fold{best_fold}"
)

checkpoint_path = (
    f"checkpoints/{best_tag}_phase2.weights.h5"
)

if not os.path.isfile(checkpoint_path):
    raise FileNotFoundError(
        f"Best checkpoint not found: {checkpoint_path}"
    )

print(f"\nBest dropout: {best_dropout}")
print(f"Best fold: {best_fold}")
print(f"CV validation loss: {best_run['val_loss']:.4f}")


###############################################################################
####                         External Inference                            ####
###############################################################################

best_model = GrandUNet(
    batch_size=batch_size,
    dropout=best_dropout
)

best_model.unet_initialize(
    MODEL_SIZE,
    weights_filename="model.h5",
    load_weights=True,
    automated_shape_adjustment=True
)

best_model.model.load_weights(checkpoint_path)

# Normalize external images exactly as in train_model().
true_images_prepared = best_model._prepare_x(
    true_images,
    normalize=True
)

prediction_batch_size = min(
    batch_size,
    len(true_images_prepared)
)

# Prediction with the fine-tuned model.
true_predictions = best_model.model.predict(
    true_images_prepared,
    batch_size=prediction_batch_size,
    verbose=1
)

true_predictions = np.argmax(
    true_predictions,
    axis=-1
).astype(np.uint8)


###############################################################################
####                      Original Model Inference                         ####
###############################################################################

pretrained_model = GrandUNet(
    batch_size=batch_size,
    dropout=best_dropout
)

pretrained_model.unet_initialize(
    MODEL_SIZE,
    weights_filename="model.h5",
    load_weights=True,
    automated_shape_adjustment=True
)

# Same normalized external images.
pretrained_predictions = pretrained_model.model.predict(
    true_images_prepared,
    batch_size=prediction_batch_size,
    verbose=1
)

pretrained_predictions = np.argmax(
    pretrained_predictions,
    axis=-1
).astype(np.uint8)


###############################################################################
####                          Save Predictions                             ####
###############################################################################

true_labels = true_masks.astype(np.uint8)

np.savez_compressed(
    f"logs/{RUN_ID}_predictions_external.npz",
    best_model_predictions=true_predictions,
    pretrained_model_predictions=pretrained_predictions,
    true_labels=true_labels
)

print("\nExternal predictions saved successfully.")