# Code derived from the kind user VolkerH (https://github.com/VolkerH/unet-nuclei/tree/master)!!!

# Made using AI for error depuration and mathematical enhancement!

import os

import keras
import numpy as np
from skimage import transform


###############################################################################
####                     General Management of the UNet                    ####
###############################################################################

class GrandUNet:

    def __init__(
        self,
        bn_momentum: float = 0.1,
        batch_size: int = 1,
        dropout: float = 0
    ):

        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the interval [0, 1).")

        self.option_dict_conv = {
            "activation": "relu",
            "padding": "same"
        }

        self.bn_momentum = 1 - bn_momentum
        self.batch_size = batch_size
        self.dropout = dropout

        self.model = None
        self.history_df = None
        self._tl_config = {}
        self._is_compiled = False


    def unet_initialize(
        self,
        input_shape,
        weights_filename="",
        load_weights=True,
        automated_shape_adjustment=False
    ):

        unet_shape = self.unet_shape_resize(input_shape, 3)

        if tuple(input_shape) != tuple(unet_shape) and not automated_shape_adjustment:
            raise ValueError(
                f"Shape {input_shape} is not compatible with 3 max-pooling "
                f"layers. Consider setting automated_shape_adjustment=True."
            )

        if self.model is None:

            dim1, dim2 = unet_shape

            self.model = self.get_model_3_class(dim1, dim2)
            self._is_compiled = False

            print("Model initialized.")

        else:

            current_shape = tuple(self.model.input_shape[1:3])

            if current_shape != tuple(unet_shape):
                raise ValueError(
                    f"Existing model has input shape {current_shape}, "
                    f"but requested shape is {unet_shape}. "
                    "Initialize a new GrandUNet instance."
                )

        if load_weights:

            if not weights_filename:
                raise ValueError(
                    "A weights_filename must be provided when load_weights=True."
                )

            if not os.path.isfile(weights_filename):
                raise FileNotFoundError(
                    f"Weights file not found: {weights_filename}"
                )

            self.model.load_weights(weights_filename)
            print("Weights loaded.")


    def unet_classify(self, input_image, resize_to_model=True):

        if self.model is None:
            raise RuntimeError("Initialize the model first.")

        input_image = np.asarray(input_image)

        if input_image.ndim != 2:
            raise ValueError("input_image must be a 2D grayscale image.")

        dim1, dim2 = input_image.shape
        mdim1, mdim2 = self.model.input_shape[1:3]

        needs_resize = (dim1, dim2) != (mdim1, mdim2)

        if needs_resize:

            if not resize_to_model:
                raise ValueError(
                    "Image size does not match model size. "
                    "Set resize_to_model=True."
                )

            input_image = transform.resize(
                input_image,
                (mdim1, mdim2),
                preserve_range=True,
                anti_aliasing=True
            )

        images = input_image[np.newaxis, ...]

        images = self._prepare_x(images, normalize=True)

        pixel_classification = self.model.predict(
            images,
            batch_size=self.batch_size,
            verbose=0
        )

        retval = pixel_classification[0]

        if needs_resize:

            retval = transform.resize(
                retval,
                (dim1, dim2, retval.shape[-1]),
                preserve_range=True,
                anti_aliasing=False
            )

            # Restore probability normalization after interpolation.
            retval = retval / np.maximum(
                retval.sum(axis=-1, keepdims=True),
                1e-8
            )

        return retval


    ###########################################################################
    ####                       Auxiliary Methods                           ####
    ###########################################################################

    def get_model_3_class(self, dim1, dim2, exit_activation="softmax"):

        x, y = self.get_core(dim1, dim2)

        y = keras.layers.Conv2D(
            3,
            (1, 1),
            **self.option_dict_conv
        )(y)

        if exit_activation is not None:
            y = keras.layers.Activation(exit_activation)(y)

        model = keras.models.Model(x, y)

        return model


    def get_core(self, dim1, dim2):

        x = keras.layers.Input(shape=(dim1, dim2, 1))

        # Encoder
        a = self.conv_block(x, 64)
        b = self.conv_block(keras.layers.MaxPooling2D()(a), 128)
        c = self.conv_block(keras.layers.MaxPooling2D()(b), 256)
        d = self.conv_block(keras.layers.MaxPooling2D()(c), 512)

        # Decoder
        e = self.up_block(d, c, 256)
        f = self.up_block(e, b, 128)
        y = self.up_block(f, a, 64)

        return [x, y]


    def up_block(self, x, skip, filters):

        x = keras.layers.UpSampling2D()(x)
        x = keras.layers.Concatenate(axis=-1)([x, skip])

        return self.conv_block(
            x,
            filters,
            apply_dropout=True
        )


    def conv_block(self, x, filters, apply_dropout=False):

        x = keras.layers.Conv2D(
            filters,
            (3, 3),
            **self.option_dict_conv
        )(x)

        x = keras.layers.BatchNormalization(
            momentum=self.bn_momentum
        )(x)

        if apply_dropout and self.dropout > 0:

            x = keras.layers.SpatialDropout2D(
                self.dropout
            )(x)

        x = keras.layers.Conv2D(
            filters,
            (3, 3),
            **self.option_dict_conv
        )(x)

        x = keras.layers.BatchNormalization(
            momentum=self.bn_momentum
        )(x)

        return x


    def unet_image_resize(self, image, is_mask=False):
        """Resize an image or mask to the model's input dimensions."""

        if self.model is None:
            raise ValueError("Initialize the model first.")

        image = np.asarray(image)

        if image.ndim < 2:
            raise ValueError("Image must have at least two dimensions.")

        target_shape = tuple(self.model.input_shape[1:3])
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


    @staticmethod
    def unet_shape_resize(shape, n_pooling_layers):
        """Adjust spatial dimensions to multiples of 2**n_pooling_layers."""

        base = 2**n_pooling_layers

        rcsh = np.round(
            np.array(shape[:2]) / base
        ).astype(int)

        return tuple(
            base * np.clip(rcsh, 1, None)
        )


    ###########################################################################
    ####                       Transfer Learning                           ####
    ###########################################################################

    def transfer_learning_mode(
        self,
        activate=False,
        unfreezed_layers=None,
        learning_rate=1e-4,
        freeze_encoder_bn=True,
        loss=None
    ):
        """Configure trainable layers and recompile the model."""

        if self.model is None:
            raise RuntimeError("Build the model first.")

        if unfreezed_layers is None:
            unfreezed_layers = []

        layers = self.model.layers
        first_up = self._first_upsampling_index()

        if not activate:

            for layer in layers:
                layer.trainable = True

        else:

            for layer in layers:
                layer.trainable = False

            for item in unfreezed_layers:

                for index in self._layer_indices(item, first_up):
                    layers[index].trainable = True

            if freeze_encoder_bn:

                for layer in layers[:first_up]:

                    if isinstance(
                        layer,
                        keras.layers.BatchNormalization
                    ):
                        layer.trainable = False

        if loss is None:
            loss = keras.losses.CategoricalCrossentropy()

        self.model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=learning_rate
            ),
            loss=loss,
            metrics=[
                keras.metrics.OneHotMeanIoU(
                    num_classes=3,
                    name="miou"
                ),
                keras.metrics.OneHotIoU(
                    num_classes=3,
                    target_class_ids=[0],
                    name="iou_bg"
                ),
                keras.metrics.OneHotIoU(
                    num_classes=3,
                    target_class_ids=[1],
                    name="iou_nucleus"
                ),
                keras.metrics.OneHotIoU(
                    num_classes=3,
                    target_class_ids=[2],
                    name="iou_boundary"
                ),
            ]
        )

        self._is_compiled = True

        n_trainable = sum(
            int(np.prod(w.shape))
            for w in self.model.trainable_weights
        )

        n_total = self.model.count_params()

        self._tl_config = {
            "unfreezed_layers": str(list(unfreezed_layers)),
            "learning_rate": learning_rate,
            "trainable_params": n_trainable
        }

        print(
            f"Trainable parameters: {n_trainable:,} / {n_total:,}"
        )


    def train_model(
        self,
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=30,
        patience=10,
        phase=None,
        checkpoint_path=None,
        csv_path=None,
        normalize=True,
        callbacks=None,
        verbose=1,
        w_train=None
    ):
        """Train the model and accumulate the history of all phases."""

        import pandas as pd

        if self.model is None:
            raise RuntimeError("Build the model first.")

        if not self._is_compiled:
            raise RuntimeError("Call transfer_learning_mode first.")

        if epochs < 1 or patience < 1:
            raise ValueError("epochs and patience must be positive.")

        x_train = self._prepare_x(x_train, normalize)
        x_val = self._prepare_x(x_val, normalize)

        y_train = self._prepare_y(y_train)
        y_val = self._prepare_y(y_val)

        if y_train.shape[:3] != x_train.shape[:3]:
            raise ValueError("Training images and masks have incompatible shapes.")

        if y_val.shape[:3] != x_val.shape[:3]:
            raise ValueError("Validation images and masks have incompatible shapes.")

        if len(x_train) != len(y_train):
            raise ValueError("Training images and masks have different lengths.")

        if len(x_val) != len(y_val):
            raise ValueError("Validation images and masks have different lengths.")

        w_train = self._prepare_weight(w_train, x_train)

        previous = self.history_df

        if previous is None or previous.empty:
            initial_epoch = 0
            phase = 1 if phase is None else phase

        else:
            initial_epoch = int(previous["epoch"].max())

            if phase is None:
                phase = int(previous["phase"].max()) + 1

        cbs = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True
            )
        ]

        if checkpoint_path is not None:

            if not str(checkpoint_path).endswith(".weights.h5"):
                raise ValueError(
                    "checkpoint_path must end in .weights.h5"
                )

            cbs.append(
                keras.callbacks.ModelCheckpoint(
                    checkpoint_path,
                    monitor="val_loss",
                    save_best_only=True,
                    save_weights_only=True
                )
            )

        if csv_path is not None:

            cbs.append(
                keras.callbacks.CSVLogger(
                    csv_path,
                    append=True
                )
            )

        if callbacks:
            cbs.extend(callbacks)

        history = self.model.fit(
            x_train,
            y_train,
            batch_size=self.batch_size,
            sample_weight=w_train,
            epochs=initial_epoch + epochs,
            initial_epoch=initial_epoch,
            validation_data=(x_val, y_val),
            callbacks=cbs,
            shuffle=True,
            verbose=verbose
        )

        config = self._tl_config

        df = pd.DataFrame(history.history)

        df.insert(
            0,
            "epoch",
            range(
                initial_epoch + 1,
                initial_epoch + len(df) + 1
            )
        )

        df.insert(1, "phase", phase)

        df["learning_rate"] = config.get("learning_rate")
        df["unfreezed_layers"] = config.get("unfreezed_layers")
        df["trainable_params"] = config.get("trainable_params")

        if previous is None or previous.empty:
            self.history_df = df

        else:
            self.history_df = pd.concat(
                [previous, df],
                ignore_index=True
            )

        return df


    def _first_upsampling_index(self):

        for index, layer in enumerate(self.model.layers):

            if isinstance(layer, keras.layers.UpSampling2D):
                return index

        raise ValueError("The model has no UpSampling2D layer.")


    def _layer_indices(self, item, first_up):

        n_layers = len(self.model.layers)

        if isinstance(item, int):

            if not 0 <= item < n_layers:
                raise IndexError(
                    f"Layer index {item} is outside the model."
                )

            return [item]

        if item == "all":
            return range(n_layers)

        if item == "decoder":
            return range(first_up, n_layers)

        names = [
            layer.name
            for layer in self.model.layers
        ]

        if item not in names:
            raise ValueError(
                f"Layer '{item}' not found in the model."
            )

        return [names.index(item)]


    def _prepare_x(self, x, normalize=True):
        """Validate inputs and optionally normalize each image."""

        x = np.asarray(x, dtype=np.float32)

        if x.ndim == 3:
            x = x[..., np.newaxis]

        if x.ndim != 4 or x.shape[-1] != 1:
            raise ValueError(
                "x must have shape (N, H, W) or (N, H, W, 1)."
            )

        if x.shape[0] == 0:
            raise ValueError("x is empty.")

        if not np.isfinite(x).all():
            raise ValueError("x contains NaN or infinite values.")

        expected = tuple(self.model.input_shape[1:3])

        if x.shape[1:3] != expected:
            raise ValueError(
                f"Image size {x.shape[1:3]} differs from "
                f"model input {expected}."
            )

        if normalize:

            lo = x.min(axis=(1, 2, 3), keepdims=True)
            hi = x.max(axis=(1, 2, 3), keepdims=True)

            x = (x - lo) / np.maximum(hi - lo, 1e-8)

        return x


    def _prepare_y(self, y):
        """Validate masks and convert integer labels to one-hot."""

        y = np.asarray(y)

        if y.ndim == 3:

            y_numeric = np.asarray(y, dtype=np.float32)

            if not np.isfinite(y_numeric).all():
                raise ValueError("Masks contain NaN or infinite values.")

            if not np.all(y_numeric == np.floor(y_numeric)):
                raise ValueError("Integer masks contain non-integer values.")

            if np.any((y_numeric < 0) | (y_numeric >= 3)):
                raise ValueError("Mask labels must be 0, 1 or 2.")

            y = np.eye(3, dtype=np.float32)[y_numeric.astype(np.int32)]

        elif y.ndim == 4:

            y = np.asarray(y, dtype=np.float32)

            if y.shape[-1] != 3:
                raise ValueError(
                    "One-hot masks must have exactly 3 channels."
                )

            if not np.isfinite(y).all():
                raise ValueError("Masks contain NaN or infinite values.")

            if not np.allclose(
                y.sum(axis=-1),
                1,
                atol=1e-5
            ):
                raise ValueError(
                    "Each one-hot pixel must sum to 1."
                )

        else:

            raise ValueError(
                "y must have shape (N, H, W) or (N, H, W, 3)."
            )

        return y.astype(np.float32)


    def _prepare_weight(self, w, x):
        """Validate per-pixel loss weights."""

        if w is None:
            return None

        w = np.asarray(w, dtype=np.float32)

        if w.shape != x.shape[:3]:
            raise ValueError(
                f"w_train has shape {w.shape}; expected {x.shape[:3]}."
            )

        if not np.isfinite(w).all():
            raise ValueError(
                "Weights contain NaN or infinite values."
            )

        if np.any(w < 0):
            raise ValueError(
                "Weights cannot be negative."
            )

        return w