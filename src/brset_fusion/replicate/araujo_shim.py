"""Runs the vendored upstream script (third_party/sbac-pad2025/diabetic_retinopathy.py) without editing it.

    python araujo_shim.py [--stop-epoch N] <path to diabetic_retinopathy.py> <upstream arguments ...>

The upstream file stays byte-identical to commit 8597843. Everything this process changes before handing over to
it is listed here and copied into the replication report (araujo.SHIM_PATCHES):

1. `layer.trainable = value` always runs the Keras setter (TF 2.13 behaviour). Upstream freezes every layer of the
   base network, then sets `trainable = True` on every layer of the outer model. With Keras 2 (TF 2.13) that last
   step reaches the nested base network and unfreezes all of it. With Keras 3 on TensorFlow the assignment is
   dropped when the attribute already holds that value (the base network itself is still `True`; only its
   sub-layers were frozen), so the base stays frozen and only the 1,025 weights of the Dense layer are trained.
   Measured on TF 2.21 / Keras 3.15.1: 1,025 trainable weights without this patch, 3,208,001 with it. Upstream's
   own training logs reach a training AUC of 1.000, which a frozen base cannot do.
   A check at compile() stops the run if any layer is still frozen.
2. Only the requested --model is built. Upstream's create_model() builds all 38 keras.applications networks
   (and downloads the ImageNet weights of each, several GB) before picking one from the dict. Here the other 37
   constructors return None. The selected network is built by the unchanged upstream call.
3. --stop-epoch N (replicate.stop_epoch) ends training after N epochs: a callback appended to upstream's fit()
   sets model.stop_training once the N-th epoch (Keras `epoch` N-1) is over, after upstream's own callbacks have
   logged it. The upstream arguments are untouched, so --epochs keeps its value and the learning-rate schedule
   (decay = lr/epochs) is the one of the full-length run. What upstream does after fit() (save, sklearn AUC,
   evaluate) then describes the model after epoch N.
4. ARAUJO_SHIM_RANDOM_INIT=1 (tests only; araujo.py sets it only when replicate.pretrained is false) builds the
   selected network with weights=None, so the synthetic smoke test downloads nothing. Never part of a replication.

Launched by file path, so it must not import brset_fusion.
"""
import os
import runpy
import sys

RANDOM_INIT_ENV = "ARAUJO_SHIM_RANDOM_INIT"


def stop_after_epoch(tf, n: int):
    """Patch 3: every Model.fit() from here on stops when n epochs are done."""

    class StopAfterEpoch(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):  # epoch counts from 0: epoch n-1 is the n-th epoch
            if epoch + 1 >= n:
                self.model.stop_training = True
                print(f"SHIM: stopped after epoch {epoch + 1} (--stop-epoch {n})", flush=True)

    plain_fit = tf.keras.Model.fit

    def fit(self, *a, **k):
        k["callbacks"] = [*(k.get("callbacks") or []), StopAfterEpoch()]  # last: the epoch is logged before it stops
        return plain_fit(self, *a, **k)

    tf.keras.Model.fit = fit


def main():
    argv, stop_epoch = sys.argv[1:], None
    if argv[0] == "--stop-epoch":
        stop_epoch, argv = int(argv[1]), argv[2:]
        if stop_epoch < 1:
            raise SystemExit("--stop-epoch must be at least 1")
    script, args = argv[0], argv[1:]
    selected = args[args.index("--model") + 1] if "--model" in args else "InceptionV3"  # upstream default
    import tensorflow as tf
    from tensorflow.keras import applications  # the module object the upstream script imports

    Layer, Model = tf.keras.layers.Layer, tf.keras.Model
    plain_setattr = Layer.__setattr__

    def setattr_trainable(self, name, value):  # patch 1
        if name == "trainable":
            return type(self).trainable.fset(self, value)
        return plain_setattr(self, name, value)

    Layer.__setattr__ = setattr_trainable
    plain_compile = Model.compile

    def compile_checked(self, *a, **k):
        frozen = [layer.name for layer in self._flatten_layers() if not layer.trainable]
        n = sum(int(tf.size(w)) for w in self.trainable_weights)
        print(f"SHIM: {n} trainable weights, {len(frozen)} frozen layers", flush=True)
        if frozen:
            raise SystemExit(f"SHIM: {len(frozen)} layers are frozen at compile(), e.g. {frozen[:3]}. Upstream (TF 2.13) "
                             "trains every layer; this Keras version handles `layer.trainable = True` differently.")
        return plain_compile(self, *a, **k)

    Model.compile = compile_checked
    if stop_epoch is not None:
        stop_after_epoch(tf, stop_epoch)

    if not callable(getattr(applications, selected, None)):
        raise SystemExit(f"--model {selected!r} is not a keras.applications network")
    for name in dir(applications):
        if name[0].isupper() and name != selected and callable(getattr(applications, name)):
            setattr(applications, name, lambda *a, **k: None)  # patch 2
    if os.environ.get(RANDOM_INIT_ENV) == "1":  # patch 4
        build = getattr(applications, selected)
        setattr(applications, selected, lambda *a, **k: build(*a, **{**k, "weights": None}))
        print(f"SHIM: {RANDOM_INIT_ENV}=1, {selected} starts from random weights. NOT a replication run.", flush=True)
    sys.argv = [script, *args]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
