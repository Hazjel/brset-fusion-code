# -*- coding: utf-8 -*-
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
"""
0 = all messages are logged (default behavior)
1 = INFO messages are not printed
2 = INFO and WARNING messages are not printed
3 = INFO, WARNING, and ERROR messages are not printed
"""
import pandas as pd, numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
import matplotlib.pyplot as plt
import re
from shutil import rmtree
from os import makedirs, rename, listdir
from os.path import join, exists, isfile
import time
import argparse
from tensorflow.keras import applications
from keras.callbacks import Callback
from sklearn.metrics import roc_curve
from sklearn.metrics import auc
import csv


def parse_args():
    parser = argparse.ArgumentParser(description='This script is used for training the hcpa model using dataset from tfrecord files. See more: python3 dr_hcpa_v2_2024.py -h')
    parser.add_argument('--tfrec_dir', type=str, default='./data/all', help='Directory containing TFRecord files')
    parser.add_argument('--activation',type=str, default='sigmoid', help='Activation function')
    parser.add_argument('--dataset', type=str, default='all', help='Name of the dataset')
    parser.add_argument('--results', type=str, default='./results/all', help='Directory to save results')
    parser.add_argument('--exec', type=int, default=0, help='Execution number')
    parser.add_argument('--img_sizes', type=int, default=299, help='Image sizes')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs')
    parser.add_argument('--num_classes', type=int, default=2, help='Number of classes')
    parser.add_argument('--lrate', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--num_thresholds', type=int, default=200, help='Number of thresholds')
    parser.add_argument('--wait_epochs', type=int, default=10, help='Number of epochs to wait')
    parser.add_argument('--show_files', type=bool, default=False, help='Show files')
    parser.add_argument('--verbose', type=int, default=1, help='Verbose level for training')
    parser.add_argument('--model', type=str, default='InceptionV3', help='Model for training')
    parser.add_argument('--optimizer', type=str, default='Adam', help='Optimizer for training')

    return parser.parse_args()

def create_activation(activation_name):
    activations = {
        'elu': tf.keras.activations.elu,
        'exponential': tf.keras.activations.exponential,
        'gelu': tf.keras.activations.gelu,
        'hard_sigmoid': tf.keras.activations.hard_sigmoid,
        'linear': tf.keras.activations.linear,
        'mish': tf.keras.activations.mish,
        'relu': tf.keras.activations.relu,
        'selu': tf.keras.activations.selu,
        'sigmoid': tf.keras.activations.sigmoid,
        'softmax': tf.keras.activations.softmax,
        'softplus': tf.keras.activations.softplus,
        'softsign': tf.keras.activations.softsign,
        'tanh': tf.keras.activations.tanh,
    }
    act = activations.get(activation_name)
    if act is None:
        raise ValueError(f"Activation '{activation_name}' is not supported. Available: {list(activations.keys())}")
    return act

def create_model(model_name, inp):
    models = {
        'ConvNeXtBase': applications.ConvNeXtBase(weights='imagenet', include_top=False, input_tensor=inp),
        'ConvNeXtLarge': applications.ConvNeXtLarge(weights='imagenet', include_top=False, input_tensor=inp),
        'ConvNeXtSmall': applications.ConvNeXtSmall(weights='imagenet', include_top=False, input_tensor=inp),
        'ConvNeXtTiny': applications.ConvNeXtTiny(weights='imagenet', include_top=False, input_tensor=inp),
        'ConvNeXtXLarge': applications.ConvNeXtXLarge(weights='imagenet', include_top=False, input_tensor=inp),
        'DenseNet121': applications.DenseNet121(weights='imagenet', include_top=False, input_tensor=inp),
        'DenseNet169': applications.DenseNet169(weights='imagenet', include_top=False, input_tensor=inp),
        'DenseNet201': applications.DenseNet201(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetB0': applications.EfficientNetB0(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetB1': applications.EfficientNetB1(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetB2': applications.EfficientNetB2(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetB3': applications.EfficientNetB3(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetB4': applications.EfficientNetB4(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetB5': applications.EfficientNetB5(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetB6': applications.EfficientNetB6(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetB7': applications.EfficientNetB7(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetV2B0': applications.EfficientNetV2B0(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetV2B1': applications.EfficientNetV2B1(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetV2B2': applications.EfficientNetV2B2(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetV2B3': applications.EfficientNetV2B3(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetV2S': applications.EfficientNetV2S(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetV2M': applications.EfficientNetV2M(weights='imagenet', include_top=False, input_tensor=inp),
        'EfficientNetV2L': applications.EfficientNetV2L(weights='imagenet', include_top=False, input_tensor=inp),
        'InceptionV3': applications.InceptionV3(weights='imagenet', include_top=False, input_tensor=inp),
        'InceptionResNetV2': applications.InceptionResNetV2(weights='imagenet', include_top=False, input_tensor=inp),
        'MobileNet': applications.MobileNet(weights='imagenet', include_top=False, input_tensor=inp),
        'MobileNetV2': applications.MobileNetV2(weights='imagenet', include_top=False, input_tensor=inp),
        'NASNetLarge': applications.NASNetLarge(weights='imagenet', include_top=False, input_tensor=inp),
        'NASNetMobile': applications.NASNetMobile(weights='imagenet', include_top=False, input_tensor=inp),
        'ResNet50': applications.ResNet50(weights='imagenet', include_top=False, input_tensor=inp),
        'ResNet50V2': applications.ResNet50V2(weights='imagenet', include_top=False, input_tensor=inp),
        'ResNet101': applications.ResNet101(weights='imagenet', include_top=False, input_tensor=inp),
        'ResNet101V2': applications.ResNet101V2(weights='imagenet', include_top=False, input_tensor=inp),
        'ResNet152': applications.ResNet152(weights='imagenet', include_top=False, input_tensor=inp),
        'ResNet152V2': applications.ResNet152V2(weights='imagenet', include_top=False, input_tensor=inp),
        'VGG16': applications.VGG16(weights='imagenet', include_top=False, input_tensor=inp),
        'VGG19': applications.VGG19(weights='imagenet', include_top=False, input_tensor=inp),
        'Xception': applications.Xception(weights='imagenet', include_top=False, input_tensor=inp)
    }
    model = models.get(model_name, None)
    if model is None:
        raise ValueError(f"Model '{model_name}' is not supported. Available: {list(models.keys())}")
    return model

def create_optimizer(optimizer_name, lrate):
    optimizers = {
        'Adam': tf.keras.optimizers.Adam(learning_rate=lrate, beta_1=0.9, beta_2=0.999, epsilon=0.1),
        'AdamW': tf.keras.optimizers.AdamW(learning_rate=lrate, beta_1=0.9, beta_2=0.999, epsilon=1e-07),
        'Adadelta': tf.keras.optimizers.Adadelta(learning_rate=lrate, rho=0.95, epsilon=1e-07),
        'Adagrad': tf.keras.optimizers.Adagrad(learning_rate=lrate, epsilon=1e-07),
        'Adamax': tf.keras.optimizers.Adamax(learning_rate=lrate, beta_1=0.9, beta_2=0.999, epsilon=1e-07),
        'Adafactor': tf.keras.optimizers.Adafactor(learning_rate=lrate, beta_2_decay=-0.8, epsilon_1=1e-30, epsilon_2=0.001),
        'Frtl': tf.keras.optimizers.Ftrl(learning_rate=lrate, learning_rate_power=-0.5, initial_accumulator_value=0.1),
        'Lion': tf.keras.optimizers.Lion(learning_rate=lrate, beta_1=0.9, beta_2=0.99),
        'Nadam': tf.keras.optimizers.Nadam(learning_rate=lrate, beta_1=0.9, beta_2=0.999, ema_momentum=0.99),
        'RMSprop': tf.keras.optimizers.RMSprop(learning_rate=lrate, rho=0.9, momentum=0.0, epsilon=1e-07),
        'SGD': tf.keras.optimizers.SGD(learning_rate=lrate, momentum=0.0)
    }
    optimizer = optimizers.get(optimizer_name, lrate)
    if optimizer is None:
        raise ValueError(f"Optimizer '{optimizer_name}' is not supported. Available: {list(optimizers.keys())}")
    return optimizer


class LogMetrics(Callback):
    def __init__(self):
        self.initial_timestamp = time.time()
        self.final_timestamp = 0
        self.timestamp = int(time.time() * 1000)

    def on_epoch_end(self, epoch, logs):
        current_time = time.time()
        logs["time_elapsed"] = current_time - self.initial_timestamp
        self.final_timestamp = int(current_time * 1000)
        self.initial_timestamp = current_time
        logs['initial_timestamp'] = self.timestamp
        logs["final_timestamp"] = self.final_timestamp
        self.timestamp = int(current_time * 1000)

def detect_hardware():
  os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
  try:
    tpu_resolver = tf.distribute.cluster_resolver.TPUClusterResolver() # TPU detection
    print('Running on TPU ', tpu_resolver.master())
  except ValueError:
    tpu_resolver = None
    gpus = tf.config.experimental.list_logical_devices("GPU")
  if tpu_resolver:
    tf.config.experimental_connect_to_cluster(tpu_resolver)
    tf.tpu.experimental.initialize_tpu_system(tpu_resolver)
    strategy = tf.distribute.TPUStrategy(tpu_resolver)
  elif len(gpus) > 1:
    strategy = tf.distribute.MirroredStrategy([gpu.name for gpu in gpus])
    print('Running on multiple GPUs ', [gpu.name for gpu in gpus])
  elif len(gpus) == 1:
    strategy = tf.distribute.get_strategy()
    print('Running on single GPU ', gpus[0].name)
  else:
    strategy = tf.distribute.get_strategy()
    print('Running on CPU')

  return strategy

def read_labeled_tfrecord(example, __return_only_label):
    LABELED_TFREC_FORMAT = {
        "imagem": tf.io.FixedLenFeature([], tf.string),
        'retinopatia' : tf.io.FixedLenFeature([], tf.int64)
    }
    example = tf.io.parse_single_example(example, LABELED_TFREC_FORMAT)

    image = decode_image(example['imagem'])
    label = tf.cast(example['retinopatia'], tf.int32)

    return image, label

def read_unlabeled_tfrecord(example):
    LABELED_TFREC_FORMAT = {
        "imagem": tf.io.FixedLenFeature([], tf.string),
    }
    example = tf.io.parse_single_example(example, LABELED_TFREC_FORMAT)
    image = decode_image(example['imagem'])

    return image

def decode_image(image_data):
    image = tf.image.decode_jpeg(image_data, channels=3)
    image = tf.cast(image, tf.float32)
    image = tf.reshape(image, [*IMAGE_SIZE, 3])
    return image

def count_data_items(filenames):
    n = [int(re.compile(r"-([0-9]*)\.").search(filename).group(1))
         for filename in filenames]
    return np.sum(n)

def load_dataset(filenames, labeled=True, ordered=False, return_only_label=False):
    ignore_order = tf.data.Options()
    if not ordered:
        ignore_order.experimental_deterministic = False

    dataset = tf.data.TFRecordDataset(filenames, num_parallel_reads=tf.data.experimental.AUTOTUNE)
    dataset = dataset.cache()
    dataset = dataset.with_options(ignore_order)
    dataset = dataset.map(lambda example: read_labeled_tfrecord(example, __return_only_label=return_only_label))
    return dataset

def get_training_dataset(filenames, _return_only_label=False):
    dataset = load_dataset(filenames, labeled=True, return_only_label=_return_only_label)
    dataset = dataset.shuffle(2048)
    dataset = dataset.batch(BATCH_SIZE*REPLICAS)
    dataset = dataset.prefetch(tf.data.experimental.AUTOTUNE)
    return dataset

def get_valid_dataset(filenames, _return_only_label=False):
    dataset = load_dataset(filenames, labeled=True, return_only_label=_return_only_label)
    dataset = dataset.shuffle(2048)
    dataset = dataset.batch(BATCH_SIZE*REPLICAS)
    dataset = dataset.prefetch(tf.data.experimental.AUTOTUNE)
    return dataset

def get_test_dataset(filenames):
    dataset = tf.data.TFRecordDataset(filenames, num_parallel_reads=tf.data.experimental.AUTOTUNE)
    dataset = dataset.cache()
    dataset = dataset.map(read_labeled_tfrecord)
    dataset = dataset.batch(BATCH_SIZE*REPLICAS)
    dataset = dataset.prefetch(tf.data.experimental.AUTOTUNE)
    return dataset

def lr_time_based_decay(epoch, lr):
    if epoch < wait_epochs:
        return lr
    else:
        return lr * 1 / (1 + decay * epoch)

def sensitivity(y_true, y_pred):
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    return true_positives / (possible_positives + K.epsilon())

def specificity(y_true, y_pred):
    true_negatives = K.sum(K.round(K.clip((1 - y_true) * (1 - y_pred), 0, 1)))
    possible_negatives = K.sum(K.round(K.clip(1 - y_true, 0, 1)))
    return true_negatives / (possible_negatives + K.epsilon())

def dataset_to_numpy_util(dataset, N):
    dataset = dataset.unbatch().batch(N)

    for images, labels in dataset:
        numpy_images = images.numpy()
        numpy_labels = labels.numpy()
        break;

    return numpy_images, numpy_labels

def generate_thresholds(num_thresholds, kepsilon=1e-7):
    thresholds = [
        (i + 1) * 1.0 / (num_thresholds -1) for i in range(num_thresholds -2)
    ]
    return [0.0] + thresholds + [1.0]

def build_model(thresholds, dim = 299):
    inp = tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3))

    activation_func = create_activation(activation_function)
    base = create_model(model_name, inp)
    x = base(inp)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(1, activation=activation_func)(x)

    model = tf.keras.Model(inputs = inp,outputs = x)
    for layer in base.layers:
        layer.trainable = False

    for layer in model.layers:
        layer.trainable = True

    model.summary()

    opt = create_optimizer(optimizer_name, lrate)
    loss = tf.keras.losses.BinaryCrossentropy()

    METRICS = [
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.AUC(name='AUC'),
        tf.keras.metrics.SensitivityAtSpecificity(0.95),
        tf.keras.metrics.SpecificityAtSensitivity(0.95),
        tf.keras.metrics.TruePositives(),
        tf.keras.metrics.TrueNegatives(),
        tf.keras.metrics.FalsePositives(),
        tf.keras.metrics.FalseNegatives()
    ]

    model.compile(optimizer = opt, loss = loss, metrics=METRICS)

    return model

if __name__ == "__main__":
    print(f"tensorflow version: {tf.__version__}")

    args = parse_args()
    TFREC_DIR = args.tfrec_dir
    dataset = args.dataset
    results = args.results
    exec = args.exec
    activation_function = args.activation
    IMG_SIZES = args.img_sizes
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    NUM_CLASSES = args.num_classes
    lrate = args.lrate
    num_thresholds = args.num_thresholds
    wait_epochs = args.wait_epochs

    IMAGE_SIZE = [IMG_SIZES, IMG_SIZES]
    decay = lrate / EPOCHS
    kepsilon = 1e-7
    SHOW_FILES = args.show_files
    VERBOSE = args.verbose
    model_name = args.model
    optimizer_name = args.optimizer

    strategy = detect_hardware()
    REPLICAS = strategy.num_replicas_in_sync

    print(f'REPLICAS: {REPLICAS}')

    thresholds = generate_thresholds(num_thresholds, kepsilon)

    histories = []

    num_total_train_files = len(tf.io.gfile.glob(TFREC_DIR + '/train*.tfrec'))
    num_total_valid_files = len(tf.io.gfile.glob(TFREC_DIR + '/test*.tfrec'))

    print('#### Image Size %i, batch_size %i'%
        (IMG_SIZES, BATCH_SIZE*REPLICAS))
    print('#### Epochs: %i' %(EPOCHS))
    print(tf.config.threading.get_inter_op_parallelism_threads())
    print(tf.config.threading.get_intra_op_parallelism_threads())

    TRAINING_FILENAMES = tf.io.gfile.glob(TFREC_DIR + '/train*.tfrec')
    VALID_FILENAMES = tf.io.gfile.glob(TFREC_DIR + '/test*.tfrec')
    print('Train TFRecord files', len(TRAINING_FILENAMES))
    print('Train TFRecord files', len(VALID_FILENAMES))

    if SHOW_FILES:
        print('Number of training images', count_data_items(TRAINING_FILENAMES))
        print('Number of validation images', count_data_items(VALID_FILENAMES))

    K.clear_session()

    print('#### ' + model_name  + ' in execution number ', exec)
    with strategy.scope():
        model = build_model(thresholds, IMG_SIZES)

    sv = tf.keras.callbacks.ModelCheckpoint(results +'/'+
        model_name + '-%i.weights.h5' %exec, monitor='val_loss', verbose=0, save_best_only=True,
        save_weights_only=True, mode='auto', save_freq='epoch')
    csv_logger = tf.keras.callbacks.CSVLogger(results +'/'+ model_name + '-%i.csv'%exec)
    lr = tf.keras.callbacks.LearningRateScheduler(lr_time_based_decay)

    tStart = time.time()
    history = model.fit(
        get_training_dataset(TRAINING_FILENAMES),
        epochs=EPOCHS,
        callbacks = [sv, lr, LogMetrics(), csv_logger],
        validation_data = get_training_dataset(VALID_FILENAMES),
        verbose=VERBOSE,
    )
    tElapsed = round(time.time() - tStart, 1)

    histories.append(history)

    print(' ')
    print('Time (sec) elapsed: ', tElapsed)
    print('...')

    model.save(results +'/'+ dataset + '-%i.keras' %exec)

    imagem, label = dataset_to_numpy_util(get_valid_dataset(VALID_FILENAMES), 2000)

    probabilities = model.predict(imagem, steps=1)

    fpr_keras, tpr_keras, thresholds_keras = roc_curve(label, probabilities)
    auc_keras = auc(fpr_keras, tpr_keras)
    test_y_pred = tf.argmax(probabilities, axis=1)

    df = pd.DataFrame(thresholds_keras, columns=['thresholds'])
    df.insert(1, 'tpr', tpr_keras)
    df.insert(2, 'fpr', fpr_keras)
    df.insert(3, 'sens', tpr_keras)
    df['spec'] = 1-df['fpr']
    df.to_csv(results +'/'+ dataset + '-%i-thresholds.csv'%exec, encoding='utf-8', index=False)

    plt.figure(1)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.plot(fpr_keras, tpr_keras, label='AUC = {:.4f}'.format(auc_keras))
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.title('ROC curve')
    plt.legend(loc='best')
    plt.savefig(results +'/'+ dataset + '-%i.pdf' %exec, format="pdf", bbox_inches="tight")
    plt.close()

    train_final_stats = model.evaluate(get_valid_dataset(TRAINING_FILENAMES), verbose=VERBOSE)
    valid_final_stats = model.evaluate(get_valid_dataset(VALID_FILENAMES), verbose=VERBOSE)

    print(f"Train final stats: {train_final_stats}")
    print(f"Valid final stats: {valid_final_stats}")
    print(f"{dataset},{exec},{valid_final_stats[1]},{valid_final_stats[2]},{auc_keras},{tElapsed}")
