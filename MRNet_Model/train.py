
import tensorflow as tf
from tensorflow.python.client import device_lib
device_lib.list_local_devices()
tf.config.list_physical_devices('GPU')
print (device_lib.list_local_devices())

from tensorflow.compat.v1 import ConfigProto
from tensorflow.compat.v1 import InteractiveSession

config = ConfigProto()
config.gpu_options.per_process_gpu_memory_fraction = 1
config.gpu_options.allow_growth = True
# session = InteractiveSession(config=config) # Commented out to fix "Interactive session already active" error

from tensorflow.keras.models import*
from tensorflow.keras.layers import*
from tensorflow.keras.optimizers import*
from tensorflow.keras.callbacks import ModelCheckpoint

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.applications import *
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras import backend as K
# import keras_radam # Removed as it's not used and caused a ModuleNotFoundError
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import csv
import numpy as ny
import pandas
from sklearn import preprocessing
import joblib

import tensorflow.python.keras.engine
import sys
import os
# The dataProcess class is defined in a previous cell and is globally available.
# Removed: from process_data import*

# Removed: sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Removed: from Shared_Components.model.custom_layers import Conv2dUnit, Conv3x3

# Define activation method
activation_method = 'relu'

# Simplified custom layers to avoid external dependencies and __file__ issue
class Conv2dUnit:
    def __init__(self, filters, kernel_size, strides=1, padding='valid', use_bias=False, bn=0, act=None):
        self.conv = Conv2D(filters, kernel_size, strides=strides, padding=padding, use_bias=use_bias, kernel_initializer='he_normal')
        self.bn = BatchNormalization() if bn else None
        self.act = Activation(act) if act else None

    def __call__(self, inputs):
        x = self.conv(inputs)
        if self.bn:
            x = self.bn(x)
        if self.act:
            x = self.act(x)
        return x

class Conv3x3:
    def __init__(self, filters, stride, use_dcn=False):
        # Ignoring use_dcn for simplicity, as it requires specialized layers not easily available
        self.conv = Conv2D(filters, 3, strides=stride, padding='same', use_bias=False, kernel_initializer='he_normal')
        self.bn = BatchNormalization()
        self.act = Activation(activation_method) # Assuming activation_method is defined

    def __call__(self, inputs):
        x = self.conv(inputs)
        x = self.bn(x)
        x = self.act(x)
        return x


from tensorflow.keras import applications
from tensorflow.keras.layers import Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.applications.inception_resnet_v2 import InceptionResNetV2

mm_scaler = preprocessing.MinMaxScaler()


class ConvBlock(object):

    def __init__(self, filters, use_dcn=False, stride=2):
        super(ConvBlock, self).__init__()
        filters1, filters2, filters3 = filters

        self.conv1 = Conv2dUnit(filters1, 1, strides=1, padding='valid', use_bias=False, bn=1, act= activation_method )
        self.conv2 = Conv3x3(filters2, stride, use_dcn)
        self.conv3 = Conv2dUnit(filters3, 1, strides=1, padding='valid', use_bias=False, bn=1, act=activation_method)

        self.conv4 = Conv2dUnit(filters3, 1, strides=stride, padding='valid', use_bias=False, bn=1, act=activation_method)
        self.act = ReLU()

    def __call__(self, input_tensor):
        x = self.conv1(input_tensor)
        x = self.conv2(x)
        x = self.conv3(x)
        shortcut = self.conv4(input_tensor)
        x = add([x, shortcut])
        x = self.act(x)
        return x

class IdentityBlock(object):
    def __init__(self, filters, use_dcn=False):
        super(IdentityBlock, self).__init__()
        filters1, filters2, filters3 = filters

        self.conv1 = Conv2dUnit(filters1, 1, strides=1, padding='valid', use_bias=False, bn=1, act= activation_method )
        self.conv2 = Conv3x3(filters2, 1, use_dcn)
        self.conv3 = Conv2dUnit(filters3, 1, strides=1, padding='valid', use_bias=False, bn=1, act=activation_method)

        self.act = ReLU()

    def __call__(self, input_tensor):
        x = self.conv1(input_tensor)
        x = self.conv2(x)
        x = self.conv3(x)
        x = add([x, input_tensor])
        x = self.act(x)
        return x


def segmentation_branch(inputs, num_classes=1):

    conv1R = Conv2dUnit(64, 3, strides=1, padding='same', use_bias=False, bn=1, act= activation_method)(inputs)
    maxpool = MaxPooling2D(pool_size=2, strides=2, padding='same')(conv1R)
    print('maxpool', maxpool)


    stage2_0 = ConvBlock([64, 64, 256], stride=1)(maxpool)
    stage2_1 = IdentityBlock([64, 64, 256])(stage2_0)
    stage2_2 = IdentityBlock([64, 64, 256])(stage2_1)
    print('stage2_2', stage2_2)

    stage3_0 = ConvBlock([128, 128, 512], use_dcn=False)(stage2_2)
    stage3_1 = IdentityBlock([128, 128, 512], use_dcn=False)(stage3_0)
    stage3_2 = IdentityBlock([128, 128, 512], use_dcn=False)(stage3_1)
    stage3_3 = IdentityBlock([128, 128, 512], use_dcn=False)(stage3_2)
    print('stage3_3', stage3_3)

    stage4_0 = ConvBlock([256, 256, 1024], use_dcn=False)(stage3_3)
    stage4_last_layer = IdentityBlock([256, 256, 1024], use_dcn=False)(stage4_0)
    print('stage4_last_layer', stage4_last_layer)

    # stage5
    stage5_0 = ConvBlock([512, 512, 2048], use_dcn=False)(stage4_last_layer)
    stage5_1 = IdentityBlock([512, 512, 2048], use_dcn=False)(stage5_0)
    stage5_2 = IdentityBlock([512, 512, 2048], use_dcn=False)(stage5_1)
    print('stage5_2', stage5_2)


    conv6 = Conv2D(512, 3, activation=activation_method, padding='same', kernel_initializer='he_normal')(stage5_2)
    conv6 = Conv2D(512, 3, activation=activation_method, padding='same', kernel_initializer='he_normal')(conv6)
    up7 = Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same') (conv6)
    merge7 = concatenate([stage4_last_layer, up7], axis=3)


    conv7 = Conv2D(256, 3, activation=activation_method, padding='same', kernel_initializer='he_normal')(merge7)
    conv7 = Conv2D(256, 3, activation=activation_method, padding='same', kernel_initializer='he_normal')(conv7)
    up8 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same') (conv7)
    print('up8', up8)
    merge8 = concatenate([stage3_3, up8], axis=3)


    conv8 = Conv2D(128, 3, activation=activation_method, padding='same', kernel_initializer='he_normal')(merge8)
    conv8 = Conv2D(128, 3, activation=activation_method, padding='same', kernel_initializer='he_normal')(conv8)
    up9 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same') (conv8)
    print('up9', up9)
    merge9 = concatenate([stage2_2, up9], axis=3)


    conv8l = Conv2D(64, 3, activation=activation_method, padding='same', kernel_initializer='he_normal')(merge9)
    conv8l = Conv2D(64, 3, activation=activation_method, padding='same', kernel_initializer='he_normal')(conv8l)
    up9l = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same') (conv8l)
    print('up9l', up9l)

    conv10 = Conv2D(32, 3, activation=activation_method, padding='same', kernel_initializer='he_normal')(up9l)
    conv11 = Conv2D(32, 3, activation=activation_method, padding='same', kernel_initializer='he_normal')(conv10)
    out_SSB = Conv2D(num_classes, 1, activation='softmax', name="seg_output")(conv11)

    return out_SSB


def inspected_values_branch(in_layer):

     conv1 = Conv2D(32,3, activation= activation_method, padding='same', kernel_initializer='he_normal')(in_layer)
     pool1M = MaxPooling2D(pool_size=(5, 5),strides= 4)(conv1)

     conv2 = Conv2D(128,3, activation= activation_method, padding='same', kernel_initializer='he_normal')(pool1M)
     pool12M = MaxPooling2D(pool_size=(5, 5),strides= 4)(conv2)

     LayerF = Flatten()(pool12M)
     D1 = Dense(1024)(LayerF)
     D1 = Activation('sigmoid')(D1)

     D2 = Dense(1024)(D1)
     D2 = Activation('sigmoid')(D2)
     Do = Dense(18)(D2)
     out_IVB = Activation('sigmoid', name="number_output")(Do)
     return out_IVB



class myMRNet(object):
    def __init__(self, img_rows=512, img_cols=512):
        self.img_rows = img_rows
        self.img_cols = img_cols

    def load_data(self):
        mydata = dataProcess(self.img_rows, self.img_cols)
        imgs_train, imgs_mask_train = mydata.load_train_data()

        # Read CSV using pandas for robust numeric column extraction
        df = pandas.read_csv('data_2020.csv')

        # Drop path columns as they are not needed for model output
        cols_to_drop = [c for c in ['image_path', 'mask_path'] if c in df.columns]
        df_numeric = df.drop(columns=cols_to_drop)

        # Select only numerical columns (this automatically drops 'Kyphosis_Lordosis' string columns)
        Y_raw = df_numeric.select_dtypes(include=[np.number]).values

        # Handle mismatch between Y_raw columns and model's expected 18 outputs
        expected_output_dim = 18
        if Y_raw.shape[1] > expected_output_dim:
            print(f"Warning: Truncating Y from {Y_raw.shape[1]} to {expected_output_dim} columns to match model output.")
            Y = Y_raw[:, :expected_output_dim]
        elif Y_raw.shape[1] < expected_output_dim:
            print(f"Warning: Padding Y from {Y_raw.shape[1]} to {expected_output_dim} columns with zeros to match model output.")
            padding = np.zeros((Y_raw.shape[0], expected_output_dim - Y_raw.shape[1]))
            Y = np.hstack((Y_raw, padding))
        else:
            Y = Y_raw # No change needed if already 18 columns

        # Verify Y's shape before scaling
        if Y.shape[1] != expected_output_dim:
            raise ValueError(f"After processing, Y has {Y.shape[1]} columns, but model expects {expected_output_dim}.")

        # Handle NaNs in Y (e.g. from missing CSV values)
        if np.isnan(Y).any():
            print("Warning: NaNs found in Y data. Filling with 0.")
            Y = np.nan_to_num(Y)

        Y_train = mm_scaler.fit_transform(Y)
        joblib.dump(mm_scaler, 'scaler2.gz')
        return imgs_train, imgs_mask_train, Y_train



    def get_MRNet(self, num_classes=1):

        inputs = Input((self.img_rows, self.img_cols, 1))
        out_SSB = segmentation_branch(inputs, num_classes) # Pass num_classes
        out_IVB = inspected_values_branch(out_SSB)
        model = Model(inputs= inputs, outputs= [out_IVB, out_SSB])


        losses = { "number_output": "mse", "seg_output": "categorical_crossentropy"} # Changed to categorical_crossentropy
        lossWeights = {"number_output": 0.1, "seg_output": 0.9}

        opt = tf.keras.optimizers.Adam(learning_rate=1e-4)
        metrics = {"number_output": "mae", "seg_output": "accuracy"}
        model.compile(optimizer=opt, loss=losses, loss_weights=lossWeights, metrics=metrics)

        #model.summary()
        #plot_model(model, to_file='model_plot.pdf', show_shapes=True, show_layer_names=True)
        return model

    def train(self):
        print("loading data")
        imgs_train, imgs_mask_train, Y_train = self.load_data()
        print("loading data done")
        
        # Determine number of classes from mask data
        # imgs_mask_train shape is (N, 512, 512, C)
        num_classes = imgs_mask_train.shape[-1]
        print(f"Detected {num_classes} classes in mask data.")
        
        model = self.get_MRNet(num_classes=num_classes)
        print("got MRNet")
        print("number layer myMRNet")
        print(len(model.layers))



        model_checkpoint = ModelCheckpoint('MRNET1000_V4.keras', monitor= 'val_loss', verbose=1, mode= 'auto', save_best_only= False)
        print('Fitting model...')
        results = model.fit(imgs_train, {"number_output": Y_train, "seg_output": imgs_mask_train}, validation_split=0.1, shuffle=True, callbacks=[model_checkpoint], epochs=1, batch_size= 1, verbose=1)

        # Safely access history keys by checking if they exist
        acc_seg_output = results.history.get('seg_output_accuracy', [])
        val_seg_output = results.history.get('val_seg_output_accuracy', [])
        acc_number_output = results.history.get('number_output_accuracy', [])
        val_number_output = results.history.get('val_number_output_accuracy', [])

        loss = results.history.get('loss', [])
        val_loss = results.history.get('val_loss', [])
        loss_seg_output = results.history.get('seg_output_loss', [])
        val_seg_output_loss = results.history.get('val_seg_output_loss', [])
        loss_number_output = results.history.get('number_output_loss', [])
        val_number_output_loss = results.history.get('val_number_output_loss', [])

        epochs = range(len(acc_seg_output)) if acc_seg_output else range(1) # Handle empty history for 1 epoch

        # Plotting code - will only execute if there is data for plotting
        if acc_seg_output:
            plt.figure(figsize=(7,5))
            plt.plot(epochs, acc_seg_output, 'b', label='Training acc_seg_output')
            plt.plot(epochs, val_seg_output, 'r', label='Validation acc_seg_output')
            plt.title('Training and validation accuracy seg_output')
            plt.xlabel("Epochs")
            plt.ylabel("acc")
            plt.legend()
            plt.savefig('train_acc_seg_output.pdf')

        if acc_number_output:
            plt.figure(figsize=(7,5))
            plt.plot(epochs, acc_number_output, 'b', label='Training acc_number_output')
            plt.plot(epochs, val_number_output, 'r', label='Validation acc_number_output')
            plt.title('Training and validation accuracy number_output')
            plt.xlabel("Epochs")
            plt.ylabel("acc")
            plt.legend()
            plt.savefig('train_acc_number_output.pdf')

        if loss:
            plt.figure(figsize=(7,5))
            plt.plot(epochs, loss, 'b', label='Training loss')
            plt.plot(epochs, val_loss, 'r', label='Validation loss')
            plt.title('Training and validation loss')
            plt.xlabel("Epochs")
            plt.ylabel("log_loss")
            plt.legend()
            plt.savefig('train_loss.pdf')

        if loss_seg_output:
            plt.figure(figsize=(7,5))
            plt.plot(epochs, loss_seg_output, 'b', label='Training loss')
            plt.plot(epochs, val_seg_output_loss, 'r', label='Validation loss')
            plt.title('Training and validation loss')
            plt.xlabel("Epochs")
            plt.ylabel("log_loss")
            plt.legend()
            plt.savefig('train_loss_seg.pdf')

        if loss_number_output:
            plt.figure(figsize=(7,5))
            plt.plot(epochs, loss_number_output, 'b', label='Training loss')
            plt.plot(epochs, val_number_output_loss, 'r', label='Validation loss')
            plt.title('Training and validation loss')
            plt.xlabel("Epochs")
            plt.ylabel("log_loss")
            plt.legend()
            plt.savefig('train_loss_number.pdf')


if __name__ == '__main__':

    myMRNet = myMRNet()
    model = myMRNet.get_MRNet()
    myMRNet.train()