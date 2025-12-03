from keras.preprocessing.image import img_to_array, load_img
import numpy as np
import glob
import os

import pandas as pd

import csv


class dataProcess(object):
    def __init__(self, out_rows, out_cols, npy_path="./npydata"):
        self.out_rows = out_rows
        self.out_cols = out_cols
        self.npy_path = npy_path

    def label2class(self, label, num_classes): # Added num_classes
        # Corrected indexing for scalar value from img_to_array
        x = np.zeros([self.out_rows, self.out_cols, num_classes])
        for i in range(self.out_rows):
            for j in range(self.out_cols):
                # Ensure the label is within bounds, if not, skip or handle (e.g., assign to background)
                label_val = int(label[i][j][0]) # Corrected access for (H,W,1) array
                if 0 <= label_val < num_classes:
                    x[i, j, label_val] = 1
                else:
                    # Optionally handle out-of-bound labels, e.g., print a warning or assign to background (0)
                    # print(f"Warning: Label value {label_val} at ({i},{j}) out of bounds for num_classes {num_classes} in image")
                    pass # If we expect valid labels only, no action needed
        return x

    def create_train_data(self):
        df = pd.read_csv('data_2020.csv')
        num_data = len(df)
        print(f"Found {num_data} entries in data_2020.csv")

        mask_paths = df['mask_path'].tolist()

        # Step 1: Determine maximum label value from all masks
        max_label_value = 0
        for mask_p in mask_paths:
            try:
                temp_label_img = load_img(mask_p, color_mode='grayscale')
                temp_label_array = img_to_array(temp_label_img)
                if temp_label_array.size > 0: # Check if array is not empty
                    max_label_value = max(max_label_value, np.max(temp_label_array))
            except Exception as e:
                print(f"Error determining max label for {mask_p}: {e}")

        # The number of classes will be max_label_value + 1 (to account for 0-indexing)
        # Ensure it's at least 1 if no labels found (e.g., all 0s for background)
        num_classes = int(max_label_value) + 1 if max_label_value >= 0 else 1
        print(f"Detected {num_classes} classes (max label value: {int(max_label_value)})")


        imgdatas = np.ndarray((num_data, self.out_rows, self.out_cols, 1), dtype=np.uint8)
        imglabels = np.ndarray((num_data, self.out_rows, self.out_cols, num_classes), dtype=np.uint8) # Dynamic num_classes

        with open('data_2020.csv') as csvfile:
            readCSV = csv.reader(csvfile, delimiter=',')
            next(readCSV) # Skip header

            i = 0
            for row in readCSV:
                try:
                    img = load_img(row[0], color_mode='grayscale', target_size=[self.out_rows, self.out_cols])
                    label_img = load_img(row[1], color_mode='grayscale', target_size=[self.out_rows, self.out_cols])
                    img = img_to_array(img)
                    label = self.label2class(img_to_array(label_img), num_classes) # Pass num_classes
                    imgdatas[i] = img
                    imglabels[i] = label
                    if i % 100 == 0:
                        print('Done: {0}/{1} images'.format(i, num_data))
                    i += 1
                except Exception as e:
                    print(f"Error processing row {i} (image: {row[0]}, mask: {row[1]}): {e}")

        print('loading done')
        if not os.path.exists(self.npy_path):
            os.makedirs(self.npy_path)

        np.save(self.npy_path + '/lumbar_train.npy', imgdatas)
        np.save(self.npy_path + '/lumbar_mask_train.npy', imglabels)
        print('Saving to .npy files done.')


    def load_train_data(self):
        print('load train images...')
        imgs_train = np.load(self.npy_path + "/lumbar_train.npy")
        imgs_mask_train = np.load(self.npy_path + "/lumbar_mask_train.npy")
        imgs_train = imgs_train.astype('float32')
        imgs_mask_train = imgs_mask_train.astype('float32')
        imgs_train /= 255
        imgs_mask_train /= 255
        return imgs_train, imgs_mask_train

if __name__ == "__main__":
    mydata = dataProcess(512,512)
    mydata.create_train_data()