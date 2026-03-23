import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, losses
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Model

from os import listdir
from os.path import isfile, join
import numpy
import cv2
import random


mypath = 'frames/'

onlyFiles = [f for f in listdir(mypath) if isfile(join(mypath, f))]

images = numpy.empty(len(onlyFiles), dtype=object)
images_g = numpy.empty(len(onlyFiles), dtype=object)
im_rez = numpy.empty(len(onlyFiles), dtype=object)

for n in range(0, len(onlyFiles)):
    images[n] = cv2.imread(join(mypath, onlyFiles[n]))
    im_rez[n] = cv2.resize(images[n], (128, 128))
    images_g[n] = cv2.cvtColor(im_rez[n], cv2.COLOR_BGR2GRAY)

x = range(0, len(images)-1, 5)
y = list()
for n in x:
    y.append(n)

x_train = numpy.empty((len(images)-len(y), images_g[0].shape[0], images_g[0].shape[1]))
x_test = numpy.empty((len(y), images_g[0].shape[0], images_g[0].shape[1]))
i = 0
j = 0

for n in range(0, len(images)):
    if n not in y:
        x_train[i, :, :] = images_g[n] / 255.
        i = i+1
    else:
        x_test[j, :, :] = images_g[n] / 255.
        j = j+1

cv2.imshow('Sample Input', x_train[0])
cv2.waitKey(0)
cv2.destroyAllWindows()

print(x_train.shape)
print(x_test.shape)

latent_dim = 16384


class Autoencoder(Model):
  def __init__(self, latent_dim):
    super(Autoencoder, self).__init__()
    self.latent_dim = latent_dim
    self.encoder = tf.keras.Sequential([
      layers.Flatten(),
      layers.Dense(latent_dim, activation='relu'),
    ])
    self.decoder = tf.keras.Sequential([
      layers.Dense(16384, activation='sigmoid'),
      layers.Reshape((128, 128))
    ])

  def call(self, x):
    encoded = self.encoder(x)
    decoded = self.decoder(encoded)
    return decoded


autoencoder = Autoencoder(latent_dim)

autoencoder.compile(optimizer='adam', loss=losses.MeanSquaredError())

autoencoder.fit(x_train, x_train,
                epochs=10,
                shuffle=True,
                validation_data=(x_test, x_test))

encoded_imgs = autoencoder.encoder(x_test).numpy()
decoded_imgs = autoencoder.decoder(encoded_imgs).numpy()

n = 10
plt.figure(figsize=(20, 4))
for i in range(n):
  # display original
  ax = plt.subplot(2, n, i + 1)
  plt.imshow(x_test[i])
  plt.title("original")
  plt.gray()
  ax.get_xaxis().set_visible(False)
  ax.get_yaxis().set_visible(False)

  # display reconstruction
  ax = plt.subplot(2, n, i + 1 + n)
  plt.imshow(decoded_imgs[i])
  plt.title("reconstructed")
  plt.gray()
  ax.get_xaxis().set_visible(False)
  ax.get_yaxis().set_visible(False)
plt.show()