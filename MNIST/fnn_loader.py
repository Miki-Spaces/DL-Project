import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.metrics import SparseCategoricalAccuracy
import matplotlib.pyplot as plt
from sklearn import metrics

# Load a model
mdl = tf.keras.models.load_model('my_model')

# Load and prepare the MNIST dataset
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

test_actual = list()
test_predict = list()

# Prediction
for i in range(1000):
    test_im = np.reshape(x_test[i], (1, 28, 28))
    res = mdl.predict(test_im)
    res_label = np.argmax(res)
    test_actual.append(y_test[i])
    test_predict.append(res_label)

# Loop predict list (Precision)
# If predict5 == actual5 -> TP5+=1
# If predict5 -> all_predict_class5 += 1
# Finish Loop -> precision = TP5/all_predict_class5

# Loop predict list (Recall)
# If predict5 == actual5 -> TP5+=1
# If actual5 -> actual_class5 += 1
# Finish Loop -> recall = TP5/actual_class5

cnf_matrix = metrics.confusion_matrix(test_actual, test_predict)
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=cnf_matrix, display_labels=np.unique(test_actual))
cm_display.plot()
plt.show()
