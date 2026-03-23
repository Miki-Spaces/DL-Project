import pickle
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics

# โหลดข้อมูลจากไฟล์ .niku
file01 = open('./res/v1_5rm8cnn_control.niku', 'rb')
file02 = open('./res/v1_5rm8cnn_results.niku', 'rb')

test_control = pickle.load(file01)
test_results = pickle.load(file02)

file01.close()
file02.close()

# กำหนดชื่อคลาสตามที่ใช้ใน cnn_tester.ipynb
class_names = ['overcooked', 'undercooked', 'well_cooked']

# 1. แสดงรายงาน Precision, Recall, F1-Score รายคลาส และค่าเฉลี่ย
print("\n=== Classification Report ===")
report = metrics.classification_report(test_control, test_results, target_names=class_names)
print(report)

# 2. คำนวณค่าเฉพาะเพื่อดูแยกแบบตัวเลข (Optional)
precision = metrics.precision_score(test_control, test_results, average=None)
recall = metrics.recall_score(test_control, test_results, average=None)
f1 = metrics.f1_score(test_control, test_results, average=None)

print("Precision per class:", dict(zip(class_names, precision)))
print("Recall per class:   ", dict(zip(class_names, recall)))
print("F1-Score per class: ", dict(zip(class_names, f1)))

# 3. วาด Confusion Matrix
cnf_matrix = metrics.confusion_matrix(test_control, test_results)
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=cnf_matrix,
                                            display_labels=class_names)
cm_display.plot(cmap='Blues')
plt.title('Niku Classification Confusion Matrix')
plt.show()
