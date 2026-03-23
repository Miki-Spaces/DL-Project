import tensorflow as tf
from tensorflow import keras
from keras import layers, models
import matplotlib.pyplot as plt

data_dir = "niku_exre/"  
batch_size = 32
img_size = (224, 224)  # ขนาดภาพที่ MobileNetV2 ถนัดที่สุด

print("กำลังโหลดข้อมูล Training...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

print("กำลังโหลดข้อมูล Validation...")
val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

# เพิ่มประสิทธิภาพการโหลดข้อมูลเข้า GPU
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ---------------------------------------------------------
# ขั้นตอนที่ 3: สร้าง Data Augmentation (เพิ่มความหลากหลายให้ภาพ)
# ---------------------------------------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
])

# ---------------------------------------------------------
# ขั้นตอนที่ 4: สร้างโมเดลด้วย Transfer Learning (MobileNetV2)
# ---------------------------------------------------------
# โหลด "เชฟมิชลิน" (ตัดหัวเดิมทิ้ง)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# ล็อคความรู้เดิมไว้ ไม่ให้พังตอนเราเทรนใหม่
base_model.trainable = False

# ประกอบร่างโมเดลของเรา
model = models.Sequential([
    data_augmentation,
    # ปรับสเกลสีจาก 0-255 ให้อยู่ในช่วง -1 ถึง 1 (สไตล์ที่ MobileNetV2 ชอบ)
    layers.Rescaling(1./127.5, offset=-1),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2), # ป้องกัน Overfitting
    layers.Dense(3, activation='softmax') # 3 คลาส: Overcooked, Well-Cooked, Undercooked
])

# ---------------------------------------------------------
# ขั้นตอนที่ 5: คอมไพล์และเริ่มการ Train
# ---------------------------------------------------------
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

epochs = 20 # Transfer Learning เทรนแค่ 10-15 รอบก็มักจะแม่นยำทะลุ 85% แล้วครับ

print("เริ่มการฝึกสอน (Training) โมเดล...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

# ---------------------------------------------------------
# ขั้นตอนที่ 6: สร้างกราฟแสดงผล (Accuracy & Loss)
# ---------------------------------------------------------
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(len(acc))

plt.figure(figsize=(12, 6))

# กราฟความแม่นยำ (Accuracy)
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy', color='blue')
plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='orange')
plt.legend(loc='lower right')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.grid(True, linestyle='--', alpha=0.6)

# กราฟความคลาดเคลื่อน (Loss)
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss', color='blue')
plt.plot(epochs_range, val_loss, label='Validation Loss', color='orange')
plt.legend(loc='upper right')
plt.title('Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()