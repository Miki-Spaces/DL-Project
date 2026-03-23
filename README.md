# Deep Learning & Machine Learning  🚀

รวมผลงานและโปรเจกต์วิจัยด้านการเรียนรู้เชิงลึก (Deep Learning) และวิชันคอมพิวเตอร์ (Computer Vision) 

---

## 🥩 Highlight Project: Niku Meat Classification
ระบบจำแนกความสุกของเนื้อสัตว์โดยใช้เทคนิค **Transfer Learning** และการวิเคราะห์ภาพ (Image Analysis)
- **หมวดหมู่การจำแนก:** Overcooked, Undercooked, Well Cooked
- **เทคนิคที่ใช้:** PyTorch, Data Augmentation, Model Enhancement
- **โครงสร้าง:** มีการใช้ไฟล์ `.pth` สำหรับน้ำหนักโมเดลที่เทรนแล้ว และสคริปต์วิเคราะห์ผลลัพธ์ (`niku_analyzer.py`)

---

## 📂 รายละเอียดโปรเจกต์อื่นๆ (Project Directory)

### 🖼️ Image Classification & Processing
*   **[Autoencode](./Autoencode/):** การใช้ Autoencoder สำหรับการประมวลผลและสร้างรูปภาพใหม่
*   **[Cifar10](./Cifar10/):** โมเดล CNN สำหรับจำแนกรูปภาพพื้นฐาน 10 ประเภท
*   **[Flower](./Flower/):** การใช้ CNN จำแนกประเภทของดอกไม้
*   **[MNIST](./MNIST/):** ระบบจำแนกตัวเลขเขียนมือ 0-9 โดยใช้ FNN (Feed-forward Neural Network)

### 📈 Time Series & Forecasting
*   **[Stock](./Stock/):** การพยากรณ์ราคาหุ้นโดยใช้โมเดล RNN, LSTM, และ GRU (ดึงข้อมูลผ่าน `yfinance`)
*   **[Weather](./Weather/):** การทำนายข้อมูลสภาพอากาศโดยใช้ FNN จากชุดข้อมูล `weather_simple.csv`

---

## 🛠️ การติดตั้งและใช้งาน (Installation)

1.  **Clone Repository:**
    ```bash
    git clone https://github.com/Miki-Spaces/CPE-430_all_code.git
    cd CPE-430_all_code
    ```

2.  **Install Requirements:**
    โปรเจกต์นี้ต้องการไลบรารีหลักดังนี้:
    ```bash
    pip install torch torchvision numpy matplotlib pandas scikit-learn tensorflow keras yfinance
    ```

3.  **Data Notice:**
    เนื่องจากชุดข้อมูลรูปภาพ (เช่น ในโฟลเดอร์ `Niku`) มีขนาดใหญ่ จึงไม่ได้อัปโหลดขึ้น GitHub โดยตรง หากต้องการรันโมเดลกรุณาเตรียมข้อมูลรูปภาพในโฟลเดอร์ตามโครงสร้างที่กำหนดไว้ในแต่ละโปรเจกต์

---

## 📝 บันทึกเพิ่มเติม
- โมเดลส่วนใหญ่ถูกเก็บในรูปแบบไฟล์ `.pth` และ `.niku` สำหรับการวิเคราะห์ผลย้อนหลัง
- ชุดข้อมูล `weather_simple.csv` รวมอยู่ในโฟลเดอร์ Weather เรียบร้อยแล้ว

---
*จัดทำโดย: [Miki]*
