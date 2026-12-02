## INFORMASI PROYEK

**Judul Proyek**:
["Klasifikasi Kerusakan Jalan Berlubang & Prioritas Perbaikan Infrastruktur"]

**Identitas Kelompok:**

| Nama                           | NIM       | Program Studi                      |
| ------------------------------ | --------- | ---------------------------------- |
| Alvian Dwiky Putra Santoso     | 244311002 | Teknologi Rekayasa Perangkat Lunak |
| Muhammad Rosyid Ridlo Abdillah | 244311020 | Teknologi Rekayasa Perangkat Lunak |

**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.  
**Tahun Akademik:** Tahun 2024 / Semester 5  
**Link GitHub Repository:** https://github.com/alvn22/data-science
**Link Video Pembahasan:**  
**SDG yang Dipilih:**
| ID | Deskripsi |
| -- | --------- |
| SDG 9 | Industry, Innovation and Infrastructure |
| SDG 11 | Sustainable Cities and Communities |

**Target SDG yang Relevan:** [misal: Target 3.4 – mengurangi kematian dini akibat penyakit tidak menular]
| Target | Deskripsi |
| -- | --------- |
| 9.1 | Membangun infrastruktur yang berkelanjutan |
| 11.2 | Menyediakan akses terhadap sistem transportasi yang aman dan berkelanjutan dan meningkatkan keselamatan jalan raya |

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap                  | Singkatan | Inti Pertanyaan                                                               | Bagian Laporan        |
| ---------------------- | --------- | ----------------------------------------------------------------------------- | --------------------- |
| **Learning Problem**   | **L**     | Apa target, objective, dan datanya?                                           | Bab 2, 3, 4, 5        |
| **Model Design**       | **M**     | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization**       | **O**     | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi?  | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P**     | Seberapa baik prediksi model berdasarkan metrik evaluasi?                     | Bab 7                 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES

Pada proyek ini, mahasiswa diharapkan dapat:

1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW **[L]**

### 2.1 Latar Belakang

**Isi bagian ini dengan:**
Infrastruktur jalan raya adalah pusat konektivitas logistik, mobilitas masyarakat, dan pertumbuhan ekonomi sebuah negara. Permukaan jalan yang andal sangat penting untuk kelancaran arus barang dan jasa serta keselamatan pengguna jalan. Namun, kerusakan struktural perkerasan jalan, khususnya jalan berlubang, menjadi ancaman nyata. Ini sering menyebabkan kecelakaan lalu lintas, kematian, kerusakan komponen kendaraan, dan kerugian ekonomi makro karena kemacetan dan ketidakefektifan logistik. Tidak hanya kekurangan anggaran yang menyebabkan penanganan kerusakan jalan terlambat, tetapi juga kekurangan data kondisi jalan yang akurat, terkini, dan menyeluruh yang diperlukan untuk melakukan tindakan preventif dan kuratif yang cepat.

Tantangan utama pada domain pemantauan infrastruktur jalan selama ini berakar pada ketergantungan terhadap metode inspeksi konvensional. Cara tradisional biasanya mengandalkan penglihatan langsung oleh petugas di lapangan atau laporan yang dibuat secara mendadak oleh masyarakat, dan cara ini lebih bersifat merespons setelah terjadi. Metode ini memiliki kekurangan yang cukup besar karena membutuhkan biaya operasional yang sangat besar, memakan waktu yang lama, hanya bisa mencakup wilayah yang terbatas, serta mengandung bias yang tinggi dari pihak yang mengamati. Selain itu, di bidang analisis data dan sistem transportasi cerdas, pemerintah daerah seringkali mengalami kesulitan dalam menentukan prioritas perbaikan yang perlu dilakukan. Tanpa sistem penilaian yang obyektif yang mempertimbangkan tingkat parahnya lubang, jenis kerusakan, serta kerapatan volume lalu lintas, pengalokasian dana untuk perbaikan jalan sering kali tidak tepat sasaran dan tidak efektif dalam mengurangi risiko kecelakaan.

Perkembangan teknologi kecerdasan buatan, terutama computer vision yang menggunakan deep learning, memberikan peluang besar untuk mengotomatisasi proses mendeteksi kerusakan jalan secara cepat, terukur, dan dengan biaya yang lebih efisien. Penelitian sebelumnya menunjukkan bahwa model arsitektur jaringan saraf tiruan berbasis konvolusi (CNN) serta detektor objek terbaru mampu mengenali dan mengelompokkan jenis kerusakan jalan secara tepat dari gambar digital atau video yang bergerak (Maeda et al., 2018). Penggunaan model deteksi yang di kombinasikan dengan algoritma penentuan prioritas berdasarkan tingkat risiko memungkinkan pengecekan kondisi jalan dilakukan secara otomatis dan konsisten di area yang luas (Arya et al., 2021). Proyek "Klasifikasi Kerusakan Jalan Berlubang & Prioritas Perbaikan Infrastruktur" memberikan manfaat nyata bagi tiga pihak utama.Pertama, pengguna jalan merasa lebih aman dan nyaman saat berkendara.Kedua, pemerintah daerah dan dinas terkait mendapatkan sistem bantuan keputusan yang objektif, sehingga bisa mengalokasikan dana anggaran daerah (APBD) dengan lebih efisien.Ketiga, komunitas peneliti mendapatkan kontribusi ilmiah berupa peningkatan akurasi model visi komputer yang mampu bekerja dengan baik meskipun menghadapi variasi kondisi pencahayaan dan tekstur jalan di lokasi yang berbeda.

Urgensi penyelesaian masalah kerusakan jalan dan optimalisasi perbaikan infrastruktur ini berkorelasi langsung dengan agenda global Sustainable Development Goals (SDGs), terutama SDG 9 (Industry, Innovation, and Infrastructure) dan SDG 11 (Sustainable Cities and Communities). Melalui penerapan inovasi kecerdasan buatan dalam pemantauan fasilitas publik, proyek ini mendukung target SDG 9.1 dalam mengembangkan infrastruktur yang berkualitas, andal, tangguh, dan berkelanjutan. Di saat yang sama, terwujudnya sistem deteksi dini dan perbaikan terencana mendukung target SDG 11.2 untuk menyediakan akses ke sistem transportasi yang aman, terjangkau, dan dapat diakses oleh semua kalangan, sekaligus mengurangi dampak kerentanan permukiman perkotaan.

**referensi (berformat APA/IEEE):**

Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., Mraz, A., Kashiyama, T., & Sekimoto, Y. (2021). Deep learning-based road damage detection and classification for multiple countries. _Automation in Construction_, 132, 103935. https://doi.org/10.1016/j.autcon.2021.103935
<br>Maeda, H., Sekimoto, Y., Seto, T., Kashiyama, T., & Omata, H. (2018). Road damage detection and classification using deep neural networks with smartphone images. _Computer-Aided Civil and Infrastructure Engineering_, 33(12), 1127–1141. https://doi.org/10.1111/mice.12387

**[Jelaskan konteks dan latar belakang proyek]**

### 2.2 Keterkaitan dengan SDGs (WAJIB)

Ide proyek **berasal dari mahasiswa** dan harus selaras dengan **salah satu** dari 17 Sustainable Development Goals (daftar dan contoh inspirasi ada di Lampiran A).

| Komponen                 | Pertanyaan Panduan                                                             | Jawaban Anda |
| ------------------------ | ------------------------------------------------------------------------------ | ------------ |
| **SDG yang dipilih**     | Goal nomor berapa dan apa namanya?                                             | SDG 9 (Industry, Innovation and Infrastructure)<br> SDG 11 (Sustainable Cities and Communities)      |
| **Target SDG**           | Target (misal 3.4, 13.1) mana yang paling relevan?                             | Target 9.1 Membangun infrastruktur yang berkelanjutan <br> Target 11.2 Menyediakan akses terhadap sistem transportasi yang aman dan berkelanjutan dan meningkatkan keselamatan jalan raya      |
| **Masalah nyata**        | Masalah konkret apa yang diangkat? Siapa yang terdampak?                       | **Masalah konkret**: Kerusakan perkerasan jalan berupa lubang (potholes) yang lambat terdeteksi dan tidak tertangani tepat waktu akibat metode survei manual konvensional yang memakan waktu, biaya tinggi, serta bersifat subjektif. Keterbatasan anggaran pemeliharaan sering kali diperparah oleh ketiadaan sistem penentuan prioritas berbasis data kuantitatif.<br>**Pihak terdampak**: Pengguna jalan yang menghadapi risiko tinggi kecelakaan fatal, cidera fisik, dan kerugian finansial akibat kerusakan kendaraan.      |
| **Peran ML**             | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu?                   | **Mengapa cocok**: Deteksi visual kerusakan jalan melibatkan variasi pola tekstur aspal, ukuran lubang, dan pencahayaan yang kompleks, sehingga pendekatan *Computer Vision* & *Machine Learning* jauh lebih adaptif dibanding aturan *rule-based* manual.<br>**Keputusan yang dibantu**: Automasi klasifikasi tingkat keparahan lubang (*Low, Medium, Critical*) dan penentuan skor prioritas perbaikan jalan secara objektif.      |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG (langsung/tidak langsung)? | **Kontribusi Langsung**: Meningkatkan efisiensi pemantauan infrastruktur jalan dengan mempercepat waktu identifikasi titik rawan rusak, sehingga jadwal pemeliharaan preventif dan korektif dapat dilakukan lebih dini sebelum kerusakan meluas.<br>**Kontribusi Tidak Langsung**: Menurunkan angka kecelakaan lalu lintas akibat jalan berlubang, memperlancar konektivitas transportasi logistik lokal, dan mengoptimalkan efisiensi penyerapan anggaran perbaikan infrastruktur publik.      |
| **Pertimbangan etika**   | Risiko bias, privasi, atau dampak salah prediksi?                              | 1. **Risiko Bias Data**: Model berpotensi kurang akurat mendeteksi lubang yang tergenang air hujan, tertutup bayangan pohon tebal, atau diambil pada malam hari jika variasi data latih tidak seimbang. Mitigasi: augmentasi data pada aspek pencahayaan, kontras, dan penambahan noise.<br>2. **Privasi Publik**: Rekaman citra jalan berpotensi memuat informasi sensitif seperti wajah pengendara/pejalan kaki dan plat nomor kendaraan. Mitigasi: memastikan dataset bersumber dari data terbuka (open license) dan menerapkan teknik masking/blurring otomatis pada area privasi sebelum citra diproses/dipublikasikan.<br>3. **Dampak Salah Prediksi**: False Negative (lubang berbahaya terlewat) berisiko fatal bagi keselamatan, sedangkan False Positive memboroskan alokasi sumber daya. Mitigasi: model diposisikan secara etis sebagai sistem pendukung keputusan (decision support), di mana verifikasi lapangan oleh pengawas teknis tetap menjadi tahapan validasi akhir sebelum eksekusi pekerjaan fisik.      |

**Sumber ide:** [Ide proyek ini berasal dari permasalahan kondisi infrastruktur jalan yang masih sering kami ditemukan di lingkungan sekitar, khususnya adanya jalan berlubang yang dapat mengganggu kenyamanan dan keselamatan pengguna jalan. Proses identifikasi kerusakan jalan yang masih banyak dilakukan secara manual mendorong munculnya gagasan untuk memanfaatkan teknologi machine learning dan computer vision dalam mendeteksi jalan berlubang secara otomatis. Melalui proyek ini, hasil deteksi diharapkan dapat menjadi informasi pendukung dalam pemantauan kondisi jalan dan membantu menentukan prioritas perbaikan infrastruktur secara lebih efektif dan berbasis data.]

### 2.3 Ringkasan Alur Lifecycle Proyek

Jelaskan dalam 1 paragraf pendek bagaimana proyek Anda melewati tahap L → M → O → P (dan iterasi apa yang direncanakan).

**[Tulis ringkasan alur lifecycle proyek Anda]**

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING **[L]**

### 3.1 Problem Statements

1. Identifikasi jalan berlubang masih banyak dilakukan melalui inspeksi manual sehingga membutuhkan waktu, biaya, dan sumber daya yang besar serta berpotensi menghasilkan penilaian yang tidak konsisten.
2. Kondisi visual jalan yang bervariasi, seperti perbedaan ukuran dan bentuk lubang, tekstur permukaan jalan, pencahayaan, dan sudut pengambilan gambar, menjadi tantangan dalam melakukan deteksi lubang secara otomatis.
3. Dibutuhkan model machine learning berbasis computer vision yang mampu mendeteksi keberadaan dan lokasi jalan berlubang pada sebuah citra melalui prediksi bounding box, serta mengklasifikasikan tingkat keparahannya (Low, Medium, Critical) secara otomatis agar dapat dijadikan dasar penentuan prioritas perbaikan.
4. Hasil deteksi jalan berlubang diharapkan dapat digunakan sebagai informasi pendukung untuk membantu proses pemantauan kondisi jalan dan menentukan prioritas perbaikan infrastruktur secara lebih cepat dan berbasis data.


### 3.2 Formulasi Learning Problem (WAJIB)

Rumuskan masalah dalam kerangka _Learning Problem_:

| Komponen      | Pertanyaan Panduan                                                                                          | Jawaban Anda |
| ------------- | ----------------------------------------------------------------------------------------------------------- | ------------ |
| **Target**    | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)?    | [Target dari proyek ini ada dua. (1) Klasifikasi multikelas (multi-class image classification) untuk memprediksi tingkat keparahan kerusakan jalan berlubang ke dalam tiga kelas, yaitu Low, Medium, dan Critical. (2) Object detection untuk mendeteksi keberadaan dan lokasi lubang jalan pada citra dalam bentuk bounding box beserta tingkat keyakinan. Keluaran kedua tugas tersebut (tingkat keparahan dan rasio luas bounding box) kemudian dipetakan menjadi skor indeks urgensi melalui Priority Scoring Index berbasis Multi-Criteria Decision Making untuk menghasilkan urutan prioritas perbaikan jalan.]      |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | [ Objective utama adalah membangun model yang mampu mendeteksi jalan berlubang secara akurat dengan meminimalkan kesalahan prediksi selama proses pelatihan. Untuk model klasifikasi, fungsi loss yang diminimalkan adalah categorical cross-entropy. Untuk model object detection (YOLO), fungsi loss mencakup kesalahan lokalisasi bounding box, kesalahan objectness/confidence, dan kesalahan klasifikasi. Keberhasilan model dievaluasi menggunakan Accuracy, Precision, Recall, dan F1-Score (dengan Macro F1-Score sebagai metrik utama klasifikasi karena distribusi kelas berpotensi tidak seimbang), serta mean Average Precision (mAP) sebagai metrik utama deteksi objek. Selain itu, inference latency per citra dicatat untuk menilai kelayakan penerapan. Metrik yang sama digunakan untuk membandingkan ketiga model. ]      |
| **Data**      | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?)                          | [ Data yang digunakan berasal dari Roboflow Universe Pothole Dataset yang berisi 665 citra jalan dengan anotasi lokasi jalan berlubang. Dataset memiliki satu kelas objek, yaitu pothole, dan digunakan untuk tugas object detection. Dataset telah dibagi dengan rasio 70% data training, 20% data validation, dan 10% data testing. Data training digunakan untuk melatih model, data validation digunakan dalam proses penyesuaian dan pemilihan model, sedangkan data testing digunakan untuk evaluasi akhir. ]      |

### 3.3 Goals

Tujuan harus spesifik, terukur, dan selaras dengan problem statement.
**Contoh tujuan:**

1. Membangun model ML untuk memprediksi variabel target dengan akurasi > 80%
2. Mengukur performa tiga pendekatan model (baseline, advanced, deep learning)
3. Menentukan model terbaik berdasarkan metrik evaluasi yang relevan
4. Menghasilkan sistem yang dapat bekerja secara reproducible

> Sertakan minimal satu goal yang menunjukkan kontribusi terhadap target SDG yang dipilih (Bab 2.2).

1. Membangun model klasifikasi tingkat keparahan kerusakan jalan berlubang ke dalam tiga kelas (Low, Medium, Critical) dengan target Macro F1-Score ≥ 0.70 pada data uji.
2. Membangun model deteksi dan lokalisasi lubang jalan berbasis YOLO yang menghasilkan bounding box dengan target mAP@0.5 ≥ 0.60 pada data uji.
3. Mengukur dan membandingkan performa tiga pendekatan model (baseline klasik, transfer learning CNN/ResNet, dan YOLO) menggunakan metrik yang sama, yaitu Accuracy, Precision, Recall, F1-Score, dan mAP.
4. Menentukan model terbaik berdasarkan metrik evaluasi dan waktu inferensi per citra (inference latency) sebagai pertimbangan kelayakan penerapan.
5. Mengembangkan Priority Scoring Index berbasis Multi-Criteria Decision Making yang menggabungkan tingkat keparahan visual, estimasi luas kerusakan (rasio area bounding box), dan kelas/fungsi jalan untuk menghasilkan rekomendasi urutan prioritas perbaikan.
6. Berkontribusi pada SDG 9.1 (infrastruktur andal dan berkelanjutan) dan SDG 11.2 (keselamatan jalan raya) melalui sistem pendukung keputusan yang membantu instansi terkait mengalokasikan perbaikan jalan secara terukur dan berbasis data.
7. Menghasilkan proyek yang reproducible, yaitu seluruh kode, konfigurasi (random seed, pembagian data), dan langkah eksperimen tersedia di repository GitHub.

### 3.4 Solution Approach **[M]**

Mahasiswa **WAJIB** menggunakan minimal **tiga model** dengan komposisi sebagai berikut:

#### **Model 1 – Baseline Model**

Model sederhana sebagai pembanding dasar.
**Pilihan model:**

- Linear Regression (untuk regresi)
- Logistic Regression (untuk klasifikasi)
- K-Nearest Neighbors (KNN)
- Decision Tree
- Naive Bayes

**Model yang dipilih adalah Logistic Regression dengan fitur HOG dan _Color Histogram_** <br>
**Alasan Pemilihan:**
- Logistic Regression adalah model linear yang sederhana, cepat dilatih, mudah diinterpretasikan, dan tidak memerlukan GPU, sehingga cocok sebagai pembanding dasar.
- HOG menangkap informasi tepi dan tekstur lokal, sedangkan Color Histogram menangkap informasi warna dan intensitas yang berkaitan dengan tampilan lubang.
- Hasil baseline menjadi batas bawah performa, sehingga peningkatan dari model yang lebih kompleks dapat diukur secara objektif.
- Keterbatasan yang diantisipasi: batas keputusan linear dan fitur yang dirancang manual kurang mampu menangani variasi pencahayaan, sudut pandang, dan tekstur aspal.

#### **Model 2 – Advanced / ML Model**

Model machine learning yang lebih kompleks.
**Pilihan model:**

- Random Forest
- Gradient Boosting (XGBoost, LightGBM, CatBoost)
- Support Vector Machine (SVM)
- Ensemble methods
- Clustering (K-Means, DBSCAN) - untuk unsupervised
- PCA / dimensionality reduction (untuk preprocessing)

**Model yang dipilih adalah Random Forest** <br>
**Alasan Pemilihan:**
- Random Forest mampu menangkap hubungan non-linear antar fitur yang tidak dapat dipelajari oleh Logistic Regression.
- Lebih tahan terhadap overfitting dibanding satu decision tree dan bekerja baik pada dataset berukuran kecil (665 citra).
- Memberikan feature importance sehingga kontribusi fitur HOG dan warna dapat dianalisis.
- Hiperparameter utama (n_estimators, max_depth, min_samples_split) akan di-tuning menggunakan data validation.
- Keterbatasan yang diantisipasi: fitur tetap dirancang manual dan kurang mampu menangkap pola visual yang kompleks dibanding CNN.

#### **Model 3 – Deep Learning Model (WAJIB)**

Model deep learning yang sesuai dengan jenis data.
**Pilihan Implementasi (pilih salah satu sesuai dataset):**
**A. Tabular Data:**

- Multilayer Perceptron (MLP) / Neural Network
- Minimum: 2 hidden layers
- Contoh: prediksi harga, klasifikasi binary/multiclass

**B. Image Data:**

- CNN sederhana (minimum 2 convolutional layers) **ATAU**
- Transfer Learning (ResNet, VGG, MobileNet, EfficientNet) - **recommended**
- Contoh: klasifikasi gambar, object detection

**C. Text Data:**

- LSTM/GRU (minimum 1 layer) **ATAU**
- Embedding + Dense layers **ATAU**
- Pre-trained model (BERT, DistilBERT, Word2Vec)
- Contoh: sentiment analysis, text classification

**D. Time Series:**

- LSTM/GRU untuk sequential prediction
- Contoh: forecasting, anomaly detection

**E. Recommender Systems:**

- Neural Collaborative Filtering (NCF)
- Autoencoder-based Collaborative Filtering
- Deep Matrix Factorization

**Minimum Requirements untuk Deep Learning:**

- ✅ Model harus training minimal 10 epochs
- ✅ Harus ada plot loss dan accuracy/metric per epoch
- ✅ Harus ada hasil prediksi pada test set
- ✅ Training time dicatat (untuk dokumentasi)

**Tidak Diperbolehkan:**

- ❌ Copy-paste kode tanpa pemahaman
- ❌ Model tidak di-train (hanya define arsitektur)
- ❌ Tidak ada evaluasi pada test set

**Model yang dipilih adalah Transfer Learning CNN untuk klasifikasi tingkat keparahan, dan YOLOv8/YOLOv11 untuk deteksi dan lokalisasi lubang.**
**Alasan Pemilihan:**
- Transfer learning (ResNet, MobileNet) direkomendasikan untuk data citra dan cocok untuk dataset kecil karena memanfaatkan pengetahuan visual dari data berskala besar serta mengurangi risiko overfitting.
- CNN mempelajari fitur secara otomatis (tepi, tekstur, bentuk), sehingga lebih adaptif terhadap variasi pencahayaan dan sudut pandang dibanding fitur manual pada Model 1 dan 2.
- YOLO menghasilkan koordinat bounding box sehingga luas kerusakan dapat diestimasi sebagai masukan Priority Scoring Index, dan kecepatan inferensinya mendukung penerapan pada survei video atau kamera kendaraan.
- Pelatihan mengikuti ketentuan minimum: minimal 10 epoch, plot loss dan metrik per epoch, evaluasi pada test set, serta pencatatan waktu pelatihan. Pelatihan dilakukan di Google Colab/Kaggle.
- Keterbatasan yang diantisipasi: risiko overfitting pada data kecil (dimitigasi dengan augmentasi data dan early stopping) serta penurunan performa pada kondisi yang jarang muncul di data latih seperti malam hari atau jalan tergenang.

---

## 4. DATA UNDERSTANDING **[L]**

### 4.1 Informasi Dataset

**Sumber Dataset:**  
Dataset diperoleh dari repositori publik **Roboflow Universe** pada proyek *Pothole Computer Vision Project* oleh Brad Dwyer.  
- **URL**: [https://universe.roboflow.com/brad-dwyer/pothole-voxrl](https://universe.roboflow.com/brad-dwyer/pothole-voxrl)
- **Lisensi**: ODbL v1.0 (*Open Database License*)

**Deskripsi Dataset:**

- **Jumlah baris (rows / sampel citra)**: 665 citra dasar (terbagi menjadi 465 *train*, 133 *valid*, dan 67 *test*), dengan total >1.700 anotasi objek *bounding box* lubang jalan (dapat diperluas hingga ~1.595 citra melalui *augmentation*).
- **Jumlah kolom (columns/features)**: 8 kolom atribut metadata dan koordinat spasial pada file `_annotations.csv` (ditambah data citra `.jpg` dan 1 kolom target turunan `severity_label`)
- **Tipe data**: Image Data (Citra Digital RGB).
- **Ukuran dataset**: ± 46 MB
- **Format file**: `.jpg` (citra digital) dan `_annotations.csv` (anotasi format TensorFlow Object Detection CSV)

### 4.2 Deskripsi Fitur

Jelaskan setiap fitur/kolom yang ada dalam dataset.
**Contoh tabel:**
| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| id | Integer | ID unik data | 1, 2, 3 |
| age | Integer | Usia (tahun) | 25, 30, 45 |
| income | Float | Pendapatan (juta) | 5.5, 10.2 |
| category | Categorical | Kategori produk | A, B, C |
| text | String | Teks ulasan | "Produk bagus..." |
| image | Image | Citra 224x224 RGB | Array 224x224x3 |
| label | Categorical | Label target | 0, 1 atau "positif", "negatif" |

**[Buat tabel deskripsi fitur Anda di sini]**

| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| `image` | Image (3D Array) | Citra digital permukaan jalan dalam ruang warna RGB | Array `(H, W, 3)` dengan intensitas `0–255` |
| `filename` | String | Nama file citra `.jpg` yang berpasangan dengan baris anotasi | `"img-105_jpg.rf.8a1b2c.jpg"` |
| `width` | Integer | Lebar resolusi citra asli dalam satuan piksel | `640` |
| `height` | Integer | Tinggi resolusi citra asli dalam satuan piksel | `640` |
| `class` | Categorical (String) | Nama kelas objek bawaan dari anotasi Roboflow | `"pothole"` |
| `xmin` | Integer | Koordinat piksel batas kiri *bounding box* | `112` |
| `ymin` | Integer | Koordinat piksel batas atas *bounding box* | `245` |
| `xmax` | Integer | Koordinat piksel batas kanan *bounding box* | `310` |
| `ymax` | Integer | Koordinat piksel batas bawah *bounding box* | `412` |
| `severity_label` *(target)* | Categorical | Label tingkat keparahan lubang hasil pemetaan rasio luas *bounding box* | `"Low"`, `"Medium"`, `"Critical"` |

### 4.3 Kondisi Data

Jelaskan kondisi dan permasalahan data:

- **Missing Values:** Tidak ada nilai kosong (`0%` missing values) pada seluruh 8 kolom metadata maupun pasangan file citra `.jpg` di folder `train`, `valid`, dan `test`.
- **Duplicate Data:** Tidak ada duplikat berdasarkan pengecekan MD5 hash file citra.
- **Outliers:** Ada pada fitur luas area *bounding box* (`Area Ratio`), di mana terdapat 40 sampel dengan ukuran lubang sangat kecil (`< 0.5%` luas citra) dan 378 sampel dengan kerusakan sangat luas (`> 15%` luas citra) akibat jarak pengambilan kamera yang terlalu dekat.
- **Imbalanced Data:** Ada. Setelah pemetaan rasio luas ke dalam 3 kelas target, distribusi data tidak seimbang dengan komposisi: `Low` sebanyak 40 citra (6.02%), `Medium` sebanyak 247 citra (37.14%), dan `Critical` sebanyak 378 citra (56.84%).
- **Noise:** Ada gangguan visual pada citra berupa bayangan pohon/bangunan, pantulan cahaya matahari pada aspal, genangan air hujan, serta variasi tambalan jalan lama.
- **Data Quality Issues:** Anotasi asli hanya memiliki 1 kelas objek (`pothole`) tanpa label keparahan eksplisit, serta beberapa *bounding box* yang saling tumpang tindih (*overlapping*) pada area jalan yang rusak parah.
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):** Sampel citra diasumsikan independen dan terdistribusi identik (*i.i.d.*). Potensi *data leakage* muncul apabila proses augmentasi atau *scaling* dilakukan sebelum pemisahan partisi, sehingga seluruh transformasi hanya diterapkan pada *training set*.

### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

**Requirement:** Minimal 3 visualisasi yang bermakna dan insight-nya.
**Contoh jenis visualisasi yang dapat digunakan:**

- Histogram (distribusi data)
- Boxplot (deteksi outliers)
- Heatmap korelasi (hubungan antar fitur)
- Bar plot (distribusi kategori)
- Scatter plot (hubungan 2 variabel)
- Wordcloud (untuk text data)
- Sample images (untuk image data)
- Time series plot (untuk temporal data)
- Confusion matrix heatmap
- Class distribution plot

#### Visualisasi 1: Distribusi Kelas Tingkat Keparahan Kerusakan Jalan

![Distribusi Kelas Tingkat Keparahan](../reports/figures/eda_01_class_distribution.png)

**Insight:**  
Memperlihatkan keseimbangan atau ketimpangan jumlah sampel antar kelas tingkat keparahan setelah proses pelabelan turunan, yang menjadi acuan dalam pemilihan metrik evaluasi utama (*Macro F1-Score*) serta strategi *data balancing* pada partisi *training*.

#### Visualisasi 2: Distribusi Rasio Luas *Bounding Box* dan Jumlah Objek per Citra

![Distribusi Rasio Luas Bounding Box](../reports/figures/eda_02_area_ratio_distribution.png)

**Insight:**  
Menggambarkan sebaran ukuran fisik relatif lubang jalan pada dataset serta memvalidasi batas pemisahan antara kategori kerusakan *Low*, *Medium*, dan *Critical*.

#### Visualisasi 3: Contoh Sampel Citra Berdasarkan Tingkat Keparahan dan Kondisi Pencahayaan

![Sampel Citra dan Anotasi Bounding Box](../reports/figures/eda_03_sample_images.png)

**Insight:**  
Menunjukkan variasi tekstur aspal, kedalaman bayangan di dalam lubang, serta *noise* visual lapangan yang menjelaskan keterbatasan fitur warna sederhana (Model 1) dibandingkan fitur tepi/tekstur (Model 2) dan fitur spasial hierarkis CNN (Model 3).

---

## 5. DATA PREPARATION **[L]**

Bagian ini menjelaskan **semua** proses transformasi dan preprocessing data yang dilakukan.

### 5.1 Data Cleaning

**Aktivitas:**

- Handling missing values
- Removing duplicates
- Handling outliers
- Data type conversion
  **Contoh:**

```
Missing Values:
- Fitur 'age' memiliki 50 missing values (5% dari data)
- Strategi: Imputasi dengan median karena distribusi skewed
- Alasan: Median lebih robust terhadap outliers dibanding mean
```

**[Jelaskan langkah-langkah data cleaning yang Anda lakukan]**

```
1. Validasi Kelengkapan Pasangan File:
   - Memeriksa kesesuaian antara kolom 'filename' pada _annotations.csv dengan file citra (.jpg) fisik; menghapus baris dengan nilai kosong (missing values) atau file citra yang hilang.
2. Penghapusan Duplikat:
   - Melakukan pengecekan MD5 hash pada file citra untuk menghapus duplikasi yang berpotensi menyebabkan bias evaluasi atau kebocoran data lintas partisi.
3. Validasi & Clipping Koordinat Anotasi:
   - Memfilter bounding box tidak valid (xmax <= xmin atau ymax <= ymin) serta melakukan clipping koordinat agar tetap berada dalam rentang [0, width] dan [0, height].
```

### 5.2 Feature Engineering

**Aktivitas:**

- Creating new features
- Feature extraction
- Feature selection
- Dimensionality reduction

**[Jelaskan feature engineering yang Anda lakukan]**

1. Penurunan Target Tingkat Keparahan (Target Derivation):
   - Menghitung rasio luas area bounding box terhadap total luas citra dari kolom CSV:
     Area Ratio = ((xmax - xmin) * (ymax - ymin)) / (width * height)
   - Jika satu citra memiliki lebih dari satu lubang (beberapa baris dengan 'filename' sama), diagregasikan per citra menggunakan nilai rasio luas maksimum (lubang paling parah pada citra tersebut).
   - Pemetaan ambang batas (threshold) kelas keparahan:
     * Low      : Area Ratio < 0.02 (kurang dari 2% luas frame citra)
     * Medium   : 0.02 <= Area Ratio <= 0.07 (2% hingga 7% luas frame citra)
     * Critical : Area Ratio > 0.07 (lebih dari 7% luas frame citra)

2. Ekstraksi Fitur untuk Model Klasik (Model 1 & Model 2):
   - Color Histogram (RGB): Mengekstrak distribusi intensitas warna (32 bin per kanal = 96 fitur) dan tingkat kegelapan area jalan berlubang sebagai fitur statistik untuk Logistic Regression dan Random Forest.
   - Histogram of Oriented Gradients (HOG): Mengekstrak orientasi gradien tepi (9 orientations, 16x16 pixels per cell, 2x2 cells per block) dan tekstur kasar permukaan aspal yang pecah untuk menangkap pola geometris lokal.

### 5.3 Data Transformation

**Untuk Data Tabular:**

- Encoding (Label Encoding, One-Hot Encoding, Ordinal Encoding)
- Scaling (Standardization, Normalization, MinMaxScaler)

**Untuk Data Text:**

- Tokenization
- Lowercasing
- Removing punctuation/stopwords
- Stemming/Lemmatization
- Padding sequences
- Word embedding (Word2Vec, GloVe, fastText)

**Untuk Data Image:**

- Resizing
- Normalization (pixel values 0-1 atau -1 to 1)
- Data augmentation (rotation, flip, zoom, brightness, etc.)
- Color space conversion

**Untuk Time Series:**

- Creating time windows
- Lag features
- Rolling statistics
- Differencing

**[Jelaskan transformasi yang Anda lakukan]**

1. Resizing (Penyeragaman Ukuran Citra):
   - Mengubah dimensi seluruh citra menjadi 224 × 224 piksel untuk ekstraksi fitur HOG/Color Histogram serta arsitektur klasifikasi CNN (ResNet-50 / MobileNetV3), dan 640 × 640 piksel untuk arsitektur object detection YOLO.

2. Encoding & Scaling:
   - Label Encoding pada target kategori tingkat keparahan: Low -> 0, Medium -> 1, Critical -> 2.
   - Normalisasi nilai piksel citra ke rentang [0, 1] (serta standardisasi mean/std ImageNet untuk model Transfer Learning).
   - StandardScaler pada vektor fitur tabular hasil ekstraksi HOG dan Color Histogram (fit dilakukan eksklusif pada training set, lalu transform diterapkan ke validation dan test set).

3. Data Augmentation (Hanya pada Training Set):
   - Menerapkan horizontal flip, penyesuaian brightness dan contrast (±15–20%), rotasi ringan (±10°), serta random cutout/noise untuk meningkatkan generalisasi model terhadap variasi pencahayaan dan sudut kamera.

### 5.4 Data Splitting

**Strategi pembagian data:**

```
- Training set: [X]% ([jumlah] samples)
- Validation set: [X]% ([jumlah] samples) - jika ada
- Test set: [X]% ([jumlah] samples)
```

**Contoh:**

```
Menggunakan stratified split untuk mempertahankan distribusi kelas:
- Training: 80% (8000 samples)
- Test: 20% (2000 samples)
- Random state: 42 untuk reproducibility
```

> **Penting:** Test set hanya digunakan **sekali** pada tahap P (evaluasi akhir). Tuning pada tahap O hanya boleh memakai validation set / cross-validation. Fit scaler/encoder hanya pada data training untuk menghindari data leakage.

**[Jelaskan strategi splitting Anda dan alasannya]**

```
Dataset dibagi menjadi tiga partisi terpisah dengan random_state = 42 untuk menjamin reproducibility:
- Training set   : 70% (465 citra)
- Validation set : 20% (133 citra)
- Test set       : 10% (67 citra)
```

> Rasio 70:20:10 memberikan porsi data latih yang cukup (465 citra) untuk melatih model deep learning dengan transfer learning, sekaligus menyediakan 133 citra validasi untuk hyperparameter tuning dan 67 citra uji yang terisolasi sepenuhnya.

### 5.5 Data Balancing (jika diperlukan)

**Teknik yang digunakan:**

- SMOTE (Synthetic Minority Over-sampling Technique)
- Random Undersampling
- Class weights
- Ensemble sampling

**[Jelaskan jika Anda melakukan data balancing]**

### 5.6 Ringkasan Data Preparation

**Per langkah, jelaskan:**

1. **Apa** yang dilakukan <br>
   Dilakukan pembersihan pasangan file citra dan anotasi, pemeriksaan duplikat, penurunan label target tingkat keparahan (Low, Medium, Critical) dari rasio luas kerusakan, ekstraksi fitur Color Histogram dan HOG untuk model klasik, transformasi dimensi/skala citra, pembagian data stratified dengan random_state=42, serta augmentasi dan penyeimbangan kelas khusus pada data latih.
2. **Mengapa** penting <br>
   Dataset asli hanya menyediakan koordinat objek tunggal (pothole) tanpa label keparahan, sehingga diperlukan transformasi fitur dan pelabelan terstandar agar seluruh model (baseline, advanced ML, dan deep learning) dapat dilatih secara adil tanpa kebocoran informasi (data leakage) dari data validasi maupun uji.
3. **Bagaimana** implementasinya <br>
   Seluruh tahapan diimplementasikan secara modular pada notebook `01_learning_problem_eda.ipynb` dan `02_data_preparation.ipynb` menggunakan pandas, OpenCV, scikit-image, scikit-learn (StandardScaler, train_test_split dengan stratify dan random_state=42)

---

## 6. MODELING **[M + O]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model **[M]**

**Nama Model:** [Logistic Regression]  
**Teori Singkat:**  
Logistic Regression menghitung skor linear untuk setiap kelas, $z_k = \mathbf{w}_k^\top \mathbf{x} + b_k$, lalu mengubahnya menjadi probabilitas dengan fungsi softmax: $P(y=k \mid \mathbf{x}) = \frac{e^{z_k}}{\sum_j e^{z_j}}$. Parameter dipelajari dengan meminimalkan _cross-entropy (log-loss)_ ditambah penalti regularisasi L2. Prediksi akhir adalah kelas dengan probabilitas tertinggi.
**Alasan Pemilihan:**  
- Sederhana, cepat dilatih, dan tidak memerlukan GPU.
- Koefisien dapat diinterpretasikan, sehingga mudah dilihat fitur mana yang paling berpengaruh.
- Menjadi _lower-bund benchmark_ jika model model advanced dan deep learning tidak jauh lebih baik, kompleksitas tambahan tidak sepadan.

#### 6.1.2 Hypothesis Space & Inductive Bias **[M]**

- **Model family / arsitektur:** model linear
- **Hypothesis space:** himpunan fungsi $h(\mathbf{x}) = \text{softmax}(W\mathbf{x} + \mathbf{b})$, yaitu batas keputusan antarkelas berbentuk *hyperplane* linear di ruang fitur, tidak bisa membentuk batas non-linear.
- **Inductive bias / asumsi:** 
   - (1) kelas dapat dipisahkan secara linear di ruang fitur
   - (2) pengaruh tiap fitur bersifat aditif tanpa interaksi antar fitur
   - (3) regularisasi L2 mengutamakan bobot kecil dan merata.
- **Implikasi terhadap dataset Anda:** label keparahan diturunkan dari rasio luas _bounding box_, sementara fitur _color histogram_ hanya menangkap distribusi warna global, bukan bentuk atau ukuran lubang secara spasial. Hubungan fitur-target kemungkinan non-linear, sehingga baseline diperkirakan cukup terbatas. Itu justru sesuai peran baseline sebagai pembanding bawah. Distribusi kelas juga tidak seimbang (Low ± 6%), sehingga perlu `class_weight` dan metrik macro.

#### 6.1.3 Implementasi (Ringkas) **[M]**

Data train dan validation dimuat dari hasil `02_data_preparation.ipynb` (`classical_features.npz`, sudah di-scale dengan `StandardScaler` yang di-fit hanya pada training set). Fitur baseline adalah 96 fitur Color Histogram RGB (32 bin x 3 kanal), sehingga dimensi data `X_train` = (465, 96) dan `X_val` = (133, 96).

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# Load fitur hasil data preparation
data = np.load("classical_features.npz")
X_train, y_train = data["X_train"][:, :96], data["y_train"]   # 96 fitur Color Histogram
X_val,   y_val   = data["X_val"][:, :96],   data["y_val"]

# Model 1: Baseline Logistic Regression (multinomial)
model_baseline = LogisticRegression(
    penalty="l2", C=1.0, solver="lbfgs",
    max_iter=1000, class_weight="balanced", random_state=42
)
model_baseline.fit(X_train, y_train)

# Prediksi pada validation set
y_pred_baseline = model_baseline.predict(X_val)
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi **[O]**

**Objective/loss yang dioptimalkan:** *multinomial log-loss (cross-entropy)* dengan regularisasi L2. Parameter $W$ dan $\mathbf{b}$ dicari dengan meminimalkan:

$$\min_{W,\mathbf{b}} \; \frac{1}{2}\lVert W \rVert_2^2 \;+\; C \sum_{i=1}^{N} w_{y_i} \left( -\log P(y_i \mid \mathbf{x}_i) \right)$$

dengan $C$ sebagai kebalikan kekuatan regularisasi dan $w_{y_i}$ sebagai bobot kelas (`class_weight`). Suku pertama (penalti L2) menjaga bobot tetap kecil agar model tidak terlalu menyesuaikan diri dengan data latih, sedangkan suku kedua mengukur kesalahan prediksi probabilitas.

**Parameter yang digunakan:**

| Parameter | Nilai | Alasan |
|---|---|---|
| `penalty` | `l2` | Regularisasi untuk mengurangi overfitting |
| `C` | 1.0 | Nilai default; nilai lebih kecil berarti regularisasi lebih kuat |
| `solver` | `lbfgs` | Mendukung multinomial softmax dan efisien untuk data berukuran kecil-menengah |
| `max_iter` | 1000 | Default (100) berisiko belum konvergen; model aktual konvergen pada 143 iterasi |
| `class_weight` | `balanced` | Mengompensasi ketidakseimbangan kelas (Low ± 6%, Medium ± 37%, Critical ± 57%) |
| `random_state` | 42 | Reproducibility |

**Catatan:** Pada tahap ini baseline sengaja dilatih dengan parameter awal tanpa *hyperparameter tuning*, karena fungsinya sebagai pembanding dasar (*lower-bound benchmark*). Pengendalian overfitting dilakukan melalui regularisasi L2, dan tuning hyperparameter difokuskan pada Model 2 (Bab 6.2.4).

#### 6.1.5 Hasil Awal **[O → P]**

Baseline dilatih dengan 96 fitur Color Histogram RGB dan dievaluasi pada validation set (133 citra). Test set tidak digunakan.

| Metrik | Training | Validation |
|---|---|---|
| Accuracy | 0.660 | 0.444 |
| Macro Precision | – | 0.383 |
| Macro Recall | – | 0.384 |
| Macro F1-Score | – | 0.364 |
| Waktu training | 0.10 detik | – |
| Waktu inferensi | – | 0.0009 detik |

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Low | 0.08 | 0.22 | 0.12 | 9 |
| Medium | 0.40 | 0.49 | 0.44 | 47 |
| Critical | 0.67 | 0.44 | 0.53 | 77 |

![Confusion Matrix Baseline](../reports/figures/baseline_confusion_matrix_val.png)

**Analisis:**
1. Akurasi training (0.660) jauh lebih tinggi daripada validation (0.444). Selisih sekitar 22 poin ini menunjukkan model tidak menggeneralisasi dengan baik pada data baru, sementara akurasi training sendiri pun tidak tinggi. Artinya fitur Color Histogram kurang informatif untuk membedakan tingkat keparahan.
2. Kelas Low paling sulit diprediksi (F1 = 0.12; hanya 2 dari 9 citra terdeteksi benar) karena jumlahnya sangat sedikit (±6% data).
3. Kesalahan terbesar terjadi pada pasangan Medium dan Critical: 28 citra Critical diprediksi Medium dan 16 citra Medium diprediksi Critical. Hal ini sesuai dengan inductive bias model, karena label keparahan ditentukan oleh rasio luas lubang, sedangkan Color Histogram hanya menangkap distribusi warna global dan tidak menangkap ukuran atau bentuk lubang.
4. Hasil ini menjadi batas bawah (lower-bound benchmark). Model 2 dengan fitur HOG yang menangkap tepi dan tekstur diharapkan memberi peningkatan, terutama pada Macro F1 (0.364).

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model **[M]**

**Nama Model:** Random Forest  
**Teori Singkat:**  
**Random Forest** adalah algoritma *ensemble learning* berbasis metode *bagging* (*Bootstrap Aggregating*) yang menggabungkan sekumpulan pohon keputusan (*Decision Trees*) yang dilatih secara paralel dan independen. Setiap pohon dibangun menggunakan sampel data acak dengan pengembalian (*bootstrap sampling*) serta mempertimbangkan subset fitur secara acak pada setiap titik pemisahan simpul (*random feature subspace*). Keputusan akhir klasifikasi ditentukan berdasarkan mekanisme pemungutan suara mayoritas (*majority voting*) dari seluruh prediksi pohon individu di dalam *forest*.

**Alasan Pemilihan:**  
Data citra kerusakan jalan memiliki karakteristik visual yang kompleks—seperti perbedaan tekstur kasar aspal, bayangan pepohonan, pantulan genangan air, dan variasi kedalaman lubang—yang tidak dapat dipisahkan secara optimal oleh garis pemisah linear biasa. Random Forest dipilih karena mampu menangkap hubungan non-linear antar-fitur hasil ekstraksi citra (gradien tepian HOG dan distribusi warna RGB), tahan terhadap *overfitting* pada ukuran dataset menengah (665 citra dasar), serta memiliki fitur pembobotan kelas otomatis untuk menangani distribusi tingkat keparahan lubang jalan yang tidak seimbang.

**Keunggulan:**
- Mampu memodelkan pola batas keputusan (*decision boundary*) yang kompleks dan non-linear antar-fitur visual.
- Lebih tangguh terhadap *overfitting* dan *noise* dibandingkan *Decision Tree* tunggal berkat mekanisme agregasi banyak pohon.
- Tidak sensitif terhadap perbedaan skala fitur maupun keberadaan *outlier* pada data ekstraksi citra.
- Menyediakan skor *feature importance* untuk menganalisis fitur tekstur atau warna mana yang paling berpengaruh dalam menentukan tingkat kerusakan jalan.

**Kelemahan:**
- Membutuhkan alokasi memori penyimpanan model dan waktu komputasi pelatihan yang lebih besar dibandingkan model linear sederhana (*Logistic Regression*).
- Sifat model cenderung *black-box* (kurang interpretatif secara aturan tunggal) ketika jumlah pohon (*`n_estimators`*) yang digunakan cukup banyak.
- Tidak memiliki kemampuan untuk melakukan ekstrapolasi pola di luar rentang nilai fitur yang pernah dipelajari pada data latih.

#### 6.2.2 Hypothesis Space & Inductive Bias **[M]**

- **Model family / arsitektur:** *Tree-based Ensemble Learning* (*Bagging* dari sekumpulan *Classification and Regression Trees* / CART).
- **Hypothesis space:** Himpunan fungsi pemetaan non-linear bertingkat (*piecewise-constant functions*) yang terbentuk dari partisi ruang fitur berdimensi tinggi secara rekursif dan sejajar sumbu koordinat (*axis-aligned hyperrectangles*). Secara matematis dinyatakan sebagai gabungan suara mayoritas $T$ buah pohon keputusan:
  $$H(x) = \text{mode}\{h_1(x), h_2(x), \dots, h_T(x)\}$$
  yang mampu merepresentasikan interaksi fitur secara otomatis tanpa perlu rekayasa polinomial manual.
- **Inductive bias / asumsi:** 
   1. *Axis-Aligned Threshold Bias*: Mengasumsikan bahwa pemisahan kelas tingkat keparahan lubang dapat dicapai melalui serangkaian pengujian ambang batas (*threshold*) pada fitur individual secara hierarkis berdasarkan penurunan *Gini Impurity*.
   2. *Variance-Reduction via Decorrelation*: Mengasumsikan bahwa menggabungkan banyak pohon yang tidak saling berkorelasi (melalui *bootstrap* baris dan pengacakan fitur pada tiap *split*) akan menekan varians prediksi dan menghasilkan generalisasi yang stabil.
   3. *Local Neighborhood Smoothness*: Sampel citra yang jatuh pada simpul daun (*leaf node*) yang sama dianggap memiliki karakteristik keparahan kerusakan jalan yang serupa.
- **Perbandingan dengan baseline:** Model *baseline* (*Logistic Regression*) hanya mampu mempelajari satu bidang pemisah linear (*hyperplane*) global yang menjumlahkan bobot fitur secara aditif, sehingga mudah terkecoh ketika bayangan gelap pada aspal mulus memiliki nilai intensitas piksel yang mirip dengan lubang jalan. Sebaliknya, **Random Forest** mampu mempelajari **interaksi kondisional non-linear antar-fitur** (misalnya: mengombinasikan intensitas warna gelap *sekaligus* perubahan gradien tepian tajam pada fitur HOG) untuk membedakan secara akurat antara bayangan aspal biasa, lubang ringan (*Low*), sedang (*Medium*), maupun parah (*Critical*).

#### 6.2.3 Implementasi (Ringkas) **[M]**

```python
<<<<<<< HEAD
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Inisialisasi Model 2 (Advanced) dengan hyperparameter awal
=======
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

data = np.load("classical_features.npz")
X_train, y_train = data["X_train"], data["y_train"]   # (465, 6180)
X_val,   y_val   = data["X_val"],   data["y_val"]     # (133, 6180)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)        # fit hanya pada training set
X_val_scaled   = scaler.transform(X_val)

# Model 2 (sebelum tuning): Random Forest
>>>>>>> 4c327ee51bf0bdd8d5abc6411722fb5fbfdca1c8
model_advanced = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight="balanced",
<<<<<<< HEAD
    random_state=42
)

# Melatih model menggunakan fitur hasil ekstraksi (HOG + Color Histogram)
model_advanced.fit(X_train, y_train)

# Prediksi dan evaluasi awal pada validation set
y_pred_advanced = model_advanced.predict(X_val)

print("Validation Accuracy:", accuracy_score(y_val, y_pred_advanced))
print("Validation Macro F1:", f1_score(y_val, y_pred_advanced, average="macro"))
print(classification_report(y_val, y_pred_advanced, target_names=["Low", "Medium", "Critical"]))
=======
    random_state=42,
    n_jobs=-1
)
model_advanced.fit(X_train_scaled, y_train)
y_pred_advanced = model_advanced.predict(X_val_scaled)
>>>>>>> 4c327ee51bf0bdd8d5abc6411722fb5fbfdca1c8
```

**Penjelasan Ringkas:**
- Model diimplementasikan menggunakan `RandomForestClassifier` dari pustaka `scikit-learn` pada notebook `03_model_design_advanced_ml.ipynb`.
- Input `X_train` dan `X_val` berupa vektor fitur visual gabungan (**HOG** + **Color Histogram RGB**) yang telah distandarisasi, sedangkan `y_train` dan `y_val` merupakan label tingkat keparahan lubang jalan (*Low*, *Medium*, *Critical*).
- Parameter `max_depth=10` digunakan untuk membatasi kedalaman pohon agar tidak *overfitting* pada dataset berukuran menengah, sementara `class_weight="balanced"` menjaga sensitivitas prediksi terhadap kelas minoritas (*Critical*).

#### 6.2.4 Optimization: Hyperparameter Tuning **[O]**

**Parameter yang digunakan:**

```
[Tuliskan parameter penting, contoh:]
- n_estimators: 100
- max_depth: 10
- learning_rate: 0.1
- min_samples_split: 2
```

<<<<<<< HEAD
**Parameter awal (sebelum tuning) yang digunakan:**
```
- n_estimators: 100
- max_depth: 10
- min_samples_split: 2
- min_samples_leaf: 1
- max_features: 'sqrt'
- class_weight: 'balanced'
- random_state: 42
```

**Hyperparameter Tuning:**
- **Metode:** *Random Search* (`RandomizedSearchCV` dengan `n_iter=12` kombinasi acak)
- **Search space:**
```
  - n_estimators: [100, 150, 200]
  - max_depth: [5, 8, 10, None]
  - min_samples_split: [2, 5, 10]
  - min_samples_leaf: [1, 2, 4]
  - max_features: ['sqrt', 'log2']
  - class_weight: ['balanced', None]
```
- **Skema validasi:** *3-Fold Stratified Cross-Validation* (`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`) pada data latih ($N = 620$ citra) dengan metrik optimasi `f1_macro` (total $12 \times 3 = 36$ *fits*).
- **Best parameters:**
```
  - `n_estimators`: `150`
  - `max_depth`: `8`
  - `min_samples_split`: `5`
  - `min_samples_leaf`: `4`
  - `max_features`: `'sqrt'`
  - `class_weight`: `'balanced'`
```
- **Skor validasi sebelum vs sesudah tuning:**
  - **Sebelum tuning (Initial):** Validation Accuracy = `0.5865` ($58.65\%$), Macro Precision = `0.3535`, Macro Recall = `0.3681`, **Macro F1-Score = `0.3433`**
  - **Sesudah tuning (Tuned):** Validation Accuracy = `0.6090` ($60.90\%$), Macro Precision = `0.3838`, Macro Recall = `0.4087`, **Macro F1-Score = `0.3948`** *(meningkat sebesar $+0.0515$ pada Macro F1-Score dan $+2.25\%$ pada Accuracy)*
=======

>>>>>>> 4c327ee51bf0bdd8d5abc6411722fb5fbfdca1c8

**Hyperparameter Tuning (WAJIB minimal 1 metode sederhana):**

- Metode: [Grid Search / Random Search / Bayesian Optimization]
- Search space: [rentang parameter yang dicoba]
- Skema validasi: [k-fold CV / validation set]
- Best parameters: [...]
- Skor validasi sebelum vs sesudah tuning: [...]

#### 6.2.5 Kontrol Overfitting **[O]**

Untuk menekan risiko *overfitting* pada model *Random Forest* yang berpotensi menghafal fitur ekstraksi citra klasik (*over-memorization*), diterapkan beberapa mekanisme pembatasan kompleksitas pohon (*tree pruning* & regularisasi):

1. **Pembatasan Kedalaman Pohon (`max_depth=8`):** Memperketat kedalaman maksimum setiap pohon keputusan dari `10` menjadi `8` agar pohon tidak terus memecah *node* hingga terlalu spesifik terhadap *noise* pada sampel latih tertentu.
2. **Pembatasan Ukuran Daun dan Pemisahan Cabang (`min_samples_leaf=4` dan `min_samples_split=5`):** Mewajibkan minimal $5$ sampel untuk membelah sebuah *node* internal dan minimal $4$ sampel pada setiap *leaf node* akhir, sehingga mencegah terbentuknya daun-daun kecil yang hanya merepresentasikan satu atau dua citra pencilan (*outlier*).
3. **Sub-sampling Fitur Acak (`max_features='sqrt'`):** Membatasi kandidat fitur pada setiap percabangan hanya sebanyak akar kuadrat dari total fitur ($\sqrt{D}$), yang mengurangi korelasi antar pohon dalam *ensemble* dan meningkatkan kemampuan generalisasi.
4. **Penyeimbangan Bobot Kelas (`class_weight='balanced'`):** Memberikan penalti kesalahan yang lebih besar secara proporsional pada kelas minoritas (`Low`), sehingga pohon tidak bias hanya memprediksi kelas mayoritas (`Medium` dan `Critical`).

#### 6.2.6 Hasil Model **[O → P]**

Evaluasi kinerja model **Random Forest (Tuned)** pada *Validation Set* ($N = 133$ citra) menghasilkan metrik keseluruhan sebagai berikut:

| Metrik Evaluasi | Nilai pada Validation Set |
| :--- | :---: |
| **Accuracy** | `0.6090` ($60.90\%$) |
| **Macro Precision** | `0.3838` |
| **Macro Recall** | `0.4087` |
| **Macro F1-Score** | `0.3948` |

**[Tuliskan hasil pada validation set; evaluasi akhir dijelaskan di Bab 7]**

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model **[M]**

**Nama Model:** ResNet50

** (Centang) Jenis Deep Learning: **

- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [x] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
- Data berupa citra, sehingga CNN mempelajari fitur tepi, tekstur, dan bentuk secara otomatis tanpa rekayasa fitur manual seperti HOG pada Model 2.
- Training set hanya 465 citra, terlalu kecil untuk melatih CNN dari nol. Transfer learning memanfaatkan pengetahuan visual dari ImageNet sehingga hanya head yang perlu dilatih dan risiko overfitting lebih rendah.
- ResNet50 memiliki koneksi residual yang membuat ekstraksi fitur dalam stabil, dan tersedia langsung di `tensorflow.keras.applications`.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias **[M]**

**Inductive bias arsitektur:** CNN mengasumsikan pola dibentuk oleh piksel yang berdekatan, pembagian bobot (weight sharing) sehingga detektor pola yang sama berlaku di seluruh posisi citra dan hierarki fitur dari tepi sederhana ke bentuk kompleks. Bobot ImageNet menambah prior bahwa fitur visual umum (tepi, tekstur, bentuk) berguna untuk citra jalan.
**Hypothesis space:** Karena backbone dibekukan, hanya head yang dipelajari: 266.755 parameter trainable dari total 23.858.563. Ruang hipotesisnya adalah semua pemetaan dari 2.048 fitur ResNet50 ke 3 kelas melalui satu lapisan tersembunyi 128 unit, jauh lebih kecil dan lebih terkendali daripada melatih seluruh jaringan.

**Deskripsi Layer:**

## Arsitektur Model 3: Transfer Learning ResNet50


| No | Layer | Output Shape | Parameter | Status |
|---|---|---|---|---|
| 1 | Input | (224, 224, 3) | 0 | – |
| 2 | ResNet50 (`include_top=False`, ImageNet) | (7, 7, 2048) | 23.587.712 | Dibekukan |
| 3 | GlobalAveragePooling2D | (2048) | 0 | – |
| 4 | BatchNormalization | (2048) | 8.192 | Trainable (4.096) |
| 5 | Dense 128, ReLU | (128) | 262.272 | Trainable |
| 6 | Dropout 0.4 | (128) | 0 | – |
| 7 | Dense 3, Softmax | (3) | 387 | Trainable |

**Total parameter:** 23.858.563 (91,01 MB)
**Trainable:** 266.755 (1,02 MB)
**Non-trainable:** 23.591.808 (90,00 MB)

#### 6.3.3 Input & Preprocessing Khusus **[M]**

**Input shape:** (224, 224, 3), citra RGB, dengan batch size 32. Label berupa one-hot dengan urutan kelas Low, Medium, Critical. Data: 465 citra latih dan 133 citra validasi (partisi bawaan Roboflow). 
**Preprocessing khusus untuk DL:**

- Resize semua citra ke 224 × 224.
- Normalisasi dengan resnet50.preprocess_input (konversi RGB ke BGR dan pemusatan nilai per kanal sesuai rata-rata ImageNet), sama seperti yang dipakai saat ResNet50 dilatih.
- Augmentasi hanya pada training set rotasi ±15°, pergeseran horizontal dan vertikal 10%, horizontal flip, dan perubahan kecerahan 0,8–1,2. Validation set hanya dinormalisasi tanpa augmentasi agar evaluasi tidak bocor dan tetap representatif.

#### 6.3.4 Optimization: Konfigurasi Training **[O]**

**Training Configuration:**

```
- Optimizer: Adam / SGD / RMSprop
- Learning rate: [nilai]
- Loss function: [categorical_crossentropy / mse / binary_crossentropy / etc.]
- Metrics: [accuracy / mae / etc.]
- Batch size: [nilai]
- Epochs: [nilai]
- Validation split: [nilai] atau menggunakan validation set terpisah
- Callbacks: [EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, etc.]
- Regularisasi: [Dropout / L2 / BatchNorm / augmentasi]
```

**Eksperimen optimasi (minimal 2 konfigurasi dibandingkan):**

| Eksperimen | Learning Rate | Batch Size | Regularisasi | Val Loss | Val Metric |
| ---------- | ------------- | ---------- | ------------ | -------- | ---------- |
| Exp-1      | [ ]           | [ ]        | [ ]          | [ ]      | [ ]        |
| Exp-2      | [ ]           | [ ]        | [ ]          | [ ]      | [ ]        |

#### 6.3.5 Implementasi (Ringkas) **[M + O]**

**Framework:** TensorFlow/Keras 2.21.0

```python
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE, BATCH_SIZE = (224, 224), 32
CLASSES = ["Low", "Medium", "Critical"]

# Augmentasi hanya pada training set
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15, width_shift_range=0.1, height_shift_range=0.1,
    horizontal_flip=True, brightness_range=[0.8, 1.2]
)
valid_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_generator = train_datagen.flow_from_dataframe(
    train_df, x_col="filepath", y_col="severity_label",
    target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode="categorical", classes=CLASSES, shuffle=True, seed=42
)
valid_generator = valid_datagen.flow_from_dataframe(
    valid_df, x_col="filepath", y_col="severity_label",
    target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode="categorical", classes=CLASSES, shuffle=False
)

base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False   # backbone dibekukan

model_dl = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(3, activation="softmax")
])

model_dl.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history = model_dl.fit(train_generator, validation_data=valid_generator, epochs=10)
```

#### 6.3.6 Training Process & Diagnosis Optimasi **[O]**

**Training Time:**  
[Sebutkan waktu training total, misal: 15 menit]

**Computational Resource:**  
[CPU / GPU, platform: Local / Google Colab / Kaggle]

**Training History Visualization:**

[Insert plot loss dan accuracy/metric per epoch]

**Contoh visualisasi yang WAJIB:**

1. **Training & Validation Loss** per epoch
2. **Training & Validation Accuracy/Metric** per epoch

**Analisis Training:**

- Apakah model mengalami overfitting? [Ya/Tidak, jelaskan]
- Apakah model sudah converge? [Ya/Tidak, jelaskan]
- Apakah perlu lebih banyak epoch? [Ya/Tidak, jelaskan]
- Apakah learning rate sesuai (loss stabil/osilasi/lambat)? [Jelaskan]

#### 6.3.7 Model Summary

```
[Paste model.summary() output atau rangkuman arsitektur]
```

---

## 7. EVALUATION **[P]**

### 7.1 Metrik Evaluasi

**Pilih metrik yang sesuai dengan jenis tugas:**

#### **Untuk Klasifikasi:**

- **Accuracy**: Proporsi prediksi yang benar
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Harmonic mean dari precision dan recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Visualisasi prediksi

#### **Untuk Regresi:**

- **MSE (Mean Squared Error)**: Rata-rata kuadrat error
- **RMSE (Root Mean Squared Error)**: Akar dari MSE
- **MAE (Mean Absolute Error)**: Rata-rata absolute error
- **R² Score**: Koefisien determinasi
- **MAPE (Mean Absolute Percentage Error)**: Error dalam persentase

#### **Untuk NLP (Text Classification):**

- **Accuracy**
- **F1-Score** (terutama untuk imbalanced data)
- **Precision & Recall**
- **Perplexity** (untuk language models)

#### **Untuk Computer Vision:**

- **Accuracy**
- **IoU (Intersection over Union)** - untuk object detection/segmentation
- **Dice Coefficient** - untuk segmentation
- **mAP (mean Average Precision)** - untuk object detection

#### **Untuk Clustering:**

- **Silhouette Score**
- **Davies-Bouldin Index**
- **Calinski-Harabasz Index**

#### **Untuk Recommender System:**

- **RMSE**
- **Precision@K**
- **Recall@K**
- **NDCG (Normalized Discounted Cumulative Gain)**

**Justifikasi pemilihan metrik:** [Mengapa metrik ini selaras dengan Objective di Bab 3.2? Mengapa accuracy saja cukup/tidak cukup?]

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Semua prediksi dievaluasi pada **test set** yang tidak pernah dipakai saat training maupun tuning.

#### 7.2.1 Model 1 (Baseline)

**Metrik:**

```
[Tuliskan hasil metrik, contoh:]
- Accuracy: 0.75
- Precision: 0.73
- Recall: 0.76
- F1-Score: 0.74
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

#### 7.2.2 Model 2 (Advanced/ML)

**Metrik:**

```
- Accuracy: 0.85
- Precision: 0.84
- Recall: 0.86
- F1-Score: 0.85
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Feature Importance (jika applicable):**  
[Insert plot feature importance untuk tree-based models]

#### 7.2.3 Model 3 (Deep Learning)

**Metrik:**

```
- Accuracy: 0.89
- Precision: 0.88
- Recall: 0.90
- F1-Score: 0.89
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Training History:**  
[Sudah diinsert di Section 6.3.6]

**Test Set Predictions:**  
[Tampilkan minimal 5 contoh prediksi benar dan salah]

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

| Model                   | Accuracy | Precision | Recall | F1-Score | Training Time | Inference Time |
| ----------------------- | -------- | --------- | ------ | -------- | ------------- | -------------- |
| Baseline (Model 1)      | 0.75     | 0.73      | 0.76   | 0.74     | 2s            | 0.01s          |
| Advanced (Model 2)      | 0.85     | 0.84      | 0.86   | 0.85     | 30s           | 0.05s          |
| Deep Learning (Model 3) | 0.89     | 0.88      | 0.90   | 0.89     | 15min         | 0.1s           |

**Visualisasi Perbandingan:**  
[Insert bar chart atau plot perbandingan metrik]

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   [Sebutkan model mana yang terbaik dan mengapa]

2. **Perbandingan dengan Baseline:**  
   [Jelaskan peningkatan performa dari baseline ke model lainnya]

3. **Trade-off:**  
   [Jelaskan trade-off antara performa vs kompleksitas vs waktu training]

4. **Error Analysis:**  
   [Jelaskan jenis kesalahan yang sering terjadi, kasus yang sulit diprediksi]

5. **Overfitting/Underfitting & Generalization Gap:**  
   [Bandingkan performa train vs validation vs test; analisis apakah model overfitting atau underfitting]

6. **Kesesuaian Inductive Bias:**  
   [Apakah asumsi tiap model (Bab 6.x.2) terbukti sesuai dengan data? Jelaskan dengan bukti hasil]

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Jelaskan minimal **satu** iterasi perbaikan berdasarkan hasil evaluasi:

| Temuan dari Evaluasi [P]               | Tahap yang Diperbaiki | Tindakan                                 | Dampak pada Metrik |
| -------------------------------------- | --------------------- | ---------------------------------------- | ------------------ |
| [misal: recall kelas minoritas rendah] | [L] data              | [misal: class weight / SMOTE]            | [ ... ]            |
| [misal: gap train-val besar]           | [O] optimasi          | [misal: tambah dropout, early stopping]  | [ ... ]            |
| [misal: model terlalu sederhana]       | [M] desain            | [misal: tambah layer / ganti arsitektur] | [ ... ]            |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
[Sebutkan model terbaik berdasarkan evaluasi]

**Alasan:**  
[Jelaskan mengapa model tersebut lebih unggul]

**Pencapaian Goals:**  
[Apakah goals di Section 3.3 tercapai? Jelaskan]

### 8.2 Key Insights

**Insight dari Data:**

- [Insight 1]
- [Insight 2]
- [Insight 3]

**Insight dari Modeling:**

- [Insight 1]
- [Insight 2]

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap                      | Keputusan Kunci | Pelajaran |
| -------------------------- | --------------- | --------- |
| **L** – Learning Problem   | [ ... ]         | [ ... ]   |
| **M** – Model Design       | [ ... ]         | [ ... ]   |
| **O** – Optimization       | [ ... ]         | [ ... ]   |
| **P** – Predict & Evaluate | [ ... ]         | [ ... ]   |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
[Jelaskan bagaimana proyek ini dapat digunakan di dunia nyata]

**Kontribusi terhadap SDGs:**  
[Jelaskan secara jujur dan terukur bagaimana hasil proyek mendukung target SDG yang dipilih (Bab 2.2), serta keterbatasan kontribusinya]

**Pembelajaran yang didapat:**  
[Jelaskan apa yang Anda pelajari dari proyek ini]

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**

- [ ] Mengumpulkan lebih banyak data
- [ ] Menambah variasi data
- [ ] Feature engineering lebih lanjut

**Model:**

- [ ] Mencoba arsitektur DL yang lebih kompleks
- [ ] Hyperparameter tuning lebih ekstensif
- [ ] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**

- [ ] Membuat API (Flask/FastAPI)
- [ ] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**

- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [URL GitHub Anda]

**Repository harus berisi:**

- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**

```
project/
├── data/                 # [L] dataset (jangan upload jika besar)
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb      # [L]
│   ├── 02_data_preparation.ipynb          # [L]
│   ├── 03_model_design_baseline_ml.ipynb  # [M]
│   ├── 04_deep_learning_optimization.ipynb# [M+O]
│   └── 05_evaluation_comparison.ipynb     # [P]
├── src/                  # script modular
├── models/               # model tersimpan
├── reports/figures/
├── requirements.txt
└── README.md
```

### 10.2 Environment & Dependencies

**Python Version:** [3.8 / 3.9 / 3.10 / 3.11]

**Main Libraries & Versions:**

```
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2

# Deep Learning Framework (pilih salah satu)
tensorflow==2.14.0  # atau
torch==2.1.0        # PyTorch

# Additional libraries (sesuaikan)
xgboost==1.7.6
lightgbm==4.0.0
opencv-python==4.8.0  # untuk computer vision
nltk==3.8.1           # untuk NLP
transformers==4.30.0  # untuk BERT, dll
```

### 10.3 Reproducibility Checklist

- [ ] Random seed ditetapkan (misal 42) di semua library
- [ ] Notebook dapat dijalankan ulang dari awal sampai akhir
- [ ] Test set tidak dipakai saat training/tuning
- [ ] Versi library tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.

| Minggu | Fokus Lifecycle            | Aktivitas                                                                                                                                               | Deliverable / Checkpoint                                                                     |
| ------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| **1**  | **L** – Learning Problem   | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2**  | **L** – Data               | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5)                                                                         | Notebook data preparation + repo GitHub dibuat                                               |
| **3**  | **M** – Model Design       | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2)                                     | Hasil baseline & advanced pada validation set. **Checkpoint 2**                              |
| **4**  | **M → O**                  | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5)                                                 | Model DL berjalan end-to-end (training awal)                                                 |
| **5**  | **O** – Optimization       | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7)                           | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3**                           |
| **6**  | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10)                               | Laporan final + GitHub + video + presentasi                                                  |

**Catatan untuk dosen:**

- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen                                                                          | Tahap | Bobot    |
| --------------------------------------------------------------------------------- | ----- | -------- |
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2)                    | L     | 10%      |
| Problem formulation (target, objective, data), latar belakang & referensi         | L     | 10%      |
| Data understanding & data preparation (tanpa data leakage)                        | L     | 10%      |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias   | M     | 15%      |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric             | M + O | 15%      |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen        | O     | 10%      |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P     | 20%      |
| Reproducibility: GitHub, README, requirements, struktur folder                    | –     | 5%       |
| Video pembahasan & kualitas penulisan laporan                                     | –     | 5%       |
| **Total**                                                                         |       | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**

- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia)                                   | Contoh arah ide ML (inspirasi)                                                  |
| --- | -------------------------------------------------- | ------------------------------------------------------------------------------- |
| 1   | Tanpa Kemiskinan                                   | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular)          |
| 2   | Tanpa Kelaparan                                    | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular)       |
| 3   | Kehidupan Sehat dan Sejahtera                      | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes    |
| 4   | Pendidikan Berkualitas                             | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5   | Kesetaraan Gender                                  | Deteksi ujaran kebencian atau bias gender pada teks                             |
| 6   | Air Bersih dan Sanitasi Layak                      | Prediksi kelayakan/kualitas air minum (tabular)                                 |
| 7   | Energi Bersih dan Terjangkau                       | Forecasting konsumsi atau produksi energi (time series)                         |
| 8   | Pekerjaan Layak dan Pertumbuhan Ekonomi            | Klasifikasi lowongan kerja atau prediksi pengangguran                           |
| 9   | Industri, Inovasi, dan Infrastruktur               | Deteksi kerusakan jalan (image); predictive maintenance                         |
| 10  | Berkurangnya Kesenjangan                           | Pengenalan bahasa isyarat (image); analisis akses layanan publik                |
| 11  | Kota dan Permukiman yang Berkelanjutan             | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas                    |
| 12  | Konsumsi dan Produksi yang Bertanggung Jawab       | Klasifikasi jenis sampah (image); prediksi limbah makanan                       |
| 13  | Penanganan Perubahan Iklim                         | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan               |
| 14  | Ekosistem Lautan                                   | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang     |
| 15  | Ekosistem Daratan                                  | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra                 |
| 16  | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud                                |
| 17  | Kemitraan untuk Mencapai Tujuan                    | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah           |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen                                                 | Isian Mahasiswa |
| -------------------------------------------------------- | --------------- |
| Nama / NIM                                               | [ ... ]         |
| Judul ide                                                | [ ... ]         |
| SDG & target yang dipilih                                | [ ... ]         |
| Masalah nyata yang diangkat                              | [ ... ]         |
| Tugas ML (Target & jenis tugas)                          | [ ... ]         |
| Objective & metrik utama                                 | [ ... ]         |
| Dataset (sumber, URL, ukuran, jenis data)                | [ ... ]         |
| Rencana tiga model (baseline / advanced / deep learning) | [ ... ]         |
| Risiko & pertimbangan etika (bias, privasi)              | [ ... ]         |
| Referensi awal (minimal 2)                               | [ ... ]         |

**Kriteria persetujuan dosen:**

- [ ] Ide berasal dari mahasiswa dan tidak duplikat
- [ ] Selaras jelas dengan satu SDG dan targetnya
- [ ] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [ ] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [ ] Layak untuk tiga model termasuk deep learning dalam 6 minggu
