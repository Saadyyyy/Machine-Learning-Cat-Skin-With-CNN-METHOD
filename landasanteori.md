# Landasan Teori

Landasan teori merupakan elemen penting yang berfungsi sebagai dasar dalam penelitian ini. Teori-teori yang disajikan bertujuan untuk memberikan pemahaman konseptual yang mendukung analisis serta pembahasan yang akan dilakukan pada bab-bab berikutnya. Penyusunan landasan teori dilakukan secara sistematis agar dapat memperjelas keterkaitan antara konsep yang digunakan dengan permasalahan yang diangkat dalam penelitian ini. Dalam bagian ini, berbagai teori yang relevan akan diuraikan berdasarkan literatur dan referensi yang kredibel, sehingga dapat memberikan dasar yang kuat bagi penelitian. Penyajian teori diharapkan dapat membantu pembaca dalam memahami konsep utama serta bagaimana teori-teori tersebut diterapkan dalam konteks penelitian ini. Melalui pemaparan landasan teori yang komprehensif, penelitian ini diharapkan memiliki fondasi yang kokoh dalam menjawab permasalahan yang diangkat serta memberikan kontribusi yang signifikan dalam bidang terkait.

## 1. Pengolahan Citra Digital
Pengolahan citra digital adalah serangkaian proses sistematis untuk memperoleh, meningkatkan, menganalisis, dan menafsirkan informasi visual dari gambar yang direpresentasikan secara digital. Citra digital umumnya direpresentasikan sebagai matriks piksel dengan kanal warna (misalnya RGB) dan intensitas bernilai 0–255. Melalui pengolahan citra, kualitas visual dapat ditingkatkan, artefak dapat dikurangi, dan struktur objek yang relevan dapat dipisahkan dari latar sehingga memudahkan tahap analisis berikutnya—baik untuk kebutuhan diagnosis, pengenalan pola, maupun pengambilan keputusan berbasis data.

Dalam konteks aplikasi deteksi penyakit pada daun atau kulit kucing, pengolahan citra digital berperan penting sebagai landasan yang memastikan data masukan konsisten dan informatif bagi model pembelajaran mesin. Tahap-tahap umum mencakup penyeragaman ukuran citra (resize), konversi format warna (misalnya ke RGB), normalisasi intensitas, serta teknik peningkatan kualitas seperti pengurangan noise. Dengan pra-pemrosesan yang baik, variansi yang tidak relevan akibat perbedaan resolusi, pencahayaan, atau sudut pengambilan gambar dapat diminimalkan sehingga fitur yang dipelajari model menjadi lebih stabil dan representatif.

Peran dan tahapan kunci pengolahan citra dapat dijabarkan sebagai berikut:
1. Akuisisi dan Representasi: proses memperoleh citra dari kamera/sensor dan menyimpannya dalam format digital yang sesuai; termasuk pemilihan ruang warna (RGB, HSV) dan resolusi yang memadai.
2. Pra-Pemrosesan dan Peningkatan Kualitas: mencakup resize, normalisasi/penyelarasan skala piksel, penyesuaian kontras, serta teknik reduksi noise untuk meningkatkan rasio signal terhadap noise pada citra.
3. Segmentasi dan Deteksi Objek: memisahkan objek yang relevan (misalnya area daun atau lesi pada kulit) dari latar; pada tugas multi-objek dapat dilanjutkan dengan deteksi (bounding box) sebelum klasifikasi per-objek.
4. Ekstraksi Fitur dan Deskripsi: mengekstrak fitur visual (tekstur, tepi, bentuk) yang menjadi representasi kompak dari citra; pada pendekatan modern, CNN belajar fitur secara end-to-end langsung dari data.
5. Normalisasi dan Standardisasi Input Model: memastikan distribusi nilai piksel seragam agar proses inferensi lebih stabil dan reproducible di berbagai kondisi pengambilan data.
6. Evaluasi dan Validasi Hasil: menilai dampak pra-pemrosesan terhadap akurasi, konsistensi, dan keandalan sistem, serta menyesuaikan pipeline bila ditemukan degradasi performa.

Dengan demikian, pengolahan citra digital tidak hanya berfungsi sebagai tahap awal yang “membersihkan” data, tetapi juga sebagai mekanisme penyiapan representasi visual yang sesuai dengan kebutuhan analisis. Pendekatan yang tepat pada tahap ini menjadi faktor penentu keberhasilan sistem deteksi/klasifikasi dalam menghasilkan estimasi yang akurat dan dapat diandalkan.

## 2. Machine Learning and Artificial Neural Networks
- Pembelajaran mesin (machine learning) memodelkan hubungan antara input dan output berdasarkan data contoh (data berlabel dalam pembelajaran terawasi).
- Jaringan saraf tiruan (artificial neural networks, ANN) menyusun unit komputasi non-linear dalam beberapa lapisan (layers) untuk memetakan fitur ke target.
- Pelatihan dilakukan dengan meminimalkan fungsi kerugian (loss function) menggunakan optimisasi berbasis gradien (misalnya Stochastic Gradient Descent, Adam).
- Dataset biasanya dibagi menjadi set latih, validasi, dan uji untuk mengukur generalisasi model dan mencegah overfitting.

## 3. Convolutional Neural Networks (CNN)
- CNN dirancang khusus untuk data citra dengan operasi konvolusi (convolution) sebagai inti ekstraksi fitur lokal seperti tepi, tekstur, dan pola.
- Blok umum CNN mencakup konvolusi, aktivasi non-linear (misalnya ReLU), normalisasi (Batch Normalization), dan pooling (MaxPooling) untuk mereduksi dimensi spasial.
- Fitur tingkat tinggi biasanya diringkas melalui GlobalAveragePooling sebelum diproyeksikan ke ruang kelas menggunakan lapisan Dense dengan aktivasi softmax.
- Fungsi kerugian yang lazim digunakan adalah (Sparse) Categorical Cross-Entropy untuk klasifikasi multi-kelas; probabilitas keluaran softmax dapat dianalisis sebagai “top-k” untuk memberikan kandidat prediksi terbaik.

## 4. Transfer Learning dan Fine-Tuning
- Transfer learning memanfaatkan model pra-latih (misalnya MobileNetV2 yang dilatih pada ImageNet) sebagai ekstraktor fitur umum, kemudian disesuaikan (fine-tune) pada domain spesifik.
- Praktik fine-tuning: membekukan sebagian layer awal (agar fitur generik tetap stabil) dan membuka (unfreeze) layer atas untuk menyesuaikan fitur pada dataset target; laju belajar (learning rate) biasanya diperkecil saat fine-tuning.
- Pendekatan ini efektif untuk dataset berukuran terbatas karena mengurangi kebutuhan pelatihan dari nol dan meningkatkan generalisasi.

## 5. Augmentasi Data
- Augmentasi menghasilkan variasi sintetik dari citra latih (flip horizontal, rotasi ringan, zoom, perubahan kontras, translasi) guna meningkatkan keragaman data.
- Augmentasi membantu model menjadi lebih robust terhadap perubahan pose, skala, pencahayaan, dan sedikit occlusion, sehingga mengurangi overfitting.

## 6. Ketidakseimbangan Kelas (Class Imbalance)
- Ketidakseimbangan jumlah sampel per kelas dapat menyebabkan bias pada model; teknik *class weighting* menaikkan kontribusi loss dari kelas minoritas.
- Pendekatan lain termasuk oversampling atau undersampling, namun *class weighting* sering praktis untuk CNN modern karena integrasi langsung pada fungsi pelatihan.

## 7. Evaluasi Model
- Metrik utama: akurasi (accuracy) mengukur proporsi prediksi benar, sedangkan metrik per-kelas (precision, recall, F1) memberi gambaran detail performa tiap kelas.
- *Confusion matrix* menampilkan distribusi benar/salah per-kelas untuk mengidentifikasi pola kesalahan sistematik.
- Analisis *top-k probabilities* (misalnya top-3) membantu aplikasi yang menampilkan lebih dari satu kandidat diagnosis dengan tingkat keyakinan berbeda.

## 8. Deteksi Objek (YOLO)
- Deteksi objek bertujuan menemukan posisi (bounding box) dan kelas objek dalam satu citra secara end-to-end.
- Keluarga YOLO (You Only Look Once) dikenal akan kecepatan dan akurasi *near real-time*, berguna untuk aplikasi yang membutuhkan respons cepat di perangkat terbatas.
- Output detektor mencakup indeks kelas, skor kepercayaan (confidence), dan koordinat bounding box; ambang kepercayaan (misalnya 0.25) digunakan untuk menyaring deteksi lemah.
- Untuk kasus “multi-daun dalam satu citra”, pipeline umum adalah: deteksi daun → *crop* per bounding box → klasifikasi penyakit per *crop*. Ini memungkinkan klasifikasi granular pada beberapa objek sekaligus.

## 9. Arsitektur Sistem dan API
- Aplikasi disajikan sebagai layanan web (web service) menggunakan FastAPI, sehingga model dapat diakses oleh klien (aplikasi seluler/web) melalui HTTP.
- Desain RESTful memisahkan peran endpoint: input citra (unggah file), inferensi di server, dan respon JSON yang berisi label kelas, probabilitas, dan bila perlu informasi deteksi (bounding box).
- Endpoint tipikal:
  - `/predict` untuk klasifikasi satu gambar.
  - `/predict/batch` untuk klasifikasi beberapa gambar (misalnya 3–4 daun) dalam sekali kirim.
  - Endpoint deteksi objek (misalnya YOLO) bila diperlukan untuk menemukan objek target sebelum klasifikasi.
- Pemanfaatan variabel lingkungan (environment variables) memudahkan penggantian model/label tanpa mengubah kode aplikasi.

## 10. Keterbatasan dan Arah Pengembangan
- Kualitas dan keragaman dataset sangat memengaruhi performa; *domain shift* (perbedaan kondisi nyata dengan data latih) dapat menurunkan akurasi.
- Klasifikasi beberapa objek dalam satu citra memerlukan integrasi deteksi+klasifikasi per-ROI; jika saat ini menggunakan multi-file, pengembangan ke pipeline multi-objek akan meningkatkan utilitas di lapangan.
- Kalibrasi probabilitas (misalnya *temperature scaling*) dan metrik per-kelas diperlukan untuk monitoring reliabilitas.
- Arah lanjut: perluasan dataset, *fine-tuning* yang lebih dalam, eksplorasi arsitektur ringan untuk perangkat tepi (edge), serta integrasi MLOps (deployment, logging, model versioning).

## 11. Framework yang Digunakan
- FastAPI: kerangka kerja web Python untuk membangun layanan RESTful dengan dukungan OpenAPI/Swagger. Digunakan untuk menyajikan endpoint inferensi seperti `POST /predict`, `POST /predict/batch`, dan `POST /detect-cat`.
- Uvicorn (ASGI server): server ringan untuk menjalankan aplikasi FastAPI, mendukung mode pengembangan dengan reload otomatis.
- TensorFlow/Keras (`tf.keras`): pustaka pembelajaran mendalam untuk membangun dan melatih CNN. Mencakup lapisan konvolusi, BatchNorm, pooling, GlobalAveragePooling, Dense (softmax), serta augmentasi data. Model disimpan dalam format `.keras` dan dimuat saat startup layanan.
- Ultralytics YOLOv10: pustaka deteksi objek di atas PyTorch untuk menemukan objek dengan bounding box, kelas, dan tingkat kepercayaan. Mendukung pemuatan bobot lokal atau pra-latih melalui `from_pretrained`.
- PyTorch: backend yang digunakan oleh YOLO untuk pemrosesan tensor dan inferensi deteksi objek; kompatibilitas pemuatan bobot dijaga melalui pengaturan `torch.load`.
- NumPy: pustaka komputasi numerik untuk operasi seperti `argmax`, `argsort`, perhitungan statistik, dan manipulasi array dalam proses pelatihan serta inferensi.
- Pillow (PIL): pustaka pemrosesan gambar untuk membaca, mengonversi, dan memanipulasi citra (misalnya konversi ke RGB) sebelum diproses model.
- (Opsional) React Native/Expo: kerangka kerja aplikasi seluler yang dapat menjadi klien untuk berinteraksi dengan API (unggah gambar, menerima hasil inferensi) pada perangkat mobile.

## 12. Referensi (Umum)
- Goodfellow, Bengio, Courville. Deep Learning. MIT Press, 2016.
- Krizhevsky, Sutskever, Hinton. ImageNet Classification with Deep CNNs. NIPS, 2012.
- Ioffe, Szegedy. Batch Normalization. ICML, 2015.
- Kingma, Ba. Adam: A Method for Stochastic Optimization. ICLR, 2015.
- Sandler et al. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR, 2018.
- Redmon et al. YOLO: Real-Time Object Detection. CVPR, 2016.
- Dokumentasi resmi FastAPI dan Ultralytics (YOLO) untuk aspek implementasi layanan dan deteksi objek.
