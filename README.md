# OpenCV Görüntü İşleme Ders Notlarım

İYC Tech Workshop kapsamında katıldığım **OpenCV ile Bilgisayarlı Görüntü Uygulamaları** eğitiminde yazdığım kodlar ve kendi eklediğim açıklama notları.

## Kullandığım Araçlar
* Python & OpenCV (`cv2`)
* NumPy
* CustomTkinter & Pillow (masaüstü arayüz)
* Ultralytics YOLOv8 & ByteTrack (`lap`)
* VS Code

## Dosyalar
* `d00_ilk-kurulum.py` — Kurulum ve kütüphane testi
* `-1-ders.py` — Görüntü matrisleri ve renk uzayları
* `-2-ders.py` — Fotoğraf açma ve canlı kamera görüntüsü alma
* `_3_Ders.py` — Bölge kesme (ROI), bulanıklaştırma, döndürme ve zoom
* `_4_Ders.py` — Canlı kameraya filigran (logo) ekleme ve parlaklık ayarı
* `_5_Ders.py` — Kenar algılama ve işlenen görüntüyü video olarak kaydetme
* `_6_Ders.py` — Histogram analizi ve pozlama teşhisi (karanlık, parlak, düşük kontrast)
* `_7_Ders.py` — Kontrast iyileştirme yöntemleri (germe, histogram eşitleme, CLAHE ve LAB renk uzayı)
* `_8_Ders.py` — Canlı kamera/videoda anlık histogram analizi ve kontrast kipleri
* `_9_Ders.py` — Gürültü ekleme (Gaussian, tuz-biber), filtre karşılaştırması ve PSNR ölçümü
* `_10_ders.py` — Canlı gürültü temizleme (ortalama, Gauss, medyan, bilateral), keskinlik ve FPS ölçümü
* `_11_ders.py` — Kenar algılama: Gauss ön-yumuşatma, Sobel yönlü türevler ve Canny eşik karşılaştırması
* `_12_ders.py` — Eşikleme yöntemleri: sabit eşik, Otsu ve adaptif eşikleme (Gaussian/Mean)
* `_13_Ders.py` — Morfolojik işlemler (aşınma, genişleme, açma, kapama) ile maske temizleme
* `_14_Ders.py` — Canlı HSV renk maskesi, kaydırıcı (trackbar) ayarı, otomatik renk öğrenme ve morfoloji
* `_15_Ders.py` — Kontur tespiti, alan filtresi, sınırlayıcı kutu (bounding box) ve ağırlık merkezi (centroid)
* `_16_Ders.py` — Merkez tabanlı çoklu nesne takibi (ID atama), yörünge izi çizimi ve çizgi sayacı
* `_17_Ders.py` — CustomTkinter ile masaüstü görüntü işleme arayüzü (ROI şerit çizimi, parlaklık/kontrast, kayıt)
* `_18_Ders.py` — KVKK maskeleme: Haar Cascade yüz tespiti, plaka adayı bulma ve bulanıklaştırma/mozaik/kapatma
* `_19_Ders.py` — Su üstü hedef tespiti: HSV renk maskesi, MOG2 hareket maskesi ve kesişim tabanlı algılama
* `_20_ders.py` — Otonom karar destek sistemi: hedef takibi, yön komutu, hız/mesafe kestirimi, yasak bölge alarmı ve JSON telemetri
* `_21_ders.py` — YOLOv8 ile canlı nesne tespiti, güven eşiği deneyi ve model hız karşılaştırması
* `_22_ders.py` — YOLOv8 + ByteTrack ile gerçek zamanlı şerit bazlı araç sayımı, trafik yoğunluğu analizi ve JSON raporlama
