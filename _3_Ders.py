import cv2 # opencv görüntü işleme kütüphanesini projeye dahil eder
import numpy as np # Görüntüleri sayısal matris olarak işlemek için NumPy kütüphanesini ekler 


def test_gorseli(): # Hazır fotoğraf bulunmazsa sıfırdan test resmi çizecek görevi başlatır 
    g = np.full((360, 480, 3), 25, dtype=np.uint8) # 360x480 boyutunda koyu gri boş bir tuval oluşturur 
    for i in range(0, 480, 40):# range(start, stop, step) soldan sağa 40 piksel aralıklarla ilerleyen bir döngü kurar 
        cv2.line(g, (i, 0), (i, 360), (60, 60, 60), 1) #  Tuval üzerine dikey kılavuz çizgileri çizer 
    for i in range(0, 360, 40): # Yukarıdan aşağı 40 piksel aralıklarla ilerleyen bir döngü kurar 
        cv2.line(g, (0, i), (480, i), (60, 60, 60), 1) # Tuval üzerine yatay kılavuz çizgileri çizer
    cv2.rectangle(g, (140, 100), (340, 260), (0, 255, 0), -1) # Ortaya içi dolu yeşil bir dikdörtgen çizer 
    cv2.circle(g, (240, 180), 55, (230, 60, 60), -1) # Dikdörtgenin merkezine içi dolu mavi bir daire çizer 
    cv2.putText(g, "ROI", (196, 192), cv2.FONT_HERSHEY_SIMPLEX, #Dairenin ortasında "ROI" yazısını başlatır 
                1.1, (255, 255, 255), 3) # Yazının boyutunu, beyaz rengini ve kalınlığını ayarlar 
    return g # Çizilen bu test görselini kullanmak üzere dışarı aktarır 


gorsel = cv2.imread("veri/resim/ornek.jpg") # Belirtilen klasördeki örnek fotoğrafı okumaya çalışır 
if gorsel is None:# Eğer fotoğraf bulunmazsa veya boş gelirse kontrol eder 
    gorsel = test_gorseli()# Fotoğraf yerine yukarıda hazırlanan test görselini atar 
gorsel = cv2.resize(gorsel, (480, 360)) # Görüntünün boyutunu 480 genişlik ve 360 yüksekliğinde sabitletr
h, w = gorsel.shape[:2] # Görüntünün yükseklik (h) ve genişlik (w) değerlerini değişkenlere alır 

x1, y1, x2, y2 = 120, 80, 360, 280 # Kesilecek bölgenin sol-üst (x1, y1) ve sağ-alt (x2, y2) köşe koordinatlarını belirler
roi = gorsel[y1:y2, x1:x2] # Ana görüntüden sadece belirlenen bu dikdörtgen alanı kesip ayrı bir parça olarak alır

roi_gosterim = gorsel.copy() # Orijinal resmi bozmamak için üzerine çizim yapılacak temiz bir kopyasını oluşturur
cv2.rectangle(roi_gosterim, (x1, y1), (x2, y2), (0, 255, 0), 2) # Kopya resmin üzerine seçilen bölgeyi gösteren yeşil çerçeve çizer
cv2.putText(roi_gosterim, "ROI", (x1, y1 - 8), # Çerçevenin hemen üstüne "ROI" etiketini başlatır
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2) # Yazının yazı tipini, boyutunu, yeşil rengini ve kalınlığını ayarlar

print("Orijinal boyut :", gorsel.shape)  # Tüm resmin piksel boyutlarını alt ekrana (terminale) yazdırır
print("ROI boyutu     :", roi.shape) # Kesilen küçük ROI parçasının piksel boyutlarını alt ekrana yazdırır 

roi_islenmis = gorsel.copy() # Bulanıklaştırma işlemi için orijinal resmin ikinci bir temiz kopyasını oluşturur
roi_islenmis[y1:y2, x1:x2] = cv2.GaussianBlur( # Seçili kutunun içini bulanıklaştırıp tekrar aynı yerine yapıştırmayı başlatır
    roi_islenmis[y1:y2, x1:x2], (91, 91), 0) # Bulanıklaştırılacak alanı ve (51, 51) değerleriyle bulanıklık şiddetini belirler

merkez = (w // 2, h // 2)  # Görüntünün genişlik ve yüksekliğini ikiye bölerek tam orta noktasını bulur
ACI = 180 # Görüntünün kaç derece döndürüleceğini belirler 
OLCEK = 1.0 # Döndürme sırasında görüntünün boyut oranını (1.0 = aynı boyut) korur

M = cv2.getRotationMatrix2D(merkez, ACI, OLCEK) # Merkez, açı ve ölçek bilgilerine göre döndürme hesabını hazırlar
dondurulmus = cv2.warpAffine(gorsel, M, (w, h),# Hazırlanan hesabı orijinal görüntüye uygulayıp resmi döndürür
                             borderValue=(20, 20, 20)) # Döndürme sonrası kenarlarda kalan boşlukları koyu gri yapar
cv2.putText(dondurulmus, str(ACI) + " derece", (10, 28),# Döndürülen resmin sol üst köşesine açı bilgisini yazar
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2) # Yazının tipini, boyutunu, sarı rengini ve kalınlığını ayarlar


def dijital_zoom(kare, kat=2.0): # Görüntüyü istenen kat kadar yakınlaştıracak görevi tanımlar
    yuk, gen = kare.shape[:2] # Gelen görüntünün yükseklik ve genişlik değerlerini alır
    yeni_g, yeni_y = int(gen / kat), int(yuk / kat) # Yakınlaştırma katına göre kırpılacak yeni boyutları hesaplar
    x0 = (gen - yeni_g) // 2 # Kırpma işleminin tam ortadan başlaması için sol kenar boşluğunu bulur
    y0 = (yuk - yeni_y) // 2 # Kırpma işleminin tam ortadan başlaması için üst kenar boşluğunu bulur
    kirpik = kare[y0:y0 + yeni_y, x0:x0 + yeni_g] # Görüntünün tam merkezindeki küçük alanı kesip alır
    return cv2.resize(kirpik, (gen, yuk), interpolation=cv2.INTER_LINEAR) # Kesilen küçük parçayı tekrar tam ekran boyutuna büyütür


zoomlu = dijital_zoom(gorsel, 4.0) # Ana görüntüye 2 kat dijital yakınlaştırma uygular
cv2.putText(zoomlu, "4x dijital zoom", (10, 28),# Yakınlaştırılan resmin sol üstüne bilgi notu ekle
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2) # Yazının tipini, boyutunu, sarı rengini ve kalınlığını ayarlar

ust = np.hstack([roi_gosterim, roi_islenmis]) # İlk iki görüntüyü yan yana yapıştırarak üst sırayı oluşturur
alt = np.hstack([dondurulmus, zoomlu]) # Diğer iki görüntüyü yan yana yapıştırarak alt sırayı oluşturur
panel = np.vstack([alt, ust]) # Üst ve alt sıraları alt alta birleştirerek 4'lü tek bir ekran yapar

for metin, konum in [("1. ROI secimi", (10, h - 12)), # 1. kutunun alt başlığını ve konumunu listeden alır
                     ("2. Sadece ROI bulanik", (w + 10, h - 12)), # 2. kutunun alt başlığını ve konumunu listeden alır
                     ("3. Dondurme", (10, 2 * h - 12)),# 3. kutunun alt başlığını ve konumunu listeden alır
                     ("4. Dijital zoom", (w + 10, 2 * h - 12))]: # 4. kutunun alt başlığını ve konumunu listeden alır
    cv2.putText(panel, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, # Döngüden gelen her başlığı ilgili kutunun altına yazar
                0.55, (255, 255, 255), 2) # Başlıkların boyutunu, beyaz rengini ve kalınlığını ayarlar

cv2.imshow("2. Ders - ROI, Dondurme, Zoom", panel) # Oluşturulan 4 bölmeli ana paneli ekranda açar
print("\n[i] Kapatmak için herhangi bir tuşa basın.")# Alt ekrana pencerenin nasıl kapatılacağını yazdırır
cv2.waitKey(0) # Klavyeden herhangi bir tuşa basılana kadar pencereyi açık tutar
cv2.destroyAllWindows() # Tuşa basıldığında açık kalan tüm görüntü pencerelerini kapatır