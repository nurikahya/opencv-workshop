import cv2
import numpy as np

YOL = "images.jpg"

gorsel = cv2.imread(YOL)

if gorsel is None:
    print("Görsel Dosyası Boş Geldi, Lütfen Ayarlamayı Yapın")
    gorsel = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.rectangle(gorsel,(50, 50), (350, 250), (0, 165, 255), -1)
    cv2.circle(gorsel, (200, 150), 60, (255, 0, 0)) #mavi

    # Resmin Künyesini elde etme 

yukseklik, genislik, kanal = gorsel.shape

print("Gorselin BOyutları", gorsel.shape)
print("Gorselin Yuksekliği", yukseklik)
print("Gorselin genisliği", genislik)
print("Gorselin Kanal", kanal)

cv2.imshow("1. Gorsel", gorsel)
cv2.waitKey(0)
cv2.destroyAllWindows()


