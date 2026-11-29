import os

import cv2
import numpy as np


def islem_uygula(kare):  # Her bir video karesine yeşil kenar algılama efekti uygulayan fonksiyon
    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)  # Renkli görüntüyü tek kanallı gri tona (siyah-beyaz) çevirir
    gri = cv2.GaussianBlur(gri, (5, 5), 0)  # Kenar tespitini bozan ufak parazitleri yumuşatarak temizler
    kenar = cv2.Canny(gri, 80, 160)  # Canny algoritmasıyla nesnelerin dış hatlarını (kenarlarını) çıkarır

    renkli_kenar = np.zeros_like(kare)  # Orijinal kareyle aynı boyutta boş siyah bir katman oluşturur
    renkli_kenar[:, :, 1] = kenar  # Bulunan kenar çizgilerini yeşil renk kanalına (BGR -> 1. kanal) yerleştirir

    return cv2.addWeighted(kare, 0.85, renkli_kenar, 0.9, 0)  # Orijinal görüntü ile yeşil kenarları üst üste bindirir


def kaydet(kaynak=0, sure_sn=10, cikti="ciktilar/islenmis_video.mp4"):  # İşlenen görüntüyü belirli süre boyunca MP4 olarak kaydeder
    kap = cv2.VideoCapture(kaynak)
    if not kap.isOpened():
        print("[!] Kaynak açılamadı, video dosyası deneniyor...")
        kap = cv2.VideoCapture("veri/video/ornek.mp4")
        if not kap.isOpened():
            print("[!] Hiçbir görüntü kaynağı bulunamadı.")
            return

    genislik = int(kap.get(cv2.CAP_PROP_FRAME_WIDTH))  # Kamera veya videonun kare genişliğini otomatik okur
    yukseklik = int(kap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # Kamera veya videonun kare yüksekliğini otomatik okur
    fps = kap.get(cv2.CAP_PROP_FPS)  # Saniyedeki kare sayısını (FPS) okur
    if not fps or fps <= 1:
        fps = 20.0  # Kamera FPS değeri vermezse varsayılan olarak saniyede 20 kare ayarlar

    os.makedirs(os.path.dirname(cikti), exist_ok=True)  # Çıktı klasörü yoksa otomatik oluşturur

    kodek = cv2.VideoWriter_fourcc(*"mp4v")  # MP4 formatı için video sıkıştırma kodunu (codec) belirler
    yazici = cv2.VideoWriter(cikti, kodek, fps, (genislik, yukseklik))  # Kareleri video dosyasına yazacak kaydediciyi başlatır

    if not yazici.isOpened():
        print("[!] Yazıcı açılamadı. 'XVID' + .avi deneyin.")
        kap.release()
        return

    hedef_kare = int(fps * sure_sn)  # Toplam kaç kare kaydedileceğini hesaplar (FPS x saniye)
    print("\n    ------------------------------------------------------\n"
          + "     KAYIT BAŞLIYOR\n"
          + "       Çözünürlük : " + str(genislik) + " x " + str(yukseklik) + "\n"
          + "       FPS        : " + format(fps, ".1f") + "\n"
          + "       Süre       : ~" + str(sure_sn) + " sn  ("
          + str(hedef_kare) + " kare)\n"
          + "       Dosya      : " + cikti + "\n"
          + "       'q' ile erken bitirebilirsiniz.\n"
          + "    ------------------------------------------------------\n")

    sayac = 0
    while sayac < hedef_kare:  # Hedeflenen kare sayısına ulaşana kadar kayıt döngüsünü sürdürür
        ok, kare = kap.read()
        if not ok:
            break

        islenmis = islem_uygula(kare)  # Yakalanan her kareye yeşil kenar çizimi efektini uygular

        cv2.circle(islenmis, (genislik - 34, 30), 10, (0, 0, 255), -1)  # Sağ üst köşeye kırmızı kayıt noktası çizer
        cv2.putText(islenmis, "REC", (genislik - 100, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        yazici.write(islenmis)  # Efekt uygulanmış kareyi video dosyasının içine yazar
        sayac += 1

        oran = sayac / hedef_kare
        dolu = int(oran * 30)
        print("\r  [" + "#" * dolu + "." * (30 - dolu) + "] "
              + format(oran * 100, "5.1f") + "%",
              end="", flush=True)  # Alt ekranda (terminalde) canlı ilerleme yüzdesi gösterir

        cv2.imshow("Kayit ediliyor... ('q' ile bitir)", islenmis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    kap.release()
    yazici.release()  # Video dosyasını mühürleyip kapatır (çağrılmazsa dosya bozuk kaydedilir)
    cv2.destroyAllWindows()

    boyut_mb = os.path.getsize(cikti) / (1024 * 1024)  # Kaydedilen videonun disk boyutunu MB cinsinden hesaplar
    print("\n\n  [✓] Tamamlandı: " + cikti + "  ("
          + format(boyut_mb, ".2f") + " MB, " + str(sayac) + " kare)")


if __name__ == "__main__":
    kaydet(kaynak=0, sure_sn=10)