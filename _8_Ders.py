import cv2
import numpy as np

from _6_Ders import histogram_ciz, histogram_yorumla

PENCERE = "3. Ders - Canli Histogram"
YEDEK_VIDEO = "veri/video/ornek.mp4"


def calistir(kaynak=0):
    kap = cv2.VideoCapture(kaynak)
    kamera_mi = isinstance(kaynak, int)

    if not kap.isOpened():
        print("[!] Kaynak açılamadı, yedek video deneniyor...")
        kap = cv2.VideoCapture(YEDEK_VIDEO)
        kamera_mi = False
        if not kap.isOpened():
            print("[!] Görüntü kaynağı yok.")
            return

    kip = "orijinal"
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    print("""
    ------------------------------------------------------
     KONTROLLER
       o : orijinal        g : germe
       e : esitleme        c : CLAHE
       q : cikis
    ------------------------------------------------------
    """)

    while True:
        ok, kare = kap.read()
        if not ok:
            if kamera_mi:
                print("[!] Kameradan kare alınamadı, çıkılıyor.")
                break
            kap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, kare = kap.read()
            if not ok:
                print("[!] Video okunamıyor, çıkılıyor.")
                break

        kare = cv2.resize(kare, (480, 360))
        if kamera_mi:
            kare = cv2.flip(kare, 1)

        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)

        if kip == "germe":
            islenmis = cv2.normalize(gri, None, 0, 255, cv2.NORM_MINMAX)
        elif kip == "esitleme":
            islenmis = cv2.equalizeHist(gri)
        elif kip == "clahe":
            islenmis = clahe.apply(gri)
        else:
            islenmis = gri

        teshis, ort, std = histogram_yorumla(islenmis)

        sol = cv2.cvtColor(islenmis, cv2.COLOR_GRAY2BGR)
        cv2.putText(sol, f"KIP: {kip.upper()}", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(sol, teshis, (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 255, 150), 2)
        cv2.putText(sol, f"ort={ort:.0f}  kontrast={std:.0f}", (10, 340),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 255), 2)

        hist = histogram_ciz(islenmis, genislik=360, yukseklik=360)
        cv2.putText(hist, "CANLI HISTOGRAM", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        cv2.imshow(PENCERE, np.hstack([sol, hist]))

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        elif tus == ord("o"):
            kip = "orijinal"
        elif tus == ord("g"):
            kip = "germe"
        elif tus == ord("e"):
            kip = "esitleme"
        elif tus == ord("c"):
            kip = "clahe"

        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break

    kap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    calistir(0)