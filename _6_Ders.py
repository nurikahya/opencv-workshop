import cv2
import numpy as np


def histogram_ciz(gri, genislik=256, yukseklik=200, renk=(80, 220, 255)):
    hist = cv2.calcHist([gri], [0], None, [256], [0, 256]).ravel()
    hist = cv2.normalize(hist, None, 0, yukseklik - 10, cv2.NORM_MINMAX).ravel()

    tuval = np.zeros((yukseklik, genislik, 3), dtype=np.uint8)
    tuval[:] = (28, 24, 20)

    for i in range(0, genislik, 64):
        cv2.line(tuval, (i, 0), (i, yukseklik), (55, 50, 45), 1)

    bin_gen = genislik / 256.0
    for i in range(256):
        deger = int(hist[i])
        x = int(i * bin_gen)
        cv2.line(tuval, (x, yukseklik), (x, yukseklik - deger), renk, 1)

    cv2.rectangle(tuval, (0, 0), (genislik - 1, yukseklik - 1), (90, 85, 80), 1)
    return tuval


def histogram_yorumla(gri):
    ort = gri.mean()
    std = gri.std()
    

    if ort < 70:
        teshis = "KARANLIK - az pozlanmis"
    elif ort > 185:
        teshis = "PARLAK - yanmis olabilir"
    elif std < 40:
        teshis = "DUSUK KONTRAST - puslu"
    else:
        teshis = "IYI POZLANMIS"

    return teshis, ort, std


def ornek_uret(tip):
    temel = np.zeros((240, 320), dtype=np.uint8)
    for y in range(240):
        temel[y, :] = np.linspace(30, 220, 320).astype(np.uint8)
    cv2.circle(temel, (160, 120), 55, 240, -1)
    cv2.rectangle(temel, (20, 20), (90, 90), 15, -1)

    if tip == "karanlik":
        return cv2.convertScaleAbs(temel, alpha=0.35, beta=0)
    if tip == "parlak":
        return cv2.convertScaleAbs(temel, alpha=0.5, beta=140)
    if tip == "dusuk_kontrast":
        return cv2.convertScaleAbs(temel, alpha=0.30, beta=95)
    return temel


if __name__ == "__main__":
    print("=" * 62)
    print(" HİSTOGRAM TEŞHİSİ")
    print("=" * 62)

    paneller = []
    for tip in ["karanlik", "dusuk_kontrast", "normal", "parlak"]:
        gri = ornek_uret(tip)
        teshis, ort, std = histogram_yorumla(gri)
        print(f"  {tip:16} ->  ortalama={ort:6.1f}  std={std:5.1f}   {teshis}")

        gri3 = cv2.cvtColor(cv2.resize(gri, (256, 200)), cv2.COLOR_GRAY2BGR)
        cv2.putText(gri3, tip, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2)

        hist_gorsel = histogram_ciz(gri)
        cv2.putText(hist_gorsel, teshis, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (200, 255, 200), 1)

        paneller.append(np.vstack([gri3, hist_gorsel]))

    panel = np.hstack(paneller)
    print("\n[i] Üst sıra: görüntü   |   Alt sıra: histogramı")
    print("[i] Kapatmak için herhangi bir tuşa basın.")
    cv2.imshow("3. Ders - Histogram Analizi", panel)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
