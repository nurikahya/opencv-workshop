import cv2
import numpy as np

from _6_Ders import histogram_ciz, ornek_uret


def germe(gri):
    return cv2.normalize(gri, None, 0, 255, cv2.NORM_MINMAX)


def esitleme(gri):
    return cv2.equalizeHist(gri)


def clahe_uygula(gri, limit=2.5, kare=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=limit, tileGridSize=kare)
    return clahe.apply(gri)


def renkli_clahe(bgr, limit=2.5, kare=(8, 8)):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=limit, tileGridSize=kare)
    l_yeni = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_yeni, a, b]), cv2.COLOR_LAB2BGR)


def renkli_yanlis_yol(bgr):
    b, g, r = cv2.split(bgr)
    return cv2.merge([cv2.equalizeHist(b),
                      cv2.equalizeHist(g),
                      cv2.equalizeHist(r)])


def zor_ornek_uret(gen=320, yuk=240):
    rng = np.random.default_rng(7)

    sahne = np.full((yuk, gen), 128, np.uint8)
    for _ in range(40):
        x = int(rng.integers(10, gen - 10))
        y = int(rng.integers(10, yuk - 10))
        r = int(rng.integers(6, 18))
        cv2.circle(sahne, (x, y), r, int(rng.choice([95, 165])), -1)
    cv2.putText(sahne, "SOL", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 165, 3)
    cv2.putText(sahne, "SAG", (200, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 95, 3)

    isik = np.tile(np.linspace(0.10, 1.45, gen, dtype=np.float32), (yuk, 1))
    gri = np.clip(sahne * isik, 0, 255).astype(np.uint8)

    cv2.circle(gri, (285, 35), 12, 255, -1)
    return gri


def lokal_kontrast(gri, pencere=15):
    f = gri.astype(np.float32)
    ort = cv2.blur(f, (pencere, pencere))
    ort_kare = cv2.blur(f * f, (pencere, pencere))
    varyans = np.maximum(ort_kare - ort * ort, 0)
    return float(np.sqrt(varyans).mean())


def sutun(gri, baslik):
    ust = cv2.cvtColor(cv2.resize(gri, (256, 200)), cv2.COLOR_GRAY2BGR)
    cv2.putText(ust, baslik, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 2)
    return np.vstack([ust, histogram_ciz(gri)])


def deney(gri, pencere_adi, baslik):
    sonuclar = [
        ("1. ORIJINAL", gri),
        ("2. GERME", germe(gri)),
        ("3. ESITLEME", esitleme(gri)),
        ("4. CLAHE", clahe_uygula(gri)),
    ]

    print("=" * 66)
    print(f" {baslik}")
    print("=" * 66)
    for ad, g in sonuclar:
        print(f"  {ad:12} ->  ortalama={g.mean():6.1f}   "
              f"global std={g.std():5.1f}   yerel kontrast={lokal_kontrast(g):5.1f}")

    panel = np.hstack([sutun(g, ad) for ad, g in sonuclar])
    cv2.imshow(pencere_adi, panel)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    deney(ornek_uret("dusuk_kontrast"),
          "Deney A - Duzgun isik, dusuk kontrast",
          "DENEY A : DÜZGÜN IŞIK, DÜŞÜK KONTRAST")
    print("\n[i] Basit durumda GERME bile yeterli. CLAHE burada pek")
    print("    fark yaratmaz; çünkü düzeltilecek LOKAL bir sorun yok.")
    print("[i] Kapatmak için herhangi bir tuşa basın.\n")

    deney(zor_ornek_uret(),
          "Deney B - Dengesiz isik + yansima",
          "DENEY B : DENGESİZ IŞIK + GÜNEŞ YANSIMASI")
    
    print("\n[i] GERME: yansıma yüzünden max zaten 255 -> neredeyse değişmez.")
    print("[i] ESITLEME: global std en yüksek, ama sağ taraf yanar,")
    print("    sol taraf karanlıkta kalır.")
    print("[i] CLAHE: global std düşük görünebilir, ama YEREL kontrast")
    print("    en yüksek: iki taraftaki detay da okunur.")
    print("[i] Ders: tek bir sayıya (global std) körü körüne güvenmeyin!\n")

    renkli = cv2.imread("veri/resim/ornek.jpg")
    if renkli is None:
        renkli = cv2.applyColorMap(zor_ornek_uret(), cv2.COLORMAP_OCEAN)
    renkli = cv2.resize(renkli, (320, 240))

    kiyas = np.hstack([renkli, renkli_yanlis_yol(renkli), renkli_clahe(renkli)])
    for metin, x in [("ORIJINAL", 10), ("YANLIS: BGR esitleme", 330),
                     ("DOGRU: LAB + CLAHE", 650)]:
        cv2.putText(kiyas, metin, (x, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 2)

    print("[i] Ortadaki panelde renklerin nasıl bozulduğuna dikkat edin.")
    cv2.imshow("Renkli goruntude dogru ve yanlis yol", kiyas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
