# Ders 15: Kontur bulma, alan filtresi, sınırlayıcı kutu (bounding box) ve ağırlık merkezi (centroid)
import cv2
import numpy as np


# Örnek resim yoksa geometrik nesneler ve rastgele gürültü içeren yapay sahne üretir
def sahne_uret():
    g = np.full((360, 520, 3), 30, dtype=np.uint8)

    cv2.rectangle(g, (60, 70), (190, 200), (80, 200, 90), -1)
    cv2.circle(g, (300, 130), 58, (90, 160, 230), -1)
    cv2.rectangle(g, (390, 90), (470, 175), (200, 120, 80), -1)
    cv2.circle(g, (150, 285), 34, (170, 90, 200), -1)

    np.random.seed(11)
    for _ in range(120):
        x, y = np.random.randint(0, 520), np.random.randint(0, 360)
        cv2.circle(g, (x, y), np.random.randint(1, 4),
                   (200, 200, 200), -1)
    return g


ASGARI_ALAN = 800


# Eşikleme, morfoloji ve kontur analizi ile belirli alanın üzerindeki nesneleri bulur
def nesneleri_bul(kare, asgari_alan=ASGARI_ALAN):
    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    gri = cv2.GaussianBlur(gri, (5, 5), 0)

    _, maske = cv2.threshold(gri, 60, 255, cv2.THRESH_BINARY)

    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek)

    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)

    nesneler = []
    for kontur in konturlar:
        alan = cv2.contourArea(kontur)

        # Gürültü parçacıklarını elemek için minimum alan filtresi uygulanır
        if alan < asgari_alan:
            continue

        x, y, w, h = cv2.boundingRect(kontur)

        # Kontur momentlerinden nesnenin ağırlık merkezi (cx, cy) hesaplanır
        M = cv2.moments(kontur)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        nesneler.append((x, y, w, h, alan, (cx, cy)))

    nesneler.sort(key=lambda n: n[4], reverse=True)
    return nesneler, maske, len(konturlar)


# Bulunan nesnelerin kutularını, merkez noktalarını ve alan/oran etiketlerini çizer
def ciz(kare, nesneler):
    g = kare.copy()
    for i, (x, y, w, h, alan, (cx, cy)) in enumerate(nesneler):
        cv2.rectangle(g, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(g, (cx, cy), 5, (0, 0, 255), -1)
        cv2.line(g, (cx - 12, cy), (cx + 12, cy), (0, 0, 255), 1)
        cv2.line(g, (cx, cy - 12), (cx, cy + 12), (0, 0, 255), 1)
        etiket = f"#{i}  alan:{int(alan)}"
        ey = y if y >= 22 else y + 22
        cv2.rectangle(g, (x, ey - 22), (x + len(etiket) * 8 + 6, ey), (0, 255, 0), -1)
        cv2.putText(g, etiket, (x + 3, ey - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 1)
        cv2.putText(g, f"en/boy:{w / h:.2f}", (x + 3, y + h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
    return g


if __name__ == "__main__":
    kare = cv2.imread("veri/resim/ornek.jpg")
    if kare is None:
        kare = sahne_uret()
    kare = cv2.resize(kare, (520, 360))

    print("=" * 66)
    print(" ALAN FİLTRESİNİN ÖNEMİ")
    print("=" * 66)

    for esik in [0, 20, 50, 800, 5000]:
        nesneler, _, ham_adet = nesneleri_bul(kare, esik)
        print(f"  asgari_alan = {esik:>5}  ->  ham kontur: {ham_adet:>3}   "
              f"kabul edilen nesne: {len(nesneler):>2}")

    print("\n  -> Filtresiz her gürültü noktası 'nesne' sayılıyor.")
    print("  -> Çok yüksek eşikte gerçek nesneler de eleniyor.")
    print("  -> Doğru değer, sahneye göre AYARLANIR:")
    print("     en büyük gürültüden büyük, en küçük nesneden küçük olmalı.\n")

    nesneler, maske, _ = nesneleri_bul(kare)
    sonuc = ciz(kare, nesneler)

    print("=" * 66)
    print(" BULUNAN NESNELER  (alana göre büyükten küçüğe)")
    print("=" * 66)
    for i, (x, y, w, h, alan, (cx, cy)) in enumerate(nesneler):
        print(f"  #{i}  kutu=({x:>3},{y:>3},{w:>3},{h:>3})  "
              f"alan={int(alan):>6}  merkez=({cx:>3},{cy:>3})  "
              f"en/boy={w / h:.2f}")

    print("\n[i] Daire kutularına dikkat: yapışan gürültü lekeleri kutuyu")
    print("    birkaç piksel büyütür. Morfoloji + alan filtresi bile")
    print("    MÜKEMMEL değildir; gerçek sistemler bu payı tolere eder.")

    maske3 = cv2.cvtColor(maske, cv2.COLOR_GRAY2BGR)
    cv2.putText(maske3, "MORFOLOJI SONRASI MASKE", (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 2)
    cv2.putText(maske3, "(lekeler hala var -> alan filtresi sart)", (10, 350),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 255, 150), 1)
    cv2.putText(sonuc, f"{len(nesneler)} NESNE BULUNDU", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    print("\n[i] Kapatmak için herhangi bir tuşa basın.")
    cv2.imshow("7. Ders - Kontur, Bounding Box, Centroid",
               np.hstack([maske3, sonuc]))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
