# Ders 11: Kenar algılama — Gauss yumuşatmanın etkisi, Sobel yönlü türevler ve Canny eşik değerleri
import cv2
import numpy as np


# Farklı kontrastlarda geometrik şekiller içeren gürültülü yapay test görüntüsü üretir
def test_gorseli():
    rng = np.random.default_rng(42)

    g = np.full((300, 400), 40, dtype=np.uint8)
    cv2.rectangle(g, (30, 40), (130, 150), 200, -1)
    cv2.circle(g, (220, 95), 55, 130, -1)
    cv2.rectangle(g, (300, 40), (380, 150), 95, -1)
    cv2.circle(g, (90, 225), 45, 72, -1)
    cv2.ellipse(g, (230, 225), (70, 38), 0, 0, 360, 58, -1)
    cv2.line(g, (0, 282), (400, 282), 240, 3)

    gurultu = rng.normal(0, 12, g.shape).astype(np.float32)
    return np.clip(g.astype(np.float32) + gurultu, 0, 255).astype(np.uint8)


def etiketle(gri, metin, alt_metin=""):
    g = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR) if len(gri.shape) == 2 else gri.copy()
    cv2.putText(g, metin, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (0, 255, 255), 2)
    if alt_metin:
        cv2.putText(g, alt_metin, (8, 44), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (150, 255, 150), 1)
    return g


if __name__ == "__main__":
    gri = cv2.imread("veri/resim/ornek.jpg", cv2.IMREAD_GRAYSCALE)
    if gri is None:
        gri = test_gorseli()
    gri = cv2.resize(gri, (400, 300))

    # Deney 1: Canny öncesi GaussianBlur uygulamanın gürültüyü azaltma etkisi
    canny_bulaniksiz = cv2.Canny(gri, 80, 160)

    bulanik = cv2.GaussianBlur(gri, (5, 5), 0)
    canny_bulanikli = cv2.Canny(bulanik, 80, 160)

    print("=" * 64)
    print(" BULANIKLAŞTIRMANIN ETKİSİ")
    print("=" * 64)
    print(f"  Bulanıklaştırmadan  : {np.count_nonzero(canny_bulaniksiz):>7,} kenar pikseli")
    print(f"  Bulanıklaştırdıktan : {np.count_nonzero(canny_bulanikli):>7,} kenar pikseli")
    print("  -> Aradaki fark, kenar sanılan GÜRÜLTÜ'dür.")
    print("  -> cv2.Canny kendi içinde bulanıklaştırma YAPMAZ!")

    panel1 = np.hstack([
        etiketle(gri, "1. ORIJINAL (gurultulu)"),
        etiketle(canny_bulaniksiz, "2. CANNY (bulaniksiz) - KIRLI"),
        etiketle(bulanik, "3. GAUSS BULANIK"),
        etiketle(canny_bulanikli, "4. CANNY (bulanikli) - TEMIZ"),
    ])
    cv2.imshow("5. Ders - Neden once bulaniklastiriyoruz?", panel1)
    print("\n[i] Devam için bir tuşa basın...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Deney 2: Sobel operatörü ile dikey (X), yatay (Y) ve birleşik gradyan büyüklüğü
    sobel_x = cv2.Sobel(bulanik, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(bulanik, cv2.CV_64F, 0, 1, ksize=3)

    sx = cv2.convertScaleAbs(sobel_x)
    sy = cv2.convertScaleAbs(sobel_y)
    buyukluk = cv2.convertScaleAbs(np.sqrt(sobel_x ** 2 + sobel_y ** 2))

    panel2 = np.hstack([
        etiketle(bulanik, "GIRDI"),
        etiketle(sx, "SOBEL X (dikey kenar)"),
        etiketle(sy, "SOBEL Y (yatay kenar)"),
        etiketle(buyukluk, "BUYUKLUK sqrt(x2+y2)"),
    ])
    print("[i] Sobel X dikey çizgileri, Sobel Y yatay çizgileri yakalar.")
    print("[i] Dairede her iki yön de vardır: X yanlarını, Y üst-altını görür.")
    cv2.imshow("5. Ders - Sobel yonlu turev", panel2)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Deney 3: Farklı alt/üst eşik çiftlerinin Canny kenar çıktısına etkisi
    esikler = [(20, 60), (50, 150), (100, 200), (180, 300)]
    parcalar = []

    print("\n" + "=" * 64)
    print(" CANNY EŞİK DEĞERLERİ")
    print("=" * 64)
    for alt, ust in esikler:
        e = cv2.Canny(bulanik, alt, ust)
        adet = np.count_nonzero(e)
        print(f"  ({alt:3}, {ust:3})  ->  {adet:>6,} kenar pikseli")
        parcalar.append(etiketle(e, f"({alt}, {ust})", f"{adet:,} piksel"))

    print("\n  Düşük eşik  -> çok kenar, gürültü de dahil")
    print("  Yüksek eşik -> az kenar, zayıf kenarlar kaybolur")
    print("  Kural: alt ≈ üst / 2")
    print("  Test görüntüsünde nesnelerin zemine göre kontrastı:")
    print("  +160, +90, +55, +32, +18  -> eşik arttıkça EN ZAYIFTAN başlayarak kaybolurlar.")
    cv2.imshow("5. Ders - Canny esik karsilastirmasi", np.hstack(parcalar))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
