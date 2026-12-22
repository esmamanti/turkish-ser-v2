# TURK-SER sonuçları

`scripts/eval_turkser.py` çıktıları; yalnız sayılar, ses dosyası yok. Açıklamalar ve yorumlar:
[`docs/deney_notlari.md`](../../deney_notlari.md), "Tur 5".

| Dosya | İçerik |
| --- | --- |
| `senaryo_a.csv` | Kayıtlı modeller TURK-SER'de, yeniden eğitim yok (üç çalıştırmanın birleşimi: katman 12, 13 katman, LoRA) |
| `kod_kontrol.csv` | Yalnız TurEV modeli 8 duygu kodunun her birini neye benzetiyor (satır oranları) |
| `senaryo_b1.csv` | Yalnız TURK-SER ile eğitim/test: konuşmacıdan bağımsız ve rastgele 5 kat |
| `senaryo_b2.csv` | TURK-SER + TurEV (+ MELD) ile eğitim, görülmemiş TURK-SER konuşmacılarında test |
| `senaryo_c.csv` | TURK-SER ile eğitim, TurEV'in 5 LOSO test konuşmacısında test |

`senaryo_a.csv` yuvarlanmış değerlerle birleştirildi, çünkü her çalıştırma dosyanın üzerine
yazıyordu; script artık her özellik için ayrı dosya yazıyor (`senaryo_a_<özellik>.csv`).
