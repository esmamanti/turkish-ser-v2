# Sonuç dosyaları

`results/` klasörü git'e gönderilmediği için özet tablolar ve grafikler burada tutulur.

| Dosya | İçerik |
| --- | --- |
| `summary.csv` | TurEV-DB LOSO, 4 duygu: her deney bir satır (macro-F1 ± std, UAR, %95 güven aralığı, sınıf bazında recall) |
| `summary_arousal.csv`, `summary_valence.csv` | Aynısı, arousal ve valence ikili görevleri |
| `paired_vs_best*.csv` | Her deneyin en iyi modelle eşli bootstrap karşılaştırması |
| `confusion_matrices*.png` | Karışıklık matrisleri |
| `analysis/egemaps_profile.*` | Duygulara göre eGeMAPS profili (konuşmacı içi z-skoru) |
| `analysis/group_importance.*` | Özellik grubu önemi (karıştırma testi) |
| `analysis/layers_*.*` | Ön eğitimli modellerde katman taraması |
| `real_clips/` | Gerçek kayıt klipleri: dev (2. tur, 3 klip) ve test (halit1) özetleri ile satır bazında tahminler; tartisma1'in ilk değerlendirmesi |

Not: `summary.csv` içindeki `emotion2vec_plus_large` satırları geçersizdir (model TurEV-DB'yi eğitimde görmüş).

## TURK-SER

[`turkser/`](turkser/): TURK-SER senaryoları (A, B1, B2, C) ve duygu kodu kontrolü; ayrıntılar `turkser/README.md`.
