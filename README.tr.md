# ClarityFrame V15 • macOS prototipi

Varsayılan yöntem V14 0,6. Çıkarım tek bir düşük çözünürlüklü klip ister. V15 zamansal, uyarlanabilir ve CNN modları deneysel. Yerel işlem için Python 3.12, FFmpeg ve FFprobe gerekir. Apple Silicon MPS ve CPU denendi. CUDA yolu bulunuyor ancak bu bilgisayarda test edilmedi. Kurulumdan sonra internet gerekmez.

## Public source release

This repository contains source code only. Run tests from the repository root. Five tests require local assets and are skipped when those files are absent. Contributions are welcome via pull requests. Please keep personal paths, media, datasets, credentials and checkpoints out of Git.

**Yerel dosyalar** — Varsayılan v14, off, on ve adaptive modları kök dizinde orijinal V14 `detail14.pt` dosyasını gerektirir. CNN yalnızca kendi V15 ağırlığını ister. Ağırlıksız deneme için `python v15.py input.mp4 baseline --modes cubic` çalıştırın. Denetim için `validation.csv` gerekir. Bu dosyalar ve deney sonuçları depoya dahil değildir. Yalnızca güvendiğiniz yerel ağırlıkları kullanın.

## Kurulum

Arşivi yeni bir klasöre açın. Komutları orada çalıştırın. Paket yöneticisi olarak uv kullanıldı.

    uv venv --python 3.12 env
    source env/bin/activate
    uv pip install torch==2.16.0 numpy==2.5.5 opencv-python-headless==5.1.0.95 ruff==0.15.21
    python -m unittest
    ruff check $(cat files.txt)
    # Yerel detail14.pt ve validation.csv varsa
    python audit.py

## Tek videoda kullanım

    python v15.py input.mp4 deney1
    python v15.py input.mp4 deney2 --modes on --device mps --strength 0.6
    python v15.py input.mp4 deney3 --modes cnn --checkpoint model/best.pt

Çıktı klasörü önceden var olmamalıdır. CPU için --device cpu, NVIDIA için --device cuda seçilebilir. cubic bikübik temel, v14 ve off tek kareli 0,6 modelidir. on komşu ayrıntı haritalarını ekler. adaptive yerel kontrasta göre bu modun kazancını azaltır. cnn ayrı eğitimden gelen ağı kullanır. Model klasörünü yerel olarak sağlayın. Tekrar eğitim için yeni klasör seçin.

FFprobe kare zamanlarını ve akış bilgilerini denetler. Sabit hız, kare piksel, dönüş etiketi olmayan SDR BT.709 sınırlı aralık beklenir. Etiket yoksa bu varsayım kullanılır. Farklı zaman başlangıçlı ses ve desteklenmeyen ses kodekleri reddedilir. İlk uyumlu ses akışı yeniden kodlanmaz. Altyazı ve diğer akışlar aktarılmaz. Hatalı, eksik veya değişken zamanlı kaynaklar için işlem durur. En fazla bir zaman tabanı adımlık yuvarlama farkı kabul edilir. Geçici çıktı doğrulandıktan sonra hard link ile yayımlanır. Hard link desteklemeyen disklerde yerel APFS klasörü kullanın. Her parça ayrı doğrulanır.

848×480 için 1696×960 ara kare, 1920×1088 ölçekleme ve üstten/alttan 4 piksel kırpma korunur. 480×854 için 960×1708 ara kare, 1080×1922 ölçekleme ve üstten/alttan 1 piksel kırpma uygulanır. Diğer boyutlarda kısa kenar 1080, uzun kenar oranla en yakın çift sayıdır. Model öncesi OpenCV YCrCb dağılımı korunur. FFmpeg çıkışı BT.709 TV aralığına dönüştürür. Kaynak yönü korunur. Yalnız karşılaştırma klibindeki yakın planlar saat yönünün tersine döner.

## Aynı deneyi tekrarlama

LOW, -2.mp4 ile biten 480×854 dosyayı, HIGH diğer dosyayı göstermeli. Dosya adlarını tırnak içinde verin. Yerel results dizinindeki ölçümler önceki koşuya aittir. Temiz klasörde aşağıdaki yeni adlar kullanılır.

    LOW="/klasor/dusuk.mp4"
    HIGH="/klasor/yuksek.mp4"
    python inspect15.py "$LOW" "$HIGH"
    python color15.py
    python v15.py "$LOW" ilk --modes cubic v14 off on adaptive
    python learn15.py make "$LOW" "$HIGH" patches
    python learn15.py train patches egitim --steps 500 --batch 12 --seed 15
    python learn15.py train patches tiny --steps 60 --batch 8 --tiny
    python learn15.py train patches resume --steps 65 --batch 8 --tiny --resume tiny/last.pt
    python checktraining.py
    python v15.py "$LOW" finalrun --modes cubic v14 off on adaptive cnn --checkpoint model/best.pt
    cmp finalrun/off.mp4 finalrun/v14.mp4
    python quality.py "$LOW" "$HIGH" final_quality.csv
    python summarize.py
    mkdir videolar
    bash clips.sh . videolar
    python perf.py "$LOW"

Yeniden eğitilen ağı karşılaştırmak için hem v15.py çağrısında hem quality.py içindeki model/best.pt yolunda egitim/best.pt kullanın. Hazır modelin yerini değiştirmeyin. clips.sh yalnız bu çift için zamanlanmıştır. Kodlama öncesi kalite hesabı üretim ayarlarını kullanır, birebir kodlanmış videonun karşılığı finalrun klasöründe olmalıdır.

## Veri ve model

Video başına kare sayısı FFprobe'dan gelir. Eğitim için yüksek hız düşük hızın tam katı olmalı ve ilk kareler zaman olarak eşleşmelidir. Bu klipte i → 2i seçildi. Farklı kliplerde make komutunun sonuna 0 ile başlayan, toplam kare sayısıyla biten virgülle ayrılmış kesim listesi verin. Son iki bölüm test, önceki iki bölüm doğrulama, kalanlar eğitimdir. quality.py ve split etiketi bu çiftin zamanlarına özeldir. Teste ayrılmış kareler eğitim veya model seçiminde kullanılmadı. Yalnız aynı derlemenin farklı sahneleri olduklarından farklı bir klipte başarı kanıtlanmadı.

Akış, düşük çözünürlüklü komşular arasında iki yönlü hesaplanır. Harita örneklenirken vektör ve ızgara boyutu 2 katına çıkar. Kesim, kadraj sınırı, hız, ters eşleşme ve parlaklık uyumsuzluğu güveni azaltır. on modunda her komşunun katkısı en fazla 0,18 × 6 parlaklık düzeyidir. Ana görüntü ortalanmaz. Kayan üç kare, iki yönlü akış ve merkez düzeltmeleri tekrar kullanılır.

Öğrenilen ağın girişi merkez ve merkeze hizalanmış iki komşu ile iki güven kanalıdır. Yüksek çözünürlüklü hedef yalnızca kayıp ve karşılaştırma içindir. 40×40 yamalar CPU belleğinde tutulur. GPU'ya yalnız mini yığın gider. PyTorch rastgele başlangıç, tohum 15, AdamW, kosinüs zamanlayıcı, ağırlıklı Charbonnier. Eğitim ve çıkarımda (Y−128)/32, 2× bikübik temel ve 5×5 yerel aralık sınırı kullanılır. Eğitim hedefinden düşük frekans çıkarılır, çıkarımda model çıktısından aynı ölçekli bulanık bileşen çıkarılıp 0,6 uygulanır. Kayıtlar ağ, optimizer, scheduler, adım, ayarlar, PyTorch ve örnekleme üreteci durumunu taşır. Adım sayısı uzatılırsa kalan adımlara yeni kosinüs planı açılır.

## Dosyalar

- v15.py, flow15.py, media15.py çıkarımı ve güvenli kodlamayı yönetir.
- learn15.py ve spatial15.py çiftleri hazırlar ve modeli eğitir. spatial15.py mevcut align14.py kodundan boyut bağımsız türetildi.
- quality.py, summarize.py, perf.py, inspect15.py, color15.py ve audit.py ölçüm araçlarıdır.
- test15.py, test_extra15.py, test_training15.py ve checktraining.py yeni kontrollerdir.
- net.py, apply14.py, pairs.py, align14.py, hybrid.py, detail14.pt, validation.csv ve eski testler uyumluluk içindir. Özgün V14 klasörü değiştirilmedi. V14 ağırlıklarının üzerine yazan eski eğitim betiği bu pakete eklenmedi.

Kaynak videolar ve yama verileri arşive eklenmedi. Harici model, veri, müzik, görsel veya font kullanılmadı. Kaynak medyanın dağıtım hakları doğrulanmadı.
