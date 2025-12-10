# Przykładowe nagrania

Umieść tutaj swoje nagrania testowe wideo.

## Sugerowane źródła danych testowych:

### 1. **MOT Challenge Dataset**
- URL: https://motchallenge.net/
- Opis: Popularne datasety do trackingu obiektów
- Format: Sekwencje wideo z wieloma osobami

### 2. **Market-1501**
- URL: https://zheng-lab.cecs.anu.edu.au/Project/project_reid.html
- Opis: Dataset specjalnie dla person re-identification
- 32,668 obrazów z 1501 osób

### 3. **DukeMTMC-reID**
- URL: https://exposing.ai/duke_mtmc/
- Opis: Dataset z 8 kamer, 1404 osoby
- Dobry do testowania multi-camera tracking

### 4. **CUHK03**
- URL: http://www.ee.cuhk.edu.hk/~xgwang/CUHK_identification.html
- Opis: 14,097 obrazów z 1467 osób
- Zdjęcia z kamer CCTV

### 5. **Własne nagrania**
Możesz też użyć własnych nagrań. Najlepsze rezultaty dla:
- Rozdzielczość: 720p lub wyższa
- Stabilna kamera (nie ręczna)
- Dobre oświetlenie
- Długość: 30-60 sekund
- Format: MP4, AVI, MOV

## Przykładowe użycie:

```bash
# Podstawowy test
python main.py --input examples/test_video.mp4

# Z zapisem wyniku
python main.py --input examples/test_video.mp4 --output examples/output_reid.mp4
```

## Uwaga:
Pliki video są ignorowane przez .gitignore (zbyt duże dla repozytorium).
