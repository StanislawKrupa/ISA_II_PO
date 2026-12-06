# Detekcja i pomiar pęknięć – klasyczne metody przetwarzania obrazów

Projekt z przedmiotu *Algorytmy przetwarzania obrazów* (PWr, ISA, sem. II).
Autorzy: Stanisław Krupa, Julia Budziszewska. Prowadząca: dr inż. Aneta Górniak.

Program segmentuje pęknięcia na zdjęciach betonu i asfaltu (maska binarna), mierzy ich
długość i szerokość (px lub mm) i nanosi wynik na obraz wejściowy. W module przetwarzania
nie ma sieci neuronowych. Porównujemy w nim 5 metod wzmacniania struktur liniowych.

## Potok przetwarzania

| Etap | Implementacja | Plik |
|---|---|---|
| Przetwarzanie wstępne | skala szarości → korekcja oświetlenia (Gauss / zamknięcie) → CLAHE → mediana | [preprocessing.py](src/crackseg/preprocessing.py) |
| Wzmocnienie | **black-hat**, **Frangi** (Hessian, wiele skal), **bank Gabora**; bazowe: **Canny**, **Sauvola**; dodatkowe: **filtracja liniowa** (Zana & Klein 2001), **fuzja** Frangi → black-hat | [methods.py](src/crackseg/methods.py) |
| Binaryzacja | histereza (domyślnie) / Otsu; próg górny = max(Otsu, percentyl 98) | [postprocess.py](src/crackseg/postprocess.py) |
| Post-processing | łączenie przerw (końce szkieletu, ≤ 5 px), usuwanie małych, krótkich i niewydłużonych obiektów (wydłużenie = L²/pole) | [postprocess.py](src/crackseg/postprocess.py) |
| Klasyfikacja obiektów (opcjonalna) | 8 cech obiektu (szerokość, odpowiedź filtra, prostoliniowość, kontrast…); **reguła** progowa albo **las losowy** | [objects.py](src/crackseg/objects.py) |
| Pomiar | długość ze szkieletu (kroki 1 / √2), szerokość = 2·EDT − 1 na szkielecie | [measure.py](src/crackseg/measure.py) |
| Ocena | P, R, F1, IoU z tolerancją 2 px, IoU ścisłe, odsetek fałszywych alarmów, czas, błąd pomiaru | [metrics.py](src/crackseg/metrics.py), [experiments.py](src/crackseg/experiments.py) |

## Instalacja

Wymagany [uv](https://docs.astral.sh/uv/). Python 3.11 (przypięty w `.python-version`) zostanie pobrany automatycznie:

```bash
uv sync
uv run pytest            # testy
```

> Ścieżka projektu zawiera znak „Ó”. Python 3.11 czyta pliki `.pth` w kodowaniu cp1250,
> dlatego w `pyproject.toml` włączono `dev-mode-exact` (pakiet `editables`). Nie usuwajcie tego ustawienia.

## Użycie

```bash
# segmentacja + pomiar (skala z obiektu referencyjnego: 200 px na zdjęciu = 50 mm)
uv run crackseg segment zdjecie.jpg --method frangi --ref-px 200 --ref-mm 50 --out results/seg

# porównanie wszystkich metod na zbiorach testowych (tabele CSV/LaTeX + wykresy + wizualizacje)
uv run crackseg evaluate --splits data/splits/easy.csv data/splits/medium.csv data/splits/hard.csv \
    data/splits/negatives.csv --save-vis --out results/eval

# wpływ przetwarzania wstępnego (metoda × {full, no_illum, no_clahe, no_median, none})
uv run crackseg evaluate --splits data/splits/*.csv --ablation --out results/ablation

# wpływ jednego parametru
uv run crackseg sweep --splits data/splits/medium.csv --method blackhat \
    --param method_params.ksizes --values [7] [11] [15] [21]

# dane syntetyczne do szybkich testów
uv run crackseg synth --out data/synthetic
```

Każdy parametr potoku nadpiszecie przez `--set`, np. `--set min_elongation=8 preproc.clahe_clip=3`,
albo podając plik JSON w `--config` (jego format jest taki sam jak `config.json` zapisywany przez `segment`).
Interaktywna demonstracja: [notebooks/demo.ipynb](notebooks/demo.ipynb) (`uv run jupyter lab`).

## Dane

Zbiory publiczne pobieramy do `data/raw/` (katalog nie trafia do repozytorium):

| Zbiór | Zawartość | Źródło |
|---|---|---|
| CrackForest (CFD) | 118 zdjęć chodników, maski `.mat` | github.com/cuilimeng/CrackForest-dataset |
| CRACK500 | nawierzchnie, maski `.png` | github.com/fyangneil/pavement-crack-detection |
| DeepCrack | beton/asfalt, maski `.png` | github.com/yhlleo/DeepCrack |
| Concrete Crack Images for Classification | klasa *Negative* – obrazy bez pęknięć | Mendeley Data (Özgenel), też Kaggle |
| Zdjęcia własne | chodniki i ściany z obiektem referencyjnym, maski ręczne | `data/own/` |

Przed pobraniem sprawdźcie, czy linki są aktualne.

**Zbiory testowe** to pliki CSV w `data/splits/` (`easy.csv`, `medium.csv`, `hard.csv`, `negatives.csv`).
Ścieżki są względne wobec pliku CSV:

```csv
image,mask,mm_per_px,manual_length,manual_width
../raw/CFD/image/001.jpg,../raw/CFD/groundTruth/001.mat,,,
../own/sciana_03.jpg,../own/masks/sciana_03.png,0.25,412.0,1.8
../raw/concrete/Negative/00001.jpg,,,,
```

- `mask` puste oznacza obraz bez pęknięć (liczony jest wtedy odsetek fałszywych alarmów);
- `manual_length` / `manual_width` to pomiar ręczny: łączna długość i średnia szerokość, w mm przy
  podanym `mm_per_px`, w innym przypadku w px. Służą do obliczenia błędu pomiaru;
- format maski rozpoznawany jest automatycznie: `.mat` (CFD) albo obraz. Maska odwrócona
  (czarne pęknięcia na białym tle) też jest wykrywana.

Szkielet CSV z katalogów wygeneruje polecenie:
`uv run crackseg make-split --images data/raw/CFD/image --masks data/raw/CFD/groundTruth --out data/splits/easy.csv --limit 10 --shuffle`.
Potem ręcznie przypiszcie obrazy do poziomów trudności.

### CRACK500 (Kaggle) – szybki start

```bash
uv run python scripts/get_crack500.py                         # test (72 obrazy) -> data/splits/crack500_test.csv
uv run python scripts/get_crack500.py --split val --limit 25  # strojenie parametrów
uv run python scripts/get_crack500.py --split train           # uczenie klasyfikatora obiektów
uv run crackseg evaluate --splits data/splits/crack500_test.csv     --configs configs/crack500/*.json --max-side 640 --save-vis --out results/crack500_test
```

Pełne badanie z wykresami i wnioskami: [notebooks/demo_realdata.ipynb](notebooks/demo_realdata.ipynb).
Notatnik dobiera parametry na *val* i zapisuje je do [configs/crack500/](configs/crack500/). Model lasu losowego
(`models/`, poza repozytorium) jest uczony na *train*. Na zbiorze *test* nie stroiliśmy niczego.

> **Uwaga – błędne maski w CRACK500.** Ok. 15% masek w wersji z Kaggle jest obróconych względem zdjęć
> (o 180°, pojedyncze o 90°), prawdopodobnie przez utracony znacznik orientacji EXIF. Skrypt `get_crack500.py` wykrywa
> to automatycznie ([datacheck.py](src/crackseg/datacheck.py)) i zapisuje korektę w kolumnie `mask_transform` pliku CSV.
> Przypadki niejednoznaczne trafiają do `results/datacheck/`. `load_mask` nie rozciąga już maski o innych
> proporcjach niż obraz, tylko zgłasza błąd.

Wyniki na teście CRACK500 (72 obrazy, maski skorygowane, 640 px, tolerancja 2 px, metryki micro):

| konfiguracja | Precision | Recall | F1 | czas [ms] |
|---|---|---|---|---|
| **black-hat + las losowy** | **0.732** | 0.753 | **0.742** | 85 |
| black-hat + reguła | 0.706 | 0.730 | 0.718 | 46 |
| black-hat | 0.534 | 0.792 | 0.638 | 34 |
| fuzja Frangi → black-hat | 0.470 | 0.772 | 0.584 | 238 |
| filtracja liniowa (Zana–Klein) | 0.425 | 0.822 | 0.560 | 31 |
| Frangi | 0.639 | 0.407 | 0.497 | 209 |
| Gabor | 0.285 | 0.751 | 0.413 | 60 |
| Sauvola | 0.114 | **0.969** | 0.205 | 88 |
| Canny | 0.077 | 0.518 | 0.135 | 35 |

## Wyniki

`evaluate` zapisuje w katalogu `--out`:
- `per_image.csv` – metryki, czas i pomiary dla każdego obrazu i metody;
- `summary.csv` i `summary.tex` – agregaty micro/macro dla każdego zbioru (tabela do sprawozdania);
- `f1_by_split.png`, `iou_by_split.png`, `time_by_split.png`, `false_alarms.png`;
- `vis/` (z `--save-vis`) – pary wejście–wyjście, nakładki i mapy błędów
  (zielony = TP, czerwony = FP, niebieski = FN).

Przypadki niepowodzeń do omówienia wskaże `crackseg.experiments.worst_cases(df, "frangi")`.

## Znane ograniczenia (do analizy w sprawozdaniu)

- Próg dobierany jest **względnie do każdego obrazu** (Otsu / percentyl), więc na obrazach bez
  pęknięć zwykle coś zostaje wykryte. Ten problem mierzy `false_alarm_rate`. Możliwe kierunki:
  próg bezwzględny (`--set threshold=fixed high=0.6 high_pct=null`) albo ostrzejsze `min_length`.
- Fugi i krawędzie płyt oraz granice cieni mają kształt pęknięcia (długie, cienkie), więc filtr
  wydłużenia ich nie usuwa. Widać to na syntetycznym zbiorze `hard`.

## Struktura repozytorium

```
src/crackseg/   pakiet: preprocessing, methods, postprocess, measure, metrics, pipeline,
                experiments, visualize, io, synthetic, cli
tests/          testy pytest (pomiar, metryki, post-processing, metody, ścieżki z polskimi znakami)
notebooks/      demo.ipynb
data/           raw/ (zbiory publiczne), own/ (zdjęcia własne), splits/ (CSV zbiorów testowych)
results/        wyniki eksperymentów (nie trafiają do repozytorium)
```
