# Friss vagy romlott? – Gyümölcsök állapotának felismerése mély tanulással

Mély tanulás féléves projekt · Neumann János Egyetem, GAMF · Nagy Róbert Levente

## 1. A probléma

| | |
|---|---|
| **Feladat** | Egy gyümölcsről készült fotó alapján eldönteni, hogy friss vagy romlott, és milyen gyümölcs (alma, banán, narancs). |
| **Bemenet** | Egy RGB fotó (telefonnal is készülhet). |
| **Kimenet** | 6 osztály egyike: `fresh_apple`, `fresh_banana`, `fresh_orange`, `rotten_apple`, `rotten_banana`, `rotten_orange`, valószínűségekkel és Grad-CAM hőtérképpel. |
| **Típus** | Többosztályos képklasszifikáció, transfer learninggel. |
| **Gyakorlati jelentőség** | Élelmiszer-pazarlás csökkentése: automatikus válogatás csomagolósoron, raktári és bolti minőségellenőrzés, háztartási alkalmazás. |
| **Adatforrás** | Nyilvános Kaggle-adatkészlet + saját telefonos fotók külön teszthalmazként. |
| **Mérőszámok** | Macro F1 (fő mérőszám, mert az osztályok kiegyensúlyozatlanok), accuracy, osztályonkénti precision/recall, konfúziós mátrix, ROC-AUC; külön a **friss vs. romlott** döntés pontossága és a **romlott osztály recallja** (a kimaradt romlott gyümölcs a drágább hiba). |

**Fő kérdés:** mennyire általánosít a nyilvános, viszonylag egységes képeken tanított modell valós, otthon készült fotókra?

## 2. Adatok

- **Nyilvános:** [Fruits fresh and rotten for classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification) (Kaggle, 6 osztály). A licencet és a felhasználási feltételeket a Kaggle-oldalon ellenőrizni kell, és ide beírni.
- **Saját fotók:** `data/own/<osztály>/` (szabályok: [docs/fotozasi_szabalyok.md](docs/fotozasi_szabalyok.md)). Kizárólag végső tesztre szolgálnak.

### Tisztítás és felosztás (`src/prepare_data.py`)
1. Sérült / nem olvasható fájlok kiszűrése.
2. Pontos duplikátumok (MD5) eltávolítása.
3. **Közel-duplikátumok csoportosítása** forgatás- és tükrözésinvariáns perceptual hash-sel (Hamming-küszöb: 4). A nyilvános adatban sok kép ugyanannak a fotónak elforgatott, augmentált másolata. Ha ezek a train és a test közé szóródnak, az **adatszivárgás**, és túl szép test-eredményt ad.
4. **Csoportos, rétegzett felosztás** (StratifiedGroupKFold, kb. 70/15/15): egy csoport minden képe ugyanabba a halmazba kerül.
5. Vegyes címkéjű csoportok listázása (lehetséges hibás címkék): `results/suspicious_labels.csv`.
6. Egységes 224×224-es JPEG másolatok (EXIF-forgatással), `data/processed/`.

A riport: `results/data_report.md`, `results/class_distribution.png`.

**Tapasztalatok a tisztításnál:**
- A letöltött archívumban **minden kép kétszer szerepelt** (27 198 fájlból 13 599 pontos duplikátum).
- 6-os Hamming-küszöbnél a hasonló képek láncszerűen összekapcsolódtak: a legnagyobb „csoport” 1005 kép lett (az adat 7%-a), és a test halmaz csak ~9% lett. **4-es küszöbnél** a legnagyobb csoport 50 kép, 1833 csoportban van több kép (augmentált másolatok), a felosztás 71 / 14 / 14%.

| Halmaz | Szerep |
|---|---|
| train | tanítás |
| val | modell- és hiperparaméter-választás, early stopping |
| test | a végső modell független értékelése (csak egyszer, a legvégén) |
| own_test | saját fotók: általánosítás valós körülmények között |

## 3. Modellek

| Modell | Leírás | Miért |
|---|---|---|
| `baseline` | HSV színhisztogram + HOG → logisztikus regresszió | Megmutatja, mennyit hoz a mély tanulás az egyszerű kézi jellemzőkhöz képest. A rothadás nagyrészt szín- és foltváltozás, ezért a baseline sem lesz rossz. |
| `cnn` | 4 konvolúciós blokk (Conv–BN–ReLU–MaxPool), GAP, Dropout, Dense; nulláról tanítva | Saját architektúra; itt vizsgálható az augmentation, a BatchNorm, a dropout és az optimizer hatása. |
| `efficientnet_frozen` | EfficientNetB0 (ImageNet), befagyasztott backbone + új fej | Feature extraction |
| `efficientnet_finetune` | Ugyanez, utána a felső 40 réteg finomhangolása kis learning rate-tel | Fine-tuning |
| `mobilenet_finetune` | MobileNetV3Small (ImageNet), fine-tuning | Kisebb, gyorsabb modell (mobilos vagy beágyazott futtatáshoz); két pretrained modell összevetése |

Közös beállítások: Keras 3 / TensorFlow, sparse categorical cross-entropy, Adam (lr 1e-3, fine-tuning 1e-5), batch 32, legfeljebb 30 epoch early stoppinggal (val_loss, patience 5, legjobb súlyok visszaállítása), He-inicializálás a saját CNN-ben, softmax kimenet, seed 42.

### Kísérleti terv

| Futás | Parancs | Mit vizsgál |
|---|---|---|
| baseline | `python src/baseline.py` | kiindulási szint |
| cnn | `python src/train.py --model cnn` | saját CNN |
| cnn_noaug | `python src/train.py --model cnn --no-augment --name cnn_noaug` | data augmentation hatása |
| cnn_nobn | `python src/train.py --model cnn --no-batchnorm --name cnn_nobn` | BatchNorm hatása |
| cnn_sgd | `python src/train.py --model cnn --optimizer sgd --lr 0.01 --name cnn_sgd` | SGD (momentum) vs. Adam |
| cnn_drop0 | `python src/train.py --model cnn --dropout 0 --name cnn_drop0` | dropout hatása (túltanulás) |
| efficientnet_frozen | `python src/train.py --model efficientnet --mode frozen` | feature extraction |
| efficientnet_finetune | `python src/train.py --model efficientnet --mode finetune` | fine-tuning |
| mobilenet_finetune | `python src/train.py --model mobilenet --mode finetune` | másik pretrained modell |

A validációs eredmények automatikusan a `results/experiments.csv`-be kerülnek. **A legjobb modellt ez alapján kell kiválasztani**, és csak utána futtatni a `src/evaluate.py`-t.

## 4. Értékelés és hibaelemzés

- `python src/evaluate.py` → `results/summary_test.csv`, `results/summary_own_test.csv`, `results/generalization_gap.png` (nyilvános test vs. saját fotók), modellenként konfúziós mátrix, classification report, a legmagabiztosabb tévesztések képei (`worst_errors.png`), predikciók CSV-ben.
- `python src/gradcam.py --model efficientnet_finetune --split own_test --errors` → hová nézett a modell a tévesztéseknél (a gyümölcsre vagy a háttérre?).

Hibaelemzési szempontok:
- mely osztályokat keveri (gyümölcsfajt vagy állapotot téveszt?);
- határesetek: enyhén foltos, de ehető gyümölcs; érett banán barna pöttyökkel;
- háttér és fény hatása: a nyilvános képek háttere egységes, a saját fotóké nem;
- gyanús címkék a `suspicious_labels.csv` alapján.

## 5. Eredmények

> A tanítás után ide kerülnek a számok és az ábrák.

| Modell | val macro F1 | test macro F1 | own_test macro F1 | friss/romlott acc (own) |
|---|---|---|---|---|
| baseline | | | | |
| cnn | | | | |
| efficientnet_frozen | | | | |
| efficientnet_finetune | | | | |
| mobilenet_finetune | | | | |

## 6. Demó

```bash
python app/app.py --model efficientnet_finetune          # helyben: http://127.0.0.1:7860
python app/app.py --model efficientnet_finetune --share  # Colabból nyilvános linkkel
```
Fotó feltöltése vagy webkamera → ítélet (FRISS / ROMLOTT), valószínűségek, Grad-CAM. 60% alatti magabiztosságnál figyelmeztet.

## 7. Futtatás

**Colab (ajánlott, GPU):** `notebooks/colab_futtatas.ipynb`. Runtime → Change runtime type → T4 GPU.

**Helyben:**
```bash
pip install -r requirements.txt
python src/download_data.py        # Kaggle API kulcs kell (~/.kaggle/kaggle.json)
# saját fotók: data/own/<osztály>/*.jpg
python src/prepare_data.py
python src/baseline.py
python src/train.py --model cnn
python src/train.py --model efficientnet --mode finetune
python src/evaluate.py
python src/gradcam.py --model efficientnet_finetune --split own_test
```

## 8. Repó szerkezete

```
src/
  config.py         útvonalak, osztályok, beállítások
  download_data.py  Kaggle letöltés
  prepare_data.py   tisztítás, duplikátumszűrés, csoportos felosztás
  datasets.py       tf.data betöltők
  baseline.py       HSV+HOG + logisztikus regresszió
  models.py         saját CNN, EfficientNetB0, MobileNetV3Small
  train.py          tanítás, learning curve-ök, experiments.csv
  evaluate.py       test + own_test kiértékelés, hibaképek
  gradcam.py        Grad-CAM vizualizáció
app/app.py          Gradio demó
notebooks/          Colab notebook
docs/               fotózási szabályok, MI-eszközök használata
results/            ábrák, metrikák (a repóban)
data/, models/      helyben jön létre (.gitignore)
```

## 9. Korlátok és felelős használat

- Csak 3 gyümölcsfaj; más gyümölcsre a modell ugyanúgy a 6 osztály egyikét mondja (nincs „egyik sem” osztály, csak a magabiztossági küszöb).
- A nyilvános képek egységes körülmények között készültek, ezért a valós teljesítmény alacsonyabb lehet (lásd generalization gap).
- A „romlott” határa szubjektív; a címkék a dataset készítőitől származnak.
- Élelmiszerbiztonsági döntést nem szabad kizárólag a modellre bízni (penész belül, szag, állag nem látszik a képen).
- Adatvédelmi kockázat alacsony: a képeken nincs személyes adat (a saját fotóknál erre figyelni kell).

## 10. MI-eszközök használata

Lásd [docs/ai_hasznalat.md](docs/ai_hasznalat.md).
