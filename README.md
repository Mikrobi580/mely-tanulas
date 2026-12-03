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

- **Nyilvános:** [Fruits fresh and rotten for classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification) (Kaggle, 6 osztály). **Licenc:** a Kaggle szerint ismeretlen („unknown”), ezért csak oktatási célra használom, és a képeket nem teszem a repóba (a letöltő szkript tölti le).
- **Saját fotók:** `data/own/<osztály>/` (szabályok: [docs/fotozasi_szabalyok.md](docs/fotozasi_szabalyok.md)). Kizárólag végső tesztre szolgálnak.

### Tisztítás és felosztás (`src/prepare_data.py`)
1. Sérült / nem olvasható fájlok kiszűrése.
2. Pontos duplikátumok (MD5) eltávolítása.
3. **Közel-duplikátumok csoportosítása** forgatás- és tükrözésinvariáns perceptual hash-sel (a beadott futásoknál Hamming-küszöb 4; a javított változat 2-es küszöb + csoportosítás az eredeti fotó szerint, lásd 5.4). A nyilvános adatban sok kép ugyanannak a fotónak elforgatott, augmentált másolata. Ha ezek a train és a test közé szóródnak, az **adatszivárgás**, és túl szép test-eredményt ad.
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

> ⚠️ **A test eredmények felülbecsültek** az adatszivárgás miatt (lásd 5.4). Az alábbi számok a `results/` mappában lévő futásokból származnak (Colab, Tesla T4, seed 42).

### 5.1 Összesítés

| Modell | val macro F1 | test macro F1 | test friss/romlott acc. | test romlott recall | Paraméter | Tanítás |
|---|---|---|---|---|---|---|
| baseline (HSV+HOG+LogReg) | 0,903 | 0,907 | 0,953 | 0,958 | 11 ezer | 1,3 perc |
| CNN (alap) | 0,906 | 0,918 | 0,962 | 0,956 | 424 ezer | 8 perc |
| CNN, SGD (lr 0,01) | 0,915 | 0,920 | 0,947 | 0,929 | 424 ezer | 11 perc |
| CNN, dropout 0 | 0,929 | 0,932 | 0,962 | 0,959 | 424 ezer | 7 perc |
| CNN + LR-scheduler | 0,955 | 0,974 | 0,988 | 0,988 | 424 ezer | 18 perc |
| CNN, augmentation nélkül | 0,970 | 0,973 | 0,984 | 0,992 | 424 ezer | 9,5 perc |
| CNN, BatchNorm nélkül | 0,982 | 0,983 | 0,992 | 0,991 | 422 ezer | 9 perc |
| MobileNetV3Small + fine-tuning | 0,998 | 0,995 | 0,996 | 0,997 | 943 ezer | 10,5 perc |
| **EfficientNetB0 + fine-tuning** | **0,999** | **0,998** | 0,999 | 0,997 | 4,06 millió | 25,5 perc |

A végső modellt a **validációs** eredmény alapján választottam (EfficientNetB0). Ábra: `results/eval/test/*/confusion_matrix.png`, tanulási görbék: `results/runs/*/learning_curves.png`.

### 5.2 Következtetések
- **Transfer learning:** már a befagyasztott backbone (csak új fej) ~0,992 validációs pontosságot ad; a fine-tuning 0,999-re viszi. A MobileNet szinte ugyanolyan jó, 4× kisebb és 2,4× gyorsabban tanul, ezért beágyazott vagy mobil alkalmazásra azt választanám.
- **Baseline vs. CNN:** az alap CNN alig jobb a színhisztogramos baseline-nál. A rothadás nagyrészt színváltozás, amit egyszerű jellemzők is megfognak.
- **Stabilitás:** az alap CNN validációs pontossága epochonként 0,73 és 0,91 között ugrált (a 10. epochban 0,77), így az early stopping egy rossz pontot fogott meg. A learning rate csökkentése (ReduceLROnPlateau) +5 pontot hozott.
- **BatchNorm nélkül lett a legjobb CNN.** Hipotézis: erős augmentationnél a batchenként számolt statisztika eltér a kiértékeléskor használt mozgóátlagtól, ettől ugrál a validáció.
- **Augmentation nélkül** gyorsabb (22 s vs. 40 s epochonként), és a nyilvános teszten jobb, mert a Kaggle-képek egységesek. Valós fotókon ez megfordulhat (saját teszthalmazzal ellenőrizendő).
- **SGD** ugyanennyi epoch alatt lassabban konvergált, mint az Adam.
- Mindent egyszer, egy seeddel futtattam, ezért az 1–2 pontos különbségek zajosak lehetnek.

### 5.3 Hibaelemzés
- **Alap CNN (157 hiba / 1943):** leggyakoribb a *romlott narancs → romlott alma* (52), a romlott narancs recallja csak 0,73. A gyümölcsfajt gyakrabban téveszti (84), mint az állapotot (49), 24 hibánál mindkettőt. A rothadt foltok miatt a héj színe hasonló lesz.
- **Baseline (181 hiba):** ugyanez a pár mindkét irányban (31 + 29), valamint friss alma → romlott alma (19).
- **EfficientNet (4 hiba):** 3 állapot-, 1 faj-tévesztés (2× romlott alma → friss alma). **Mind a 4 só-bors zajjal módosított kép.**
- **Grad-CAM** (`results/gradcam/`): helyes predikcióknál a figyelem a foltokon és a gyümölcs testén van; a hibáknál a levélen, a száron vagy a kép szélén, nem a rothadáson.
- **Gyanús címkék:** a 89 vegyes címkéjű csoport nagyrészt 30°-ban forgatott képekből áll, amelyek fekete sarkai miatt különböző fotók hasonló hash-t kapnak. Valódi címkehibát nem találtam.

### 5.4 Felfedezett adatszivárgás
Az EfficientNet hibáiból kiindulva megvizsgáltam a fájlneveket. A Kaggle-adat nagy része **ugyanannak a fotónak augmentált változata** (`rotated_by_30_…`, `rotated_by_60_…`, `saltandpepper_…`, `vertical_flip_…`, `translation_…`). A test 1943 képe mindössze **1001 különböző eredeti fotóból** származik, és ezek közül 534 csak egy változattal szerepel a testben, vagyis a testvérképei a train halmazban voltak. A pHash-csoportosítás a 90°-os forgatást és a tükrözést felismeri, a 30/60°-os forgatást és a zajt nem.

**Következmény:** a modell részben „már látott” fotókon vizsgázott, a test eredmények felülbecsültek.
**Javítás:** a `prepare_data.py` most a fájlnév alapján az eredeti fotó szerint is csoportosít (`base_photo`, `merge_groups`), a pHash-küszöb 2. A javított felosztással való újratanítás határidő miatt elmaradt (lásd 9. fejezet).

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

- **Adatszivárgás** a beadott futásokban (5.4): a test eredmények felülbecsültek; javítás megírva, újratanítás továbbfejlesztés.
- Saját telefonos fotókon még nem teszteltem (a kód kész rá: `data/own/`, `own_test`).
- Egy seed, egy futás modellenként.
- Csak 3 gyümölcsfaj; más gyümölcsre a modell ugyanúgy a 6 osztály egyikét mondja (nincs „egyik sem” osztály, csak a magabiztossági küszöb).
- A nyilvános képek egységes körülmények között készültek, ezért a valós teljesítmény alacsonyabb lehet (lásd generalization gap).
- A „romlott” határa szubjektív; a címkék a dataset készítőitől származnak.
- Élelmiszerbiztonsági döntést nem szabad kizárólag a modellre bízni (penész belül, szag, állag nem látszik a képen).
- Adatvédelmi kockázat alacsony: a képeken nincs személyes adat (a saját fotóknál erre figyelni kell).

## 10. MI-eszközök használata

Lásd [docs/ai_hasznalat.md](docs/ai_hasznalat.md).
