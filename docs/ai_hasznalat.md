# Generatív MI-eszközök használata

A projekt követelményei szerint a generatív MI-eszközök használatát dokumentálni kell.

| Eszköz | Mire használtam | Mit ellenőriztem vagy módosítottam én |
|---|---|---|
| Claude (Anthropic) | Témaötletek; a teljes kódváz (adatletöltés, adattisztítás és csoportos felosztás, baseline, saját CNN, transfer learning, tanítás, kiértékelés, Grad-CAM, Gradio demó); a Colab-lépések; az eredmények elemzése (hibák csoportosítása, az adatszivárgás felismerése a fájlnevekből); a README és a prezentáció szövege | Én választottam a témát a javasolt lehetőségek közül; én futtattam le Colabban az adatelőkészítést és minden tanítást; a duplikátumriport alapján döntöttünk a pHash-küszöb csökkentéséről (6 → 4); én töltöttem fel a repót. A kódot és a döntéseket átnéztem, a bemutatóra felkészültem rájuk. |

A commitok üzenetében a „Co-Authored-By: Claude” sor jelzi az MI közreműködését.

## Amit érteni kell (a bemutatón kérdezhetnek róla)
- Miért kell csoportos felosztás, és mi az adatszivárgás ebben az adatkészletben.
- Hogyan működik a perceptual hash, és miért forgatásinvariáns.
- A saját CNN felépítése, és miért van BatchNorm, dropout és global average pooling.
- Feature extraction és fine-tuning különbsége; miért kis learning rate a fine-tuningnál; miért marad befagyasztva a BatchNorm.
- Miért a macro F1 a fő mérőszám, és miért fontos külön a romlott osztály recallja.
- Hogyan számolja a Grad-CAM a hőtérképet (gradiensek csatornánkénti átlaga, súlyozott összeg, ReLU).
