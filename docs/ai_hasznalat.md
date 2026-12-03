# Generatív MI-eszközök használata

A projekt követelményei szerint a generatív MI-eszközök használatát dokumentálni kell.

| Eszköz | Mire használtam | Mit ellenőriztem vagy módosítottam én |
|---|---|---|
| Claude (Anthropic) | Témaválasztás, repószerkezet, a kezdeti kódváz (adatelőkészítés, modellek, tanítás, kiértékelés, Grad-CAM, Gradio demó) és a README váza | *(kitöltendő: mit néztél át, mit írtál át, mit értettél meg; pl. a csoportos felosztás működése, az EfficientNet fine-tuning BatchNorm-kezelése)* |

## Amit érteni kell (a bemutatón kérdezhetnek róla)
- Miért kell csoportos felosztás, és mi az adatszivárgás ebben az adatkészletben.
- Hogyan működik a perceptual hash, és miért forgatásinvariáns.
- A saját CNN felépítése, és miért van BatchNorm, dropout és global average pooling.
- Feature extraction és fine-tuning különbsége; miért kis learning rate a fine-tuningnál; miért marad befagyasztva a BatchNorm.
- Miért a macro F1 a fő mérőszám, és miért fontos külön a romlott osztály recallja.
- Hogyan számolja a Grad-CAM a hőtérképet (gradiensek csatornánkénti átlaga, súlyozott összeg, ReLU).
