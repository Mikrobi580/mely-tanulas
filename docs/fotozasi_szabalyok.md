# Saját fotók: szabályok

Cél: osztályonként **legalább 25–30 kép** (összesen ~150–180), amelyek **valós körülményeket** mutatnak.

## Mappák
```
data/own/fresh_apple/    data/own/rotten_apple/
data/own/fresh_banana/   data/own/rotten_banana/
data/own/fresh_orange/   data/own/rotten_orange/
```

## Szabályok
- Egy képen **egy** gyümölcs legyen, nagyjából középen, és a kép legalább felét töltse ki.
- **Változatos háttér:** legalább 4 féle (konyhapult, fehér papír, fa asztal, tányér, kéz). Jegyezd fel, melyik képen melyik háttér van, mert a hibaelemzésben hasznos lesz.
- **Változatos fény:** nappali fény, lámpafény, kicsit sötétebb.
- Ugyanarról a gyümölcsről legfeljebb 2–3 kép, különböző szögből. Az ilyen képeket érdemes egy almappába tenni (pl. `rotten_apple/alma01_1.jpg`, `alma01_2.jpg`), hogy a hibaelemzésnél azonosítható legyen.
- „Romlott”: látható penész, barna, rothadó, puha folt, ráncos, beesett héj. A **határeseteket** (pár barna pötty, enyhe ütődés) külön jelöld a fájlnévben (`_hatareset`), mert ezeken érdemes külön megnézni a modellt.
- Commit előtt kicsinyítsd a fotókat a repó mérete miatt: `python src/resize_own.py` (max 1024 px, JPEG).
  iPhone-on a HEIC fájlokat előbb JPEG-be kell konvertálni, vagy állítsd a kamerát „Legkompatibilisebb” formátumra.
- Ne legyen a képen arc vagy személyes adat.

## Mire valók
Kizárólag a végső teszthez (`own_test`). Tanításra és modellválasztásra **nem** használjuk őket, így függetlenül mérik, mennyire általánosít a modell.
