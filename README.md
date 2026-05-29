# Audio Compression Analyzer

Valós idejű CLI eszköz, amely **WASAPI loopback** segítségével figyeli a hangkártya kimenetét, spektrális jellemzőket von ki, és egy **neurális hálóval** (MLP) becsüli meg, hogy az aktuális hang hány százalékkal tömöríthető FLAC, MP3-128 és Opus-64 formátumban.

```
┌─────────────────────────────────────────────────────────┐
│   Audio Compression Analyzer  ·  ML Engine v1.0         │
└─────────────────────────────────────────────────────────┘

  Signal  [######################----------]  -18.3 dBFS

  Spektrális jellemzők
  Entrópia    [###########-------------]  0.461  tonális
  Laposság    [#######-----------------]  0.291  (hangszer/ének)
  Centroid    [##########--------------]  2847 Hz
  Rolloff-95  [##################------]  15320 Hz
  HF arány    [###---------------------]  12.4 %
  ZCR         [####--------------------]  0.171

  Információelméleti korlát
  Amplitúdó entrópia :  9.14 bit/minta  (max 16)
  PCM bitráta        : 1536 kbps
  Elméleti max (veszteségmentes): 42.9 % tömörítés

  ML Becslés — neurális háló (3 réteg, 8→16→8→3)
  ┌───────────────────────────────────────────────────────┐
  │ FLAC  (veszteségmentes)  :  48.3 %  [###########-----]
  │ MP3   (128 kbps)         :  91.2 %  [####################]
  │ Opus  (64 kbps)          :  94.7 %  [####################]
  └───────────────────────────────────────────────────────┘
```

## Követelmények

- **Windows 10/11** (WASAPI loopback csak Windowson érhető el)
- **CMake** ≥ 3.16
- **MinGW-W64** (g++ 13+) vagy MSVC 2019+
- Nincs külső könyvtárfüggőség — csak a Windows SDK

## Fordítás

```bat
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

MSVC esetén:

```bat
cmake -B build
cmake --build build --config Release
```

Az executable helye: `build\audiocomp.exe`

## Futtatás

```bat
build\audiocomp.exe
```

A program azonnal csatlakozik az alapértelmezett hangkártya kimenetéhez. Ha valami szól a gépen (zene, videó, podcast), a statisztikák valós időben frissülnek 150 ms-enként. Kilépés: **Ctrl+C**.

> Ha csend van, a tömörítési becslés maximális értéket mutat — a csend közel 100%-ig tömöríthető.

## Hogyan működik

### 1. WASAPI loopback capture

A Windows Audio Session API (WASAPI) loopback módja lehetővé teszi, hogy azt rögzítsük, amit a hangkártya éppen lejátszik — nem a mikrofont, hanem a rendszer kimenetét. Ez külső szoftver (pl. VB-Cable) nélkül működik.

### 2. FFT és feature extraction

Minden ~170 ms-os hangszeleten (frame) a következő jellemzőket számítja ki:

| Jellemző | Számítás | Értelmezés |
|---|---|---|
| **Spektrális entrópia** | Shannon-entrópia a normalizált magnitúdó-spektrumon | 0 = tiszta szinusz, 1 = fehér zaj |
| **Wiener-laposság** | geometriai / aritmetikai átlag arány | 0 = tónusos, 1 = zaj-szerű |
| **Spektrális centroid** | energiasúlyozott frekvencia-átlag | hol koncentrálódik a hang |
| **Spektrális rolloff** | 95%-os kumulatív energiapont | legmagasabb releváns frekvencia |
| **ZCR** | előjelváltások aránya | durva frekvencia-indikátor |
| **HF arány** | energia 8 kHz felett | magasfrekvenciás tartalom |
| **Amplitúdó entrópia** | Shannon-entrópia a 256-bines amplitúdó-hisztogramon | információelméleti tömörítési korlát |
| **Silence ratio** | RMS alapú csenddetektor | — |

Az FFT Cooley–Tukey radix-2 algoritmussal, Hann-ablakozással fut, külső könyvtár nélkül.

### 3. ML becslés — MLP neurális háló

A 8 jellemzőt egy **3 rétegű, előrecsatolt neurális háló** dolgozza fel:

```
Bemenet (8)  →  Rejtett réteg 1 (16, ReLU)  →  Rejtett réteg 2 (8, ReLU)  →  Kimenet (3, sigmoid)
```

A súlyok domain-knowledge alapján vannak inicializálva:
- Magas spektrális entrópia + magas Wiener-laposság → kis tömöríthetőség
- Tónusos tartalom (zenei hangok, ének) → közepes–nagy tömöríthetőség
- Csend → maximális tömöríthetőség

A három kimenet különböző codec-tartományokra van skálázva:

| Kimenet | Tartomány | Megjegyzés |
|---|---|---|
| FLAC | 15–75 % | Tartalomtól erősen függ |
| MP3-128 | 82–94 % | Bitráta-arány alapján fix alsó korlát |
| Opus-64 | 90–97 % | Legjobb tömörítési hatásfok |

### 4. Információelméleti korlát

Az amplitúdó-entrópia alapján Shannon tétele szerint a veszteségmentes tömörítés elméleti maximuma:

```
max_tömörítés = 1 - (H_amplitúdó / 16 bit)
```

Ez a tényleges matematikai korlát — ennél jobban egyetlen veszteségmentes codec sem tömöríthet.

## Fájlstruktúra

```
├── main.cpp        — teljes forráskód (WASAPI + FFT + MLP + UI)
├── CMakeLists.txt  — build konfiguráció
└── README.md
```

## Ismert korlátok

- Csak Windows 10/11 rendszeren fut (WASAPI loopback)
- A neurális háló súlyai kézzel vannak hangolva, nem valódi adatokon tanítva — a becslések tájékoztató jellegűek
- 32-bites float feldolgozás (elegendő audiós célokra)
