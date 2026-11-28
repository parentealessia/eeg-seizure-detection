# Rilevamento di crisi epilettiche da EEG (CHB-MIT)

Progetto personale di machine learning su segnali EEG pubblici: riconoscere automaticamente le crisi epilettiche in registrazioni EEG di pazienti pediatrici.

> **Stato:** pipeline completa su 8 casi di CHB-MIT: feature + Random Forest e rete neurale convoluzionale 1D sul segnale grezzo, con valutazione paziente-specifica e cross-paziente.

- [x] Esplorazione dei dati e lettura delle annotazioni (notebook 01)
- [x] Preparazione: canali, filtro, finestre, etichette (notebook 02)
- [x] Estrazione delle feature (notebook 03)
- [x] Primo modello: Random Forest paziente-specifico (notebook 04)
- [x] Estensione a più pazienti e valutazione cross-paziente (notebook 05)
- [x] Rete neurale convoluzionale 1D sul segnale grezzo (notebook 06)
- [x] Export dei dati per la demo interattiva (notebook 07)

**Demo interattiva:** [apri la demo](https://parentealessia.github.io/eeg-seizure-detection/) — una crisi reale di chb01 rivista come su un monitor, con le probabilità dei tre modelli e il momento dell'allarme.

---

## Obiettivo

Costruire un sistema che, dato un tracciato EEG, segnali **quando è in corso una crisi epilettica**.

Si tratta di **rilevamento** (riconoscere una crisi mentre avviene), non di **predizione** (prevederla prima che inizi), che è un problema diverso e molto più difficile.

## Dati

**CHB-MIT Scalp EEG Database** (PhysioNet, accesso libero): registrazioni EEG di soggetti pediatrici con crisi epilettiche, raccolte al Children's Hospital di Boston, con inizio e fine di ogni crisi annotati da esperti.

- 24 casi (chb01–chb24) da 23 soggetti: **chb21 è la stessa paziente di chb01**, registrata circa un anno e mezzo dopo. Nelle valutazioni tra pazienti i due casi vanno tenuti sempre dalla stessa parte (tutti e due in addestramento o tutti e due in test).
- Frequenza di campionamento 256 Hz, montaggio bipolare.
- Circa 43 GB in totale: i dati **non sono inclusi** in questo repository e vengono scaricati da PhysioNet all'interno dei notebook.

### Statistiche della paziente chb01

| Voce | Valore |
|---|---|
| Ore di registrazione | circa 40,5 |
| Finestre da 4 s | 36.496 |
| Finestre di crisi | 112 |
| Finestre normali | 36.276 |
| Finestre escluse (post-crisi o ambigue) | 108 |
| Rapporto crisi : normali | **1 : 324** |

Le crisi sono circa lo 0,3% dei dati. Per questo **l'accuracy non è una metrica adatta**: un modello che rispondesse sempre "nessuna crisi" otterrebbe il 99,7% senza rilevare nulla.

## Metodo

```
file EDF ──► 18 canali standard ──► filtro 0,5–40 Hz ──► finestre da 4 s ──► etichette ──► feature ──► modello
```

1. **Canali.** Per ogni file si tengono i 18 canali del montaggio bipolare "a doppia banana", nello stesso ordine. Si gestiscono il canale duplicato `T8-P8` e i canali vuoti `-`. I file a cui manca un canale vengono saltati (per chb01: nessuno).
2. **Filtro passa-banda 0,5–40 Hz.** Rimuove derive lente, rumore muscolare e l'interferenza della rete elettrica (60 Hz negli Stati Uniti).
3. **Finestre** consecutive da 4 secondi, senza sovrapposizione.
4. **Etichette.** Una finestra è *crisi* se almeno metà cade dentro una crisi annotata. Sono **escluse** le finestre ambigue (sovrapposizione minore del 50%) e quelle nei 60 secondi successivi alla fine di una crisi (fase post-critica, con tracciato ancora alterato).
5. **Feature**, 7 per canale, 126 per finestra:
   - log10 della potenza nelle bande delta (0,5–4 Hz), theta (4–8), alfa (8–13), beta (13–30);
   - ampiezza (deviazione standard);
   - lunghezza della linea;
   - entropia spettrale.

### Scelte di progetto

| Parametro | Valore | Motivazione |
|---|---|---|
| Canali | 18 (doppia banana) | presenti in quasi tutti i file; input di forma fissa |
| Filtro | 0,5–40 Hz | contiene i ritmi utili al rilevamento delle crisi |
| Finestra | 4 s, nessuna sovrapposizione | compromesso tra informazione e precisione temporale |
| Soglia etichetta | ≥ 50% della finestra in crisi | regola semplice e simmetrica |
| Post-crisi escluso | 60 s | evita di etichettare come normale un tracciato ancora alterato |

Sono scelte dichiarate, non valori clinici: l'effetto di valori diversi verrà valutato.

## Valutazione

- **Divisione dei dati mai casuale.** Le finestre vicine nel tempo sono quasi identiche: dividere a caso gonfierebbe i risultati. Si divide **per registrazione** (modello paziente-specifico) e, in seguito, **per paziente** (modello cross-paziente).
- **Metriche a livello di evento:**
  - **sensibilità**: frazione di crisi rilevate;
  - **falsi allarmi all'ora**;
  - **latenza**: secondi tra l'inizio annotato della crisi e il primo allarme.

## Risultati

### Analisi esplorativa delle feature (chb01)

- Nella crisi di `chb01_03.edf` (2996–3036 s) la potenza media sui canali aumenta in tutte le bande rispetto a un tratto normale della stessa durata: **delta × 18,3**, theta × 10,7, beta × 9,2, alfa × 5,3.
- Lungo l'ora di registrazione, **ampiezza** e **lunghezza della linea** mostrano il picco più netto in corrispondenza della crisi, e reagiscono già nelle prime 1–2 finestre.
- Nello stesso file un lungo periodo senza crisi (circa minuti 3–29) presenta potenza delta e ampiezza elevate ed entropia bassa, probabilmente per un cambiamento di stato del soggetto. In quel periodo la lunghezza della linea resta bassa: è un esempio della necessità di combinare più feature.
- Dopo la crisi le feature restano alterate per circa 60–90 secondi.
- Su tutte le finestre di chb01 le 7 feature differiscono in media tra crisi e normalità (l'entropia spettrale è più bassa durante le crisi), ma le distribuzioni si sovrappongono: nessuna feature separa da sola i due gruppi.

### Primo modello: Random Forest paziente-specifico (chb01)

**Impostazioni.** Random Forest con 200 alberi e pesi di classe bilanciati. Validazione incrociata per registrazione: un fold per ognuno dei 7 file con crisi, con i file senza crisi distribuiti a rotazione, così ogni file è provato una sola volta da un modello che non l'ha mai visto. Allarme quando almeno **K = 2** finestre consecutive superano la **soglia 0,5**. Entrambi i valori sono stati fissati prima di guardare i risultati.

| Metrica | Risultato |
|---|---|
| Crisi rilevate | **7 su 7** |
| Falsi allarmi | **0 in 40,6 ore** |
| Latenza mediana | **12 s** (da 9 a 24 s) |

**Finestra per finestra** (soglia 0,5): sensibilità 0,65, specificità 0,9999, precisione 0,95. L'accuracy del modello è 0,9988, contro 0,9969 di un classificatore che risponde sempre "normale" senza trovare nessuna crisi: con questo sbilanciamento l'accuracy non è informativa.

**Osservazioni:**

- nei 35 file senza crisi (circa 35 ore) non è scattato nessun allarme;
- la richiesta di 2 finestre consecutive elimina i picchi isolati: con K = 1 i falsi allarmi arrivano a circa 1 all'ora con soglie basse;
- con K = 2 il risultato è identico (7/7, 0 falsi allarmi, 12 s) per tutte le soglie tra 0,15 e 0,6: non dipende da una scelta fortunata della soglia;
- le feature più usate dal modello sono la potenza in banda theta, l'ampiezza e la potenza in banda delta.

**Cautele:** una sola paziente, considerata tra le più semplici del dataset; modello paziente-specifico; solo 7 crisi. Con zero falsi allarmi in 40,6 ore, il tasso reale potrebbe comunque arrivare a circa 0,07 all'ora (regola del 3). Una crisi lunga ha generato più allarmi consecutivi: serve un periodo di silenzio dopo ogni allarme.

### Più pazienti: paziente-specifico contro cross-paziente (notebook 05)

**Dati.** 8 casi (chb01, chb02, chb03, chb05, chb08, chb10, chb21, chb23): circa 282 ore, 45 crisi, nessun file escluso. I casi sono raggruppati in **7 soggetti**, perché chb01 e chb21 sono la stessa persona; nella valutazione cross-paziente i due casi sono sempre esclusi insieme. Stessa ricetta per tutte le valutazioni: Random Forest con 100 alberi, tutte le finestre di crisi e al massimo 20.000 finestre normali per allenamento, soglia 0,5 e K = 2.

| Valutazione | Crisi rilevate | Falsi allarmi all'ora |
|---|---|---|
| Paziente-specifico | **45 su 45** (100%) | 0,02 |
| Cross-paziente ("lascia fuori un soggetto") | 20 su 45 (44%) | 3,53 |
| Cross-paziente, feature normalizzate per paziente | **33 su 45** (73%) | **0,58** |

**Perché il cross-paziente è difficile.** Ogni soggetto ha un proprio livello di base: l'ampiezza mediana delle finestre normali va da circa 20 a circa 70 µV, e l'ampiezza in crisi di un soggetto può coincidere con quella normale di un altro. Il modello impara soglie assolute, quindi:

- nei soggetti con livello di base basso (chb03, chb23) non rileva nessuna crisi;
- nei soggetti con livello di base alto (chb05, chb10) rileva le crisi ma produce molti falsi allarmi (fino a 19 all'ora per chb05).

**Normalizzazione per paziente.** Ogni feature viene centrata sulla mediana del paziente e divisa per il suo scarto interquartile, usando i dati del paziente **senza etichette**. È un'ipotesi realistica se il sistema può registrare un po' di EEG del nuovo paziente prima di entrare in funzione. Le crisi rilevate salgono dal 44% al 73% e i falsi allarmi scendono di circa 6 volte: chb03 e chb23 passano da 0 a 6 e 7 crisi su 7, i falsi allarmi di chb05 da 19 a 1,6 all'ora. Un soggetto peggiora (chb08, da 5 a 2 crisi su 5). La curva sensibilità/falsi allarmi migliora per qualsiasi soglia.

**Cautele:** 7 soggetti e 45 crisi; casi con montaggio variabile (chb12–chb19) esclusi; soglia non ottimizzata per il modello normalizzato.

### Rete neurale convoluzionale 1D sul segnale grezzo (notebook 06)

**Modello.** Invece delle 126 feature, la rete riceve direttamente le finestre di EEG: 18 canali × 512 campioni (filtro 0,5–40 Hz, ricampionamento a 128 Hz). Il segnale è normalizzato per paziente e per canale (mediana e scarto interquartile, senza etichette). Architettura: 4 blocchi Conv1d + BatchNorm + ReLU + MaxPool (32, 64, 128, 128 filtri), media nel tempo, Dropout e uno strato lineare; circa 142.000 parametri. Addestramento in PyTorch su GPU (Colab T4): 10 epoche, Adam, batch bilanciati metà crisi e metà normali, data augmentation (ampiezza × 0,8–1,2 e rumore). Stessa valutazione del notebook 05: "lascia fuori un soggetto", soglia 0,5 e K = 2 fissati prima.

| Modello (cross-paziente) | Crisi rilevate | Falsi allarmi all'ora |
|---|---|---|
| Random Forest, feature originali | 20 su 45 (44%) | 3,53 |
| Random Forest, feature normalizzate | 33 su 45 (73%) | **0,58** |
| CNN 1D, segnale normalizzato | **40 su 45** (89%) | 2,63 |

**Osservazioni:**

- alla soglia 0,5 la CNN trova più crisi (11 su 11 per chb01, 5 su 5 senza falsi allarmi per chb08) ma fa circa 4–5 volte più falsi allarmi;
- sulla curva sensibilità/falsi allarmi CNN e Random Forest normalizzato sono quasi sovrapposti, con la CNN leggermente avanti sotto 1 falso allarme all'ora: il miglioramento principale nel cross-paziente viene dalla **normalizzazione per paziente**, più che dal tipo di modello;
- la CNN è poco calibrata: produce probabilità molto estreme (perdita di addestramento quasi zero) e alcuni picchi isolati vicini a 1, quindi la soglia 0,5 per lei è troppo bassa;
- i due modelli sbagliano su soggetti e in momenti diversi: una loro combinazione è un possibile passo successivo.

**Cautele:** una sola corsa della rete (risultati sensibili al seme), 45 crisi, iperparametri e soglia non ottimizzati; la soglia della CNN andrebbe scelta su soggetti di validazione separati.

## Struttura del repository

```
├── notebooks/
│   ├── 01_esplorazione_dati.ipynb
│   ├── 02_preparazione_dati.ipynb
│   ├── 03_feature.ipynb
│   ├── 04_random_forest.ipynb
│   ├── 05_cross_paziente.ipynb
│   ├── 06_cnn.ipynb
│   └── 07_demo.ipynb
├── src/
│   └── eeg_utils.py        # funzioni riutilizzabili: canali, filtro, finestre, etichette, feature, valutazione
├── docs/
│   └── index.html          # demo interattiva (GitHub Pages)
└── README.md
```

## Come eseguire

I notebook sono pensati per **Google Colab**:

1. aprire un notebook in Colab;
2. eseguire le celle in ordine: il notebook collega Google Drive, installa le librerie e scarica i dati della paziente da PhysioNet;
3. i risultati intermedi (tabelle, feature, previsioni) vengono salvati su Drive e letti dai notebook successivi.

Librerie principali: MNE-Python, NumPy, SciPy, pandas, scikit-learn, PyTorch, Matplotlib. Il notebook 06 richiede un runtime con GPU (in Colab: Runtime → Cambia tipo di runtime → GPU T4).

## Limiti

- Sono analizzati 7 soggetti su 23; i casi con montaggio dei canali variabile sono esclusi.
- La rete neurale è stata allenata una sola volta e non è calibrata; soglia e iperparametri non sono stati ottimizzati.
- Le etichette dipendono dalle annotazioni originali e da scelte di progetto (soglia, esclusione post-crisi).
- È un progetto a scopo di studio, **non uno strumento clinico**.

## Riferimenti

- Shoeb, A. H. (2009). *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*. PhD Thesis, Massachusetts Institute of Technology.
- Goldberger, A. L. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220.
- CHB-MIT Scalp EEG Database: https://physionet.org/content/chbmit/1.0.0/

## Autrice

**Alessia Parente** — Information engineering for digital medicine, Università degli Studi di Salerno · [github.com/parentealessia](https://github.com/parentealessia)
