"""Funzioni di supporto per il progetto CHB-MIT (rilevamento crisi epilettiche da EEG)."""
import re
import numpy as np
import pandas as pd
from scipy.signal import welch


def leggi_summary(testo):
    """Legge il file chbXX-summary.txt e restituisce una lista di dizionari:
    {file, n_crisi_dichiarate, crisi: [(inizio_s, fine_s), ...]}"""
    risultati = []
    for blocco in re.split(r"(?=File Name:)", testo):
        nome = re.search(r"File Name:\s*(\S+)", blocco)
        if not nome:
            continue
        inizi = [int(x) for x in re.findall(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", blocco)]
        fini = [int(x) for x in re.findall(r"Seizure\s*\d*\s*End Time:\s*(\d+)", blocco)]
        n_dich = re.search(r"Number of Seizures in File:\s*(\d+)", blocco)
        n_dich = int(n_dich.group(1)) if n_dich else 0
        if len(inizi) != n_dich or len(fini) != n_dich:
            print(f"ATTENZIONE {nome.group(1)}: dichiarate {n_dich} crisi, trovate {len(inizi)}/{len(fini)}")
        risultati.append({"file": nome.group(1), "n_crisi_dichiarate": n_dich,
                          "crisi": list(zip(inizi, fini))})
    return risultati


# I 18 canali del montaggio "a doppia banana", presenti in quasi tutti i file di CHB-MIT
CANALI_STANDARD = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1",     # catena temporale sinistra
                   "FP1-F3", "F3-C3", "C3-P3", "P3-O1",     # catena centrale sinistra
                   "FP2-F4", "F4-C4", "C4-P4", "P4-O2",     # catena centrale destra
                   "FP2-F8", "F8-T8", "T8-P8", "P8-O2",     # catena temporale destra
                   "FZ-CZ", "CZ-PZ"]                        # linea centrale


def scegli_canali(raw, canali=CANALI_STANDARD):
    """Tiene solo i canali richiesti, nell'ordine dato.
    Restituisce None se nel file ne manca qualcuno."""
    da_tenere, rinomina = [], {}
    for c in canali:
        if c in raw.ch_names:
            da_tenere.append(c)
        elif f"{c}-0" in raw.ch_names:          # MNE rinomina i doppioni: T8-P8 -> T8-P8-0 e T8-P8-1
            da_tenere.append(f"{c}-0")
            rinomina[f"{c}-0"] = c
        else:
            return None
    raw = raw.copy().pick(da_tenere)
    if rinomina:
        raw.rename_channels(rinomina)
    raw.reorder_channels(list(canali))
    return raw


def carica_edf(percorso):
    """Apre un file EDF e carica il segnale in memoria."""
    import mne
    return mne.io.read_raw_edf(percorso, preload=True, verbose="error")


def filtra(raw, bassa=0.5, alta=40.0):
    """Filtro passa-banda: tiene solo le frequenze tra `bassa` e `alta` Hz."""
    return raw.copy().filter(bassa, alta, verbose="error")


def taglia_finestre(dati, sfreq, durata_s):
    """Divide il segnale (canali x campioni) in finestre consecutive della stessa durata.
    Restituisce: finestre (n_finestre x canali x campioni) e il secondo d'inizio di ognuna.
    L'ultimo pezzo, se più corto di una finestra, viene scartato."""
    campioni_per_finestra = int(durata_s * sfreq)
    n_finestre = dati.shape[1] // campioni_per_finestra
    tagliato = dati[:, : n_finestre * campioni_per_finestra]
    finestre = tagliato.reshape(dati.shape[0], n_finestre, campioni_per_finestra).transpose(1, 0, 2)
    inizi_s = np.arange(n_finestre) * durata_s
    return finestre, inizi_s


def etichetta_finestre(inizi_s, durata_s, crisi_del_file, post_crisi_s=60):
    """Per ogni finestra decide:
       etichetta = 1 se almeno metà della finestra cade dentro una crisi, altrimenti 0;
       escludi   = True se la finestra è ambigua (tocca una crisi per meno di metà)
                   oppure cade nei `post_crisi_s` secondi dopo la fine di una crisi."""
    fini_s = inizi_s + durata_s
    etichette = np.zeros(len(inizi_s), dtype=int)
    escludi = np.zeros(len(inizi_s), dtype=bool)
    for inizio_crisi, fine_crisi in crisi_del_file:
        sovrapposizione = np.clip(np.minimum(fini_s, fine_crisi) - np.maximum(inizi_s, inizio_crisi), 0, None) / durata_s
        etichette[sovrapposizione >= 0.5] = 1
        escludi[(sovrapposizione > 0) & (sovrapposizione < 0.5)] = True
        escludi[(inizi_s >= fine_crisi) & (inizi_s < fine_crisi + post_crisi_s)] = True
    escludi[etichette == 1] = False
    return etichette, escludi


# Le bande di frequenza del cervello (Hz)
BANDE = {"delta": (0.5, 4), "theta": (4, 8), "alfa": (8, 13), "beta": (13, 30)}
NOMI_FEATURE = list(BANDE) + ["ampiezza", "lunghezza_linea", "entropia_spettrale"]


def calcola_feature(finestre, sfreq):
    """finestre: array (n_finestre x canali x campioni), in microvolt.
    Restituisce un array (n_finestre x canali x 7) con, per ogni canale:
      - log10 della potenza nelle bande delta, theta, alfa, beta;
      - ampiezza (deviazione standard);
      - lunghezza della linea (media del salto tra un campione e il successivo);
      - entropia spettrale (0 = energia tutta su una frequenza, 1 = sparsa su tutte)."""
    freq, psd = welch(finestre, fs=sfreq, nperseg=int(sfreq), axis=-1)   # spettro, risoluzione 1 Hz
    passo = freq[1] - freq[0]
    feature = []
    for bassa, alta in BANDE.values():
        dentro = (freq >= bassa) & (freq < alta)
        potenza = psd[..., dentro].sum(axis=-1) * passo
        feature.append(np.log10(potenza + 1e-12))
    feature.append(finestre.std(axis=-1))
    feature.append(np.abs(np.diff(finestre, axis=-1)).mean(axis=-1))
    utile = (freq >= 0.5) & (freq <= 40)
    p = psd[..., utile]
    p = p / (p.sum(axis=-1, keepdims=True) + 1e-12)
    feature.append(-(p * np.log2(p + 1e-12)).sum(axis=-1) / np.log2(p.shape[-1]))
    return np.stack(feature, axis=-1).astype(np.float32)


def nomi_colonne(canali, nomi_feature=NOMI_FEATURE):
    """Nomi delle colonne della tabella: un nome per ogni coppia canale-feature, es. 'FP1-F7_delta'."""
    return [f"{c}_{f}" for c in canali for f in nomi_feature]


def crea_fold(tutti_i_file, file_con_crisi):
    """Un fold per ogni file con crisi. I file senza crisi vengono distribuiti a turno tra i fold.
    Restituisce un dizionario {nome_file: numero_fold}."""
    fold = {f: i for i, f in enumerate(file_con_crisi)}
    senza_crisi = [f for f in tutti_i_file if f not in fold]
    for j, f in enumerate(senza_crisi):
        fold[f] = j % len(file_con_crisi)
    return fold


def eventi_allarme(prob, soglia, k):
    """prob: probabilità di crisi delle finestre di UN file, in ordine di tempo.
    Un allarme scatta quando almeno k finestre consecutive superano la soglia,
    e dura finché le finestre restano sopra la soglia.
    Restituisce una lista di coppie (indice prima finestra, indice ultima finestra)."""
    sopra = np.asarray(prob) >= soglia
    eventi, i, n = [], 0, len(sopra)
    while i < n:
        if sopra[i]:
            j = i
            while j < n and sopra[j]:
                j += 1
            if j - i >= k:
                eventi.append((i, j - 1))
            i = j
        else:
            i += 1
    return eventi


def valuta_eventi(predizioni, crisi, soglia, k, durata_s, post_crisi_s):
    """Valutazione a livello di evento.
    predizioni: tabella con colonne file, n_finestra, inizio_s, prob (tutte le finestre, anche quelle escluse).
    crisi: tabella con colonne file, inizio_s, fine_s.
    - una crisi è RILEVATA se almeno un allarme si sovrappone alla crisi;
    - un allarme che inizia nei post_crisi_s secondi dopo una crisi viene IGNORATO;
    - ogni altro allarme è un FALSO ALLARME.
    La latenza è il tempo tra l'inizio della crisi e il momento in cui l'allarme scatta
    (fine della k-esima finestra sopra soglia)."""
    falsi, righe = 0, []
    for nome_file, tab in predizioni.groupby("file"):
        tab = tab.sort_values("n_finestra")
        inizi = tab["inizio_s"].to_numpy()
        crisi_f = crisi[crisi["file"] == nome_file][["inizio_s", "fine_s"]].to_numpy()
        rilevata = {i: None for i in range(len(crisi_f))}
        for a, b in eventi_allarme(tab["prob"].to_numpy(), soglia, k):
            t_inizio, t_fine = inizi[a], inizi[b] + durata_s
            t_scatto = inizi[a] + k * durata_s
            vero = False
            for i, (ci, cf) in enumerate(crisi_f):
                if t_inizio < cf and t_fine > ci:
                    vero = True
                    if rilevata[i] is None:
                        rilevata[i] = t_scatto - ci
            if vero:
                continue
            if any(cf <= t_inizio < cf + post_crisi_s for _, cf in crisi_f):
                continue
            falsi += 1
        for i, (ci, cf) in enumerate(crisi_f):
            righe.append({"file": nome_file, "inizio_s": ci, "fine_s": cf,
                          "rilevata": rilevata[i] is not None, "latenza_s": rilevata[i]})
    per_crisi = pd.DataFrame(righe)
    ore = len(predizioni) * durata_s / 3600
    latenze = per_crisi.loc[per_crisi["rilevata"], "latenza_s"]
    riassunto = {"crisi_totali": len(per_crisi),
                 "crisi_rilevate": int(per_crisi["rilevata"].sum()),
                 "sensibilita": float(per_crisi["rilevata"].mean()) if len(per_crisi) else float("nan"),
                 "falsi_allarmi": falsi,
                 "ore": ore,
                 "falsi_allarmi_ora": falsi / ore,
                 "latenza_mediana_s": float(latenze.median()) if len(latenze) else float("nan")}
    return riassunto, per_crisi


def prepara_paziente(paziente, cartella_dati, cartella_tabelle, durata_s=4, filtro_hz=(0.5, 40.0),
                     post_crisi_s=60, cancella_dopo=True):
    """Scarica un paziente da PhysioNet, calcola finestre, etichette e feature per tutti i suoi file
    e salva su Drive feature_<paziente>.parquet e crisi_<paziente>.csv.
    Se il file delle feature esiste già, non fa niente (così il lavoro si può riprendere)."""
    import subprocess, shutil
    from pathlib import Path
    cartella_dati, cartella_tabelle = Path(cartella_dati), Path(cartella_tabelle)
    uscita = cartella_tabelle / f"feature_{paziente}.parquet"
    if uscita.exists():
        return {"paziente": paziente, "stato": "già pronto"}

    cartella = cartella_dati / paziente
    subprocess.run(["aws", "s3", "sync", "--no-sign-request", "--only-show-errors",
                    f"s3://physionet-open/chbmit/1.0.0/{paziente}/", str(cartella)], check=True)

    testo = (cartella / f"{paziente}-summary.txt").read_text()
    crisi_per_file = {r["file"]: r["crisi"] for r in leggi_summary(testo)}
    colonne = nomi_colonne(CANALI_STANDARD)
    pezzi, righe_crisi, saltati = [], [], []

    for f in sorted(cartella.glob("*.edf")):
        raw = scegli_canali(carica_edf(f))
        if raw is None:
            saltati.append(f.name)
            continue
        raw = filtra(raw, *filtro_hz)
        sfreq = raw.info["sfreq"]
        finestre, inizi = taglia_finestre(raw.get_data().astype(np.float32) * 1e6, sfreq, durata_s)
        crisi_f = crisi_per_file.get(f.name, [])
        etichette, escludi = etichetta_finestre(inizi, durata_s, crisi_f, post_crisi_s)
        feat = calcola_feature(finestre, sfreq)
        tab = pd.DataFrame(feat.reshape(len(feat), -1), columns=colonne)
        tab.insert(0, "paziente", paziente)
        tab.insert(1, "file", f.name)
        tab.insert(2, "n_finestra", np.arange(len(feat)))
        tab.insert(3, "inizio_s", inizi)
        tab.insert(4, "etichetta", etichette)
        tab.insert(5, "escludi", escludi)
        pezzi.append(tab)
        for a, b in crisi_f:
            righe_crisi.append({"paziente": paziente, "file": f.name, "inizio_s": a, "fine_s": b, "durata_s": b - a})

    dati = pd.concat(pezzi, ignore_index=True)
    dati.to_parquet(uscita, index=False)
    pd.DataFrame(righe_crisi, columns=["paziente", "file", "inizio_s", "fine_s", "durata_s"]).to_csv(
        cartella_tabelle / f"crisi_{paziente}.csv", index=False)
    if cancella_dopo:
        shutil.rmtree(cartella, ignore_errors=True)
    return {"paziente": paziente, "stato": "preparato", "file_usati": dati["file"].nunique(),
            "file_saltati": len(saltati), "ore": len(dati) * durata_s / 3600, "crisi": len(righe_crisi)}


def allena_rf(addestramento, colonne, max_normali=20000, n_alberi=100, seme=0):
    """Allena un Random Forest bilanciato.
    Usa tutte le finestre di crisi e al massimo `max_normali` finestre normali scelte a caso
    (sottocampionamento: rende l'allenamento più veloce e riduce lo sbilanciamento)."""
    from sklearn.ensemble import RandomForestClassifier
    crisi = addestramento[addestramento["etichetta"] == 1]
    normali = addestramento[addestramento["etichetta"] == 0]
    if len(normali) > max_normali:
        normali = normali.sample(max_normali, random_state=seme)
    insieme = pd.concat([crisi, normali])
    modello = RandomForestClassifier(n_estimators=n_alberi, class_weight="balanced_subsample",
                                     min_samples_leaf=2, n_jobs=-1, random_state=seme)
    modello.fit(insieme[colonne].to_numpy(), insieme["etichetta"].to_numpy())
    return modello
