# Intégration Data-Avalanche & Camptocamp Sérac

NivoDiff dispose d'un pipeline unifié, sans fuite de données, pour évaluer et tester l'intégration d'incidents/accidents d'avalanche géolocalisés (**Camptocamp Sérac** et futurs exports autorisés **Data-Avalanche.org**).

## 1. Formats supportés pour un export Data-Avalanche autorisé

Déposer l'export localement dans `data/raw/data_avalanche/` (dossier ignoré par Git — aucune donnée brute tierce n'est redistribuée).

[`load_data_avalanche_export`](../src/nivodiff/data/avalanche_events.py) accepte directement :
- **CSV / TSV** (séparateur `,` ou `;` auto-détecté, UTF-8 / Latin-1, dates `YYYY-MM-DD` ou `DD/MM/YYYY`),
- **JSON** (liste d'objets ou enveloppe `{"avalanches": [...]}` / `{"events": [...]}` / `{"data": [...]}`),
- **GeoJSON** (`FeatureCollection` de `Point`, `Polygon` ou `MultiPolygon` — centroïde extrait automatiquement),
- **Parquet**.

Champs reconnus automatiquement (alias français/anglais, insensible aux accents et à la casse) :
- **Obligatoires** : date (`date`, `date_evenement`, `date_avalanche`), coordonnées (`lon`/`lat` WGS84 **ou** `x`/`y` Lambert-93 `EPSG:2154` converti automatiquement en WGS84).
- **Optionnels** : `id`/`fiche_id`, `altitude`/`alt_depart`, `orientation`/`exposition` (`N`, `NO`, `O`, `SO`, degrés), `pente`/`pente_depart`, `declenchement`/`cause`, `type_avalanche`/`neige`, `taille`, `gravite`, `risque`/`bera`, `emportes`/`victimes`, `titre`, `description`.

## 2. Lancer le benchmark complet en une commande

```bash
# Camptocamp Sérac (collecte respectueuse via API publique + cache local)
PYTHONPATH=. .venv/bin/python scripts/eval_avalanche_incidents.py --source serac

# Data-Avalanche (dès réception de l'export autorisé)
PYTHONPATH=. .venv/bin/python scripts/eval_avalanche_incidents.py \
  --source data_avalanche \
  --input data/raw/data_avalanche/export.csv \
  --aug-weights 0.5,1.0,2.0
```

Le script exécute automatiquement :
1. **Assignation aux 36 massifs BRA** via les polygones officiels Météo-France/EAWS.
2. **Déduplication spatio-temporelle stricte** (même jour & distance $\le 1{,}5\,\mathrm{km}$ contre Camptocamp et Skitour, plus doublons internes $\le 1{,}0\,\mathrm{km}$).
3. **Diagnostic géométrique de la zone de départ** : comparaison pente rapportée vs MNT 30 m vs IGN RGE ALTI ~8 m (`ign_slope_8m`, `ign_slope_max30m`).
4. **Benchmark hors-échantillon 9 hivers LOSO (0 % fuite)** : séparation des incidents secs strictement inédits ($y = 1$) contre les sorties confirmées *RAS* ($y = 0$), avec intervalles de confiance bootstrap appariés face au BERA structuré.
5. **Test d'augmentation CV sans fuite** (LOSO 9 hivers & Spatial 7 régions) : ajout des incidents uniquement dans les plis d'entraînement pour mesurer l'impact exact sur Camptocamp et Skitour avant toute décision d'intégration en production.
