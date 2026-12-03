# Dataset Attribution & Download Guide (Phase 2)

## Dataset Information

- **Dataset Name:** Spoiled and fresh fruit inspection dataset
- **DOI:** `10.17632/6ps7gtp2wg.1`
- **URL:** https://data.mendeley.com/datasets/6ps7gtp2wg/1
- **Authors:** Cesar Giovany Pachon Suescun, Javier Orlando Pinzón Arenas, Robinson Jiménez-Moreno
- **Institution:** Universidad Militar Nueva Granada
- **Publish Date:** 2020-11-01
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — https://creativecommons.org/licenses/by/4.0/

### CC BY 4.0 Attribution Notice

This project uses portions of the *"Spoiled and fresh fruit inspection dataset"* (**FRUIT-16K**) by Cesar Giovany Pachon Suescun, Javier Orlando Pinzón Arenas, and Robinson Jiménez-Moreno (`DOI: 10.17632/6ps7gtp2wg.1`), licensed under **CC BY 4.0**. Reference publication: César G. Pachón-Suescún, Javier O. Pinzón-Arenas, and Robinson Jiménez-Moreno, *"Fruit Identification and Quality Detection by Means of DAG-CNN"*, *IJASEIT* (2020).

The extracted archive places 16 folders under `FRUIT-16K/`: `F_<Fruit>` (**Fresh**) and `S_<Fruit>` (**Spoiled**) across 8 fruit types (1,000 images each, 16,000 total). Changes made for FreshGuard AI Phase 2 include selecting the **Banana**, **Mango**, and **Tomato** subsets (`F_Banana`, `S_Banana`, `F_Mango`, `S_Mango`, `F_Tomato`, `S_Tomato`), deduplicating/grouping near-identical images to prevent split leakage, and mapping `F_` -> `fresh` and `S_` -> `spoiled`.

---

## Why Manual Download Is Required

Investigation of Mendeley Data's endpoints for `6ps7gtp2wg/1` confirmed:
1. Dataset metadata is publicly readable at `https://data.mendeley.com/public-api/datasets/6ps7gtp2wg`.
2. Direct full-archive ZIP download (`prod-dcd-datasets-cache-zipfiles`) returns HTTP `403 Forbidden` without a browser session, the authenticated v2 API returns `401 Unauthorized`, and the unauthenticated public API does not expose human-readable folder names (`400 Bad Request` on `/folders`).
3. Therefore, downloading the ZIP archive via the Mendeley Data web page is required to preserve the exact official folder structure and class labels.

---

## Exact Windows Download & Extraction Instructions

1. Open your browser and navigate to:
   `https://data.mendeley.com/datasets/6ps7gtp2wg/1`
2. Click **Download All** to download the dataset ZIP archive (approx. 95–100 MB).
3. Extract the downloaded ZIP archive into:
   `d:\FreshGuard-AI\data\raw\mendeley_fruit_inspection\`
4. Verify the extracted folder contains the fruit directories (for example, `Banana`, `Mango`, `Tomato`, etc. — the verification script will inspect and report the exact directory tree found on disk).
5. Run the dataset verification and preparation script from `d:\FreshGuard-AI`:

```powershell
.\backend\.venv\Scripts\python.exe -m ml.vision.prepare_dataset --raw-dir data\raw\mendeley_fruit_inspection --inspect-only
```

Once verified, generate the leak-free train/validation/test split:

```powershell
.\backend\.venv\Scripts\python.exe -m ml.vision.prepare_dataset --raw-dir data\raw\mendeley_fruit_inspection --output-dir data\processed\freshguard_v1
```
