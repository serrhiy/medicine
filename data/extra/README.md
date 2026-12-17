# Свої фото препаратів

**Додаткові фото до наявного запису:** `data/extra/<id>/фото.jpg`
(ідентифікатори — у `data/catalog/review.html` і `data/catalog/enrich_review.html`,
наприклад `micro_002` = «Стеатоз печінки»). Потім у треї «Перебудувати індекс» (або перезапустіть `atlas`).

**Фото для позиції переліку, якої немає ні в атласі, ні в зошитах:**
`data/extra/list_<N>_micro/фото.jpg` або `data/extra/list_<N>_macro/фото.jpg`, де N — номер у переліку
(список таких позицій — у `data/catalog/enrich_review.html`). Потім:

    python -m atlas.enrich
    atlas

Код змінювати не треба.
