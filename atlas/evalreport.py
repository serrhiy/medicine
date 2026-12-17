"""Render reports/eval.md from the evaluation dictionaries."""

from __future__ import annotations

import json
import math
from pathlib import Path


def _p(x, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{100 * x:.{digits}f}"


SET_NAMES = {
    "same": "тот же снимок, другое отображение",
    "loo": "другое фото той же записи (leave-one-out)",
    "external": "внешние фото (Wikimedia Commons)",
    "holdout": "негатив: запись целиком убрана из индекса",
    "negatives": "негатив: посторонние фото (обои, патология не из атласа)",
}


def recognition_table(block: dict) -> list[str]:
    lines = [
        "| набор | n | top-1 | top-3 | ответил (≥ порога) | точность среди ответов | «не уверен» | точн. совпадение SIFT |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key in ("same", "loo", "external", "holdout", "negatives"):
        d = block["sets"].get(key)
        if not d:
            continue
        if key in ("holdout", "negatives"):
            lines.append(f"| {SET_NAMES[key]} | {d['n']} | – | – | {_p(1 - d['unsure'])} | – | **{_p(d['unsure'])}** | {_p(d['false_exact'])} (ложные) |")
        else:
            lines.append(
                f"| {SET_NAMES[key]} | {d['n']} | **{_p(d['top1'])}** | {_p(d['top3'])} | {_p(d['answered'])} | "
                f"{_p(d['acc_answered'])} | {_p(1 - d['answered'])} | {_p(d['exact'])} |"
            )
    return lines


def _variant_row(name: str, rep: dict) -> str:
    b = rep.get("kind_sift1") or rep.get("kind_sift0")
    st = b["sets"]

    def g(k, f):
        return _p(st[k][f]) if k in st else "–"

    return (f"| {name} | `{rep['config']}` | {g('same', 'top1')} | {g('loo', 'top1')} | {g('loo', 'top3')} | "
            f"{g('external', 'top1')} | {g('external', 'top3')} | {g('holdout', 'unsure')} | {g('negatives', 'unsure')} | "
            f"{b['ece']:.3f} | {rep['latency_ms']['p50']:.0f} |")


def load_screen(reports_dir: Path) -> dict:
    merged: dict = {}
    for name in ("screen_single.json", "screen_ensembles.json", "screen.json"):
        f = reports_dir / name
        if f.exists():
            merged.update(json.loads(f.read_text()))
    return merged


def render(report: dict, reports_dir: Path | None = None) -> str:
    out = ["# Оценка качества распознавания и детекции", ""]
    out.append(f"Конфигурация: `{report['config']}`. Калибровка подобрана на val-сплите ({report['n_val']} запросов), "
               f"все цифры ниже — на непересекающемся test-сплите ({report['n_test']} запросов: другие записи для "
               "LOO/hold-out, другой сид аугментаций). Пересчитать: `python -m atlas.eval`.")
    out.append("")
    for mode_name, title in (("both", "Общий режим: макро + мікро вместе (так работает приложение)"),
                             ("kind", "Для справки: вид препарата известен заранее (только макро или только мікро)")):
        cal = report[f"calibration_{mode_name}"]
        out += [f"## {title}", ""]
        out.append(f"Температура softmax T = {cal['temperature']:.4f}"
                   + (f", сдвиг логитов micro = {cal['bias'].get('micro', 0):+.2f}" if cal["bias"].get("micro") else "")
                   + f"; порог «не уверен» = **{_p(cal['threshold'])} %** калиброванной вероятности; "
                   f"P(верно | точное совпадение SIFT) = {_p(cal['exact_prob'])} %.")
        out.append("")
        for sift in (1, 0):
            block = report.get(f"{mode_name}_sift{sift}")
            if not block:
                continue
            out.append(f"**ORB/SIFT-проверка {'включена' if sift else 'выключена'}** — ECE = {block['ece']:.3f}")
            out.append("")
            out += recognition_table(block)
            out.append("")
        block = report.get(f"{mode_name}_sift1") or report.get(f"{mode_name}_sift0")
        out.append("Reliability diagram (test, все запросы, включая негативы; «верно» = top-1 совпал с истиной):")
        out.append("")
        out.append("| уверенность | средняя уверенность | доля верных | n |")
        out.append("|---|---|---|---|")
        for lo, mc, acc, n in block["reliability"]:
            out.append(f"| {lo:.1f}–{lo + 0.1:.1f} | {mc:.3f} | {acc:.3f} | {n} |")
        out.append("")
        out.append(f"![reliability](reliability_{mode_name}.png)")
        out.append("")
    lat, lat0 = report["latency_ms"], report.get("latency_ms_nosift", {})
    out += ["## Латентность (CPU, один запрос, весь конвейер: препроцессинг, 2 вида, kNN, калибровка)", "",
            f"- с SIFT-проверкой: p50 = {lat['p50']:.0f} мс, p95 = {lat['p95']:.0f} мс",
            f"- без SIFT: p50 = {lat0.get('p50', float('nan')):.0f} мс, p95 = {lat0.get('p95', float('nan')):.0f} мс", ""]
    det = report.get("detection")
    if det:
        out += ["## Детекция нескольких картинок на экране (классический OpenCV)", "",
                f"{det['screens']} синтетических скриншотов (UI, текстовые блоки, подписи, 1–6 фото, иногда вплотную, "
                f"≈20 % посторонних фото), всего {det['photos']} фото.", "",
                "| метрика | значение |", "|---|---|",
                f"| precision @ IoU ≥ 0.5 | **{_p(det['precision'])}** |",
                f"| recall @ IoU ≥ 0.5 | **{_p(det['recall'])}** |",
                f"| F1 | {_p(det['f1'])} |",
                f"| сквозная: фото из атласа найдено **и** правильно названо (top-1) | **{_p(det.get('e2e_found_and_named'))}** |",
                f"| сквозная: найдено, названо и уверенно (≥ порога) | {_p(det.get('e2e_found_named_confident'))} |",
                f"| детекция, мс p50 / p95 | {det['detect_ms_p50']:.0f} / {det['detect_ms_p95']:.0f} |"]
        if "recognize_screen_ms_p50" in det:
            out.append(f"| распознавание всех фото скриншота (батч), мс p50 / p95 | {det['recognize_screen_ms_p50']:.0f} / {det['recognize_screen_ms_p95']:.0f} |")
        out.append("")
    if reports_dir:
        variants = sorted(reports_dir.glob("eval_*.json"))
        variants = [v for v in variants if v.name != "eval_rows.json"]
        if variants:
            out += ["## Варианты конвейера (режим «макро/мікро», SIFT вкл., test-сплит)", "",
                    "| вариант | конфигурация | same top-1 | LOO top-1 | LOO top-3 | внешние top-1 | внешние top-3 | "
                    "«не уверен» hold-out | «не уверен» посторонние | ECE | p50 мс |",
                    "|---|---|---|---|---|---|---|---|---|---|---|", _variant_row("**выбранный**", report)]
            for v in variants:
                out.append(_variant_row(v.stem.removeprefix("eval_"), json.loads(v.read_text())))
            out.append("")
        scr = load_screen(reports_dir)
        if scr:
            from .eval import screen_markdown

            out += ["## Сравнение энкодеров (сырой kNN без калибровки и SIFT)", "",
                    "«(+crops)» — с центральным кропом как вторым видом. Подробности и лицензии — в `reports/models.md`.", "",
                    screen_markdown(scr), ""]
    return "\n".join(out)
