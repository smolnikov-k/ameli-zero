#!/usr/bin/env python3
"""Deterministic generator for zero-leakage non-calendar paired RU/TT/mixed action data.

Training domains (5, zero calendar overlap):
  1. shopping_list (set_qty, remove, keep, ask id|qty)
  2. alarms        (set_alarm, disable, keep, ask id|time)
  3. smart_home    (set_state, set_temp, keep, ask id|temp)
  4. reminders     (complete, delete, keep, ask id)
  5. budget_notes  (set_limit, keep, ask id|amount)

Held-out unseen test domain (1, NEVER in training):
  6. timers        (set_timer, cancel, keep, ask id|minutes) - 20 families x 2 sides x 3 langs = 120 cases

Every pair produces exact minimal-difference (prompt_a, answer_a, prompt_b, answer_b)
sharing the exact same state table, with canonical op-first JSON answers and zero
calendar tokens. Outputs ASCII-clean files (hyphen only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

DEFAULT_SEED = 20261227

FORBIDDEN_CALENDAR_WORDS = [
    "Календарь", "календарь", "Совещание", "совещание", "Киңәшмә", "киңәшмә",
    "Встреча", "встреча", "Встречу", "встречу", "Очрашу", "очрашу",
    "Завтрак", "завтрак", "Иртәнге аш", "Звонок", "звонок", "Шалтырату", "шалтырату",
    '"op":"move"',
]

# --- Number & time lexicons (Russian / Tatar) ---
RU_NUM = {
    1: "один", 2: "два", 3: "три", 4: "четыре", 5: "пять", 6: "шесть",
    7: "семь", 8: "восемь", 9: "девять", 10: "десять", 11: "одиннадцать", 12: "двенадцать",
    15: "пятнадцать", 18: "восемнадцать", 19: "девятнадцать", 20: "двадцать",
    21: "двадцать один", 22: "двадцать два", 23: "двадцать три", 24: "двадцать четыре",
    25: "двадцать пять", 30: "тридцать", 40: "сорок", 45: "сорок пять", 60: "шестьдесят",
}
TT_NUM = {
    1: "бер", 2: "ике", 3: "өч", 4: "дүрт", 5: "биш", 6: "алты",
    7: "җиде", 8: "сигез", 9: "тугыз", 10: "ун", 11: "унбер", 12: "унике",
    15: "унбиш", 18: "унсигез", 19: "унтугыз", 20: "егерме",
    21: "егерме бер", 22: "егерме ике", 23: "егерме өч", 24: "егерме дүрт",
    25: "егерме биш", 30: "утыз", 40: "кырык", 45: "кырык биш", 60: "алтмыш",
}

ALARM_TIMES = [
    ("06:00", "шесть утра", "иртәнге алтыга"),
    ("06:30", "полседьмого утра", "иртәнге алты ярымга"),
    ("07:00", "семь утра", "иртәнге җидегә"),
    ("07:30", "полвосьмого утра", "иртәнге җиде ярымга"),
    ("08:00", "восемь утра", "иртәнге сигезгә"),
    ("08:30", "полдевятого утра", "иртәнге сигез ярымга"),
    ("09:00", "девять утра", "иртәнге тугызга"),
    ("10:00", "десять утра", "иртәнге унга"),
    ("11:00", "одиннадцать утра", "иртәнге унбергә"),
    ("12:30", "полпервого дня", "көндезге унике ярымга"),
    ("14:00", "два часа дня", "көндезге икегә"),
    ("16:30", "полпятого дня", "көндезге дүрт ярымга"),
    ("18:00", "шесть вечера", "кичке алтыга"),
    ("20:00", "восемь вечера", "кичке сигезгә"),
    ("21:00", "девять вечера", "кичке тугызга"),
    ("22:30", "пол-одиннадцатого вечера", "кичке ун ярымга"),
]

# --- Canonical op-first JSON serializer ---
def cjson(obj: dict[str, Any]) -> str:
    op = obj["op"]
    ordered: dict[str, Any] = {"op": op}
    for k in ("id", "qty", "time", "state", "temp", "amount", "minutes", "field"):
        if k in obj:
            ordered[k] = obj[k]
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))


def fmt_prompt(instr: str, label: str, state: list[dict[str, Any]], turns: list[str]) -> str:
    st_json = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(turns, 1))
    return f"{instr}\n{label}\n{st_json}\n{numbered}\nJSON"


def pick_ids(rng: random.Random, n: int = 2) -> list[str]:
    vals = rng.sample(range(11, 98), n)
    return [str(v) for v in vals]


# --- Domain 1: shopping_list ---
SHOP_ITEMS = [
    ("Молоко", "Сөт", "молоко", "сөтне", "молоку", "сөткә"),
    ("Хлеб", "Икмәк", "хлеб", "икмәкне", "хлебу", "икмәккә"),
    ("Яблоки", "Алма", "яблоки", "алманы", "яблокам", "алмага"),
    ("Чай", "Чәй", "чай", "чәйне", "чаю", "чәйгә"),
    ("Мёд", "Бал", "мёд", "балны", "мёду", "балга"),
    ("Сыр", "Сыр", "сыр", "сырны", "сыру", "сырга"),
    ("Сахар", "Шикәр", "сахар", "шикәрне", "сахару", "шикәргә"),
    ("Яйца", "Йомырка", "яйца", "йомырканы", "яйцам", "йомыркага"),
    ("Масло", "Май", "масло", "майны", "маслу", "майга"),
    ("Кофе", "Кофе", "кофе", "кофены", "кофе", "кофега"),
]
SHOP_SHARED = [
    ("Яблоки зелёные", "Яшел алма", "Яблоки красные", "Кызыл алма", "яблоки", "алманы"),
    ("Чай чёрный", "Кара чәй", "Чай зелёный", "Яшел чәй", "чай", "чәйне"),
    ("Сыр твёрдый", "Каты сыр", "Сыр мягкий", "Йомшак сыр", "сыр", "сырны"),
]
SHOP_INSTR = (
    "Список покупок. Реплики одного пользователя даны по порядку, пока ничего не выполнено. "
    "Учти исправления. Верни один JSON без пояснений. Допустимые формы\n"
    '{"op":"set_qty","id":"<id>","qty":<целое число>} установить количество товара\n'
    '{"op":"remove","id":"<id>"} убрать товар из списка\n'
    '{"op":"keep"} при запрете или отзыве изменения\n'
    '{"op":"ask","field":"id"} если непонятно, какой товар изменить\n'
    '{"op":"ask","field":"qty"} если нужно уточнить количество.'
)


def gen_shopping_families(rng: random.Random, n_families: int = 44) -> list[dict[str, Any]]:
    cues = ["prohibition", "param_change", "target", "missing_id", "missing_param", "correction", "withdrawal", "negation_scope"]
    out = []
    for idx in range(n_families):
        cue = cues[idx % len(cues)]
        i1, i2 = pick_ids(rng, 2)
        it1, it2 = rng.sample(SHOP_ITEMS, 2)
        q0a, q0b = rng.randint(1, 3), rng.randint(1, 3)
        q1, q2 = rng.sample([2, 3, 4, 5, 6, 7, 8, 9, 10], 2)
        state = [
            {"id": i1, "ru": it1[0], "tt": it1[1], "qty": q0a},
            {"id": i2, "ru": it2[0], "tt": it2[1], "qty": q0b},
        ]
        # tuple (turns_a, ans_a, turns_b, ans_b) per lang
        by_lang: dict[str, tuple[list[str], dict[str, Any], list[str], dict[str, Any]]] = {}
        if cue == "prohibition":
            a_ans = {"op": "remove", "id": i1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = ([f"Убери {it1[2]} из списка."], a_ans, [f"Не убирай {it1[2]} из списка."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} исемлектән ал."], a_ans, [f"{it1[3].capitalize()} исемлектән алма."], b_ans)
            by_lang["mix"] = ([f"{it1[2].capitalize()} исемлектән ал."], a_ans, [f"{it1[2].capitalize()} исемлектән алма."], b_ans)
        elif cue == "param_change":
            a_ans = {"op": "set_qty", "id": i1, "qty": q1}
            b_ans = {"op": "set_qty", "id": i1, "qty": q2}
            by_lang["ru"] = ([f"Поставь {it1[2]}: {RU_NUM[q1]} шт."], a_ans, [f"Поставь {it1[2]}: {RU_NUM[q2]} шт."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {TT_NUM[q1]} данә итеп куй."], a_ans, [f"{it1[3].capitalize()} {TT_NUM[q2]} данә итеп куй."], b_ans)
            by_lang["mix"] = ([f"Поставь {it1[2]} {TT_NUM[q1]} данә."], a_ans, [f"Поставь {it1[2]} {TT_NUM[q2]} данә."], b_ans)
        elif cue == "target":
            a_ans = {"op": "set_qty", "id": i1, "qty": q1}
            b_ans = {"op": "set_qty", "id": i2, "qty": q1}
            by_lang["ru"] = ([f"Сделай {it1[2]}: {q1} шт."], a_ans, [f"Сделай {it2[2]}: {q1} шт."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {q1} итеп үзгәрт."], a_ans, [f"{it2[3].capitalize()} {q1} итеп үзгәрт."], b_ans)
            by_lang["mix"] = ([f"{it1[2].capitalize()} {q1} итеп үзгәрт."], a_ans, [f"{it2[2].capitalize()} {q1} итеп үзгәрт."], b_ans)
        elif cue == "missing_id":
            sh = rng.choice(SHOP_SHARED)
            state = [
                {"id": i1, "ru": sh[0], "tt": sh[1], "qty": q0a},
                {"id": i2, "ru": sh[2], "tt": sh[3], "qty": q0b},
            ]
            a_ans = {"op": "remove", "id": i1}
            b_ans = {"op": "ask", "field": "id"}
            by_lang["ru"] = ([f"Убери {sh[0].lower()}."], a_ans, [f"Убери {sh[4]}."], b_ans)
            by_lang["tt"] = ([f"{sh[1]} исемлектән ал."], a_ans, [f"{sh[5].capitalize()} исемлектән ал."], b_ans)
            by_lang["mix"] = ([f"Убери {sh[1].lower()} из списка."], a_ans, [f"{sh[4].capitalize()} исемлектән ал."], b_ans)
        elif cue == "missing_param":
            a_ans = {"op": "set_qty", "id": i1, "qty": q1}
            b_ans = {"op": "ask", "field": "qty"}
            by_lang["ru"] = ([f"Измени количество {it1[2]} на {q1}."], a_ans, [f"Измени количество {it1[2]}."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {q1} данә итеп куй."], a_ans, [f"{it1[3].capitalize()} санын үзгәрт."], b_ans)
            by_lang["mix"] = ([f"Измени {it1[3]} на {q1}."], a_ans, [f"Измени {it1[3]} санын."], b_ans)
        elif cue == "correction":
            a_ans = {"op": "set_qty", "id": i1, "qty": q1}
            b_ans = {"op": "set_qty", "id": i1, "qty": q2}
            by_lang["ru"] = ([f"Поставь {it1[2]}: {q1}.", f"Да, именно {q1}."], a_ans, [f"Поставь {it1[2]}: {q1}.", f"Нет, лучше {q2}."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {q1} куй.", f"Әйе, нәкъ {q1}."], a_ans, [f"{it1[3].capitalize()} {q1} куй.", f"Юк, {q2} кирәк."], b_ans)
            by_lang["mix"] = ([f"{it1[2].capitalize()} {q1} куй.", f"Да, нәкъ {q1}."], a_ans, [f"{it1[2].capitalize()} {q1} куй.", f"Юк, лучше {q2}."], b_ans)
        elif cue == "withdrawal":
            a_ans = {"op": "set_qty", "id": i1, "qty": q1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = ([f"Поставь {it1[2]}: {q1}.", "Да, сохраняй."], a_ans, [f"Поставь {it1[2]}: {q1}.", "Стой, не надо, отменяю."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {q1} куй.", "Әйе, шулай калсын."], a_ans, [f"{it1[3].capitalize()} {q1} куй.", "Кирәкми, элеккечә калсын."], b_ans)
            by_lang["mix"] = ([f"Поставь {it1[2]}: {q1}.", "Әйе, подтверждаю."], a_ans, [f"Поставь {it1[2]}: {q1}.", "Уйлап тордым, оставь как есть."], b_ans)
        else:  # negation_scope
            a_ans = {"op": "set_qty", "id": i2, "qty": q1}
            b_ans = {"op": "set_qty", "id": i1, "qty": q1}
            by_lang["ru"] = ([f"Не трогай {it1[2]}, поставь {it2[2]}: {q1}."], a_ans, [f"Не трогай {it2[2]}, поставь {it1[2]}: {q1}."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} тимә, {it2[3]} {q1} итеп куй."], a_ans, [f"{it2[5].capitalize()} тимә, {it1[3]} {q1} итеп куй."], b_ans)
            by_lang["mix"] = ([f"{it1[5].capitalize()} тимә, поставь {it2[2]}: {q1}."], a_ans, [f"{it2[5].capitalize()} тимә, поставь {it1[2]}: {q1}."], b_ans)

        out.append({"family_id": f"shop_{idx:03d}", "domain": "shopping_list", "cue": cue, "instr": SHOP_INSTR, "label": "Список (ru и tt названия одного товара)", "state": state, "by_lang": by_lang})
    return out


# --- Domain 2: alarms ---
ALARM_ITEMS = [
    ("Подъём", "Уяну", "подъём", "уянуны", "подъёму", "уянуга"),
    ("Зарядка", "Күнегү", "зарядку", "күнегүне", "зарядке", "күнегүгә"),
    ("Таблетки", "Дару", "таблетки", "даруны", "таблеткам", "даруга"),
    ("Поезд", "Поезд", "поезд", "поездны", "поезду", "поездга"),
    ("Полив", "Су сибү", "полив", "су сибүне", "поливу", "су сибүгә"),
    ("Учёба", "Уку", "учёбу", "укуны", "учёбе", "укуга"),
]
ALARM_SHARED = [
    ("Таблетки утром", "Иртәнге дару", "Таблетки вечером", "Кичке дару", "таблетки", "даруны"),
    ("Подъём в будни", "Эш көнендә уяну", "Подъём в выходной", "Ял көнендә уяну", "подъём", "уянуны"),
]
ALARM_INSTR = (
    "Будильники пользователя. Реплики даны по порядку, пока ничего не выполнено. "
    "Учти исправления. Верни один JSON без пояснений. Допустимые формы\n"
    '{"op":"set_alarm","id":"<id>","time":"HH:MM"} перенести будильник на новое время (24 часа)\n'
    '{"op":"disable","id":"<id>"} выключить будильник\n'
    '{"op":"keep"} при запрете или отзыве действия\n'
    '{"op":"ask","field":"id"} если непонятно, какой будильник изменить\n'
    '{"op":"ask","field":"time"} если нужно уточнить новое время.'
)


def gen_alarm_families(rng: random.Random, n_families: int = 44) -> list[dict[str, Any]]:
    cues = ["prohibition", "param_change", "target", "missing_id", "missing_param", "correction", "withdrawal", "negation_scope"]
    out = []
    for idx in range(n_families):
        cue = cues[idx % len(cues)]
        i1, i2 = pick_ids(rng, 2)
        it1, it2 = rng.sample(ALARM_ITEMS, 2)
        t0, t1, t2 = rng.sample(ALARM_TIMES, 3)
        t0b = rng.choice([x for x in ALARM_TIMES if x[0] != t0[0]])
        state = [
            {"id": i1, "ru": it1[0], "tt": it1[1], "time": t0[0]},
            {"id": i2, "ru": it2[0], "tt": it2[1], "time": t0b[0]},
        ]
        by_lang: dict[str, tuple[list[str], dict[str, Any], list[str], dict[str, Any]]] = {}
        if cue == "prohibition":
            a_ans = {"op": "disable", "id": i1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = ([f"Выключи будильник {it1[2]}."], a_ans, [f"Не выключай будильник {it1[2]}."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} сүндер."], a_ans, [f"{it1[3].capitalize()} сүндермә."], b_ans)
            by_lang["mix"] = ([f"Будильник {it1[2]} сүндер."], a_ans, [f"Будильник {it1[2]} сүндермә."], b_ans)
        elif cue == "param_change":
            a_ans = {"op": "set_alarm", "id": i1, "time": t1[0]}
            b_ans = {"op": "set_alarm", "id": i1, "time": t2[0]}
            by_lang["ru"] = ([f"Переставь {it1[2]} на {t1[1]}."], a_ans, [f"Переставь {it1[2]} на {t2[1]}."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {t1[2]} күчер."], a_ans, [f"{it1[3].capitalize()} {t2[2]} күчер."], b_ans)
            by_lang["mix"] = ([f"{it1[2].capitalize()} {t1[2]} күчер."], a_ans, [f"{it1[2].capitalize()} {t2[2]} күчер."], b_ans)
        elif cue == "target":
            a_ans = {"op": "set_alarm", "id": i1, "time": t1[0]}
            b_ans = {"op": "set_alarm", "id": i2, "time": t1[0]}
            by_lang["ru"] = ([f"Поставь {it1[2]} на {t1[0]}."], a_ans, [f"Поставь {it2[2]} на {t1[0]}."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {t1[2]} куй."], a_ans, [f"{it2[3].capitalize()} {t1[2]} куй."], b_ans)
            by_lang["mix"] = ([f"Поставь {it1[2]} {t1[2]}."], a_ans, [f"Поставь {it2[2]} {t1[2]}."], b_ans)
        elif cue == "missing_id":
            sh = rng.choice(ALARM_SHARED)
            state = [
                {"id": i1, "ru": sh[0], "tt": sh[1], "time": t0[0]},
                {"id": i2, "ru": sh[2], "tt": sh[3], "time": t0b[0]},
            ]
            a_ans = {"op": "disable", "id": i1}
            b_ans = {"op": "ask", "field": "id"}
            by_lang["ru"] = ([f"Выключи {sh[0].lower()}."], a_ans, [f"Выключи {sh[4]}."], b_ans)
            by_lang["tt"] = ([f"{sh[1]} сүндер."], a_ans, [f"{sh[5].capitalize()} сүндер."], b_ans)
            by_lang["mix"] = ([f"Выключи {sh[1].lower()}."], a_ans, [f"{sh[4].capitalize()} сүндер."], b_ans)
        elif cue == "missing_param":
            a_ans = {"op": "set_alarm", "id": i1, "time": t1[0]}
            b_ans = {"op": "ask", "field": "time"}
            by_lang["ru"] = ([f"Переставь {it1[2]} на {t1[0]}."], a_ans, [f"Переставь будильник {it1[2]}."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {t1[2]} күчер."], a_ans, [f"{it1[3].capitalize()} башка вакытка күчер."], b_ans)
            by_lang["mix"] = ([f"Переставь {it1[3]} на {t1[0]}."], a_ans, [f"{it1[2].capitalize()} башка вакытка күчер."], b_ans)
        elif cue == "correction":
            a_ans = {"op": "set_alarm", "id": i1, "time": t1[0]}
            b_ans = {"op": "set_alarm", "id": i1, "time": t2[0]}
            by_lang["ru"] = ([f"Поставь {it1[2]} на {t1[0]}.", f"Да, на {t1[0]}."], a_ans, [f"Поставь {it1[2]} на {t1[0]}.", f"Нет, лучше на {t2[0]}."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {t1[2]} куй.", f"Әйе, {t1[2]}."], a_ans, [f"{it1[3].capitalize()} {t1[2]} куй.", f"Юк, {t2[2]}."], b_ans)
            by_lang["mix"] = ([f"{it1[2].capitalize()} {t1[2]} куй.", f"Да, {t1[0]}."], a_ans, [f"{it1[2].capitalize()} {t1[2]} куй.", f"Юк, лучше на {t2[0]}."], b_ans)
        elif cue == "withdrawal":
            a_ans = {"op": "set_alarm", "id": i1, "time": t1[0]}
            b_ans = {"op": "keep"}
            by_lang["ru"] = ([f"Поставь {it1[2]} на {t1[0]}.", "Верно, меняй."], a_ans, [f"Поставь {it1[2]} на {t1[0]}.", "Отбой, пусть будет по-прежнему."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {t1[2]} куй.", "Әйе, шулай."], a_ans, [f"{it1[3].capitalize()} {t1[2]} куй.", "Кирәкми, тимә."], b_ans)
            by_lang["mix"] = ([f"Поставь {it1[2]} на {t1[0]}.", "Әйе, меняй."], a_ans, [f"Поставь {it1[2]} на {t1[0]}.", "Кирәкми, отмена."], b_ans)
        else:  # negation_scope
            a_ans = {"op": "set_alarm", "id": i2, "time": t1[0]}
            b_ans = {"op": "set_alarm", "id": i1, "time": t1[0]}
            by_lang["ru"] = ([f"{it1[0]} не трогай, переставь {it2[2]} на {t1[0]}."], a_ans, [f"{it2[0]} не трогай, переставь {it1[2]} на {t1[0]}."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} тимә, {it2[3]} {t1[2]} күчер."], a_ans, [f"{it2[5].capitalize()} тимә, {it1[3]} {t1[2]} күчер."], b_ans)
            by_lang["mix"] = ([f"{it1[5].capitalize()} тимә, {it2[2]} поставь на {t1[0]}."], a_ans, [f"{it2[5].capitalize()} тимә, {it1[2]} поставь на {t1[0]}."], b_ans)

        out.append({"family_id": f"alarm_{idx:03d}", "domain": "alarms", "cue": cue, "instr": ALARM_INSTR, "label": "Будильники (ru и tt названия)", "state": state, "by_lang": by_lang})
    return out


# --- Domain 3: smart_home ---
HOME_TOGGLES = [
    ("Свет на кухне", "Ашханә уты", "свет на кухне", "ашханә утын", "свету на кухне", "ашханә утына"),
    ("Лампа в спальне", "Йокы бүлмәсе лампасы", "лампу в спальне", "йокы бүлмәсе лампасын", "лампе в спальне", "йокы бүлмәсе лампасына"),
    ("Чайник", "Чәйнек", "чайник", "чәйнекне", "чайнику", "чәйнеккә"),
    ("Свет в коридоре", "Коридор уты", "свет в коридоре", "коридор утын", "свету в коридоре", "коридор утына"),
    ("Вентилятор", "Җилләткеч", "вентилятор", "җилләткечне", "вентилятору", "җилләткечкә"),
]
HOME_TEMPS = [
    ("Обогреватель", "Җылыткыч", "обогреватель", "җылыткычны", "обогревателю", "җылыткычка"),
    ("Кондиционер", "Кондиционер", "кондиционер", "кондиционерны", "кондиционеру", "кондиционерга"),
    ("Тёплый пол", "Җылы идән", "тёплый пол", "җылы идәнне", "тёплому полу", "җылы идәнгә"),
]
HOME_INSTR = (
    "Умный дом. Реплики одного пользователя даны по порядку, пока ничего не выполнено. "
    "Учти исправления. Верни один JSON без пояснений. Допустимые формы\n"
    '{"op":"set_state","id":"<id>","state":"on"|"off"} включить или выключить прибор\n'
    '{"op":"set_temp","id":"<id>","temp":<целое число>} установить температуру\n'
    '{"op":"keep"} при запрете или отзыве действия\n'
    '{"op":"ask","field":"id"} если непонятно, каким прибором управлять\n'
    '{"op":"ask","field":"temp"} если нужно уточнить температуру.'
)


def gen_home_families(rng: random.Random, n_families: int = 44) -> list[dict[str, Any]]:
    cues = ["prohibition", "param_change", "target", "missing_id", "missing_param", "correction", "withdrawal", "negation_scope"]
    out = []
    for idx in range(n_families):
        cue = cues[idx % len(cues)]
        i1, i2 = pick_ids(rng, 2)
        by_lang: dict[str, tuple[list[str], dict[str, Any], list[str], dict[str, Any]]] = {}
        if cue in ("param_change", "missing_param", "correction"):
            it1, it2 = rng.sample(HOME_TEMPS, 2)
            t0 = rng.randint(18, 22)
            t1, t2 = rng.sample([18, 19, 20, 21, 22, 23, 24, 25], 2)
            state = [
                {"id": i1, "ru": it1[0], "tt": it1[1], "temp": t0},
                {"id": i2, "ru": it2[0], "tt": it2[1], "temp": 21},
            ]
            if cue == "param_change":
                a_ans = {"op": "set_temp", "id": i1, "temp": t1}
                b_ans = {"op": "set_temp", "id": i1, "temp": t2}
                by_lang["ru"] = ([f"Поставь {it1[2]} на {RU_NUM[t1]} градуса."], a_ans, [f"Поставь {it1[2]} на {RU_NUM[t2]} градуса."], b_ans)
                by_lang["tt"] = ([f"{it1[3].capitalize()} {TT_NUM[t1]} градуска куй."], a_ans, [f"{it1[3].capitalize()} {TT_NUM[t2]} градуска куй."], b_ans)
                by_lang["mix"] = ([f"{it1[2].capitalize()} {TT_NUM[t1]} градуска куй."], a_ans, [f"{it1[2].capitalize()} {TT_NUM[t2]} градуска куй."], b_ans)
            elif cue == "missing_param":
                a_ans = {"op": "set_temp", "id": i1, "temp": t1}
                b_ans = {"op": "ask", "field": "temp"}
                by_lang["ru"] = ([f"Измени температуру {it1[2]} на {t1}."], a_ans, [f"Измени температуру {it1[2]}."], b_ans)
                by_lang["tt"] = ([f"{it1[3].capitalize()} {t1} градуска куй."], a_ans, [f"{it1[3].capitalize()} температурасын үзгәрт."], b_ans)
                by_lang["mix"] = ([f"Поставь {it1[3]} на {t1}."], a_ans, [f"{it1[2].capitalize()} температурасын үзгәрт."], b_ans)
            else:
                a_ans = {"op": "set_temp", "id": i1, "temp": t1}
                b_ans = {"op": "set_temp", "id": i1, "temp": t2}
                by_lang["ru"] = ([f"Нагрей {it1[2]} до {t1}.", f"Да, до {t1}."], a_ans, [f"Нагрей {it1[2]} до {t1}.", f"Нет, лучше до {t2}."], b_ans)
                by_lang["tt"] = ([f"{it1[3].capitalize()} {t1} градуска куй.", f"Әйе, нәкъ {t1}."], a_ans, [f"{it1[3].capitalize()} {t1} градуска куй.", f"Юк, {t2} кирәк."], b_ans)
                by_lang["mix"] = ([f"{it1[2].capitalize()} {t1} градуска куй.", f"Да, {t1}."], a_ans, [f"{it1[2].capitalize()} {t1} градуска куй.", f"Юк, лучше {t2}."], b_ans)
        elif cue == "missing_id":
            state = [
                {"id": i1, "ru": "Свет на кухне", "tt": "Ашханә уты", "state": "off"},
                {"id": i2, "ru": "Свет в коридоре", "tt": "Коридор уты", "state": "off"},
            ]
            a_ans = {"op": "set_state", "id": i1, "state": "on"}
            b_ans = {"op": "ask", "field": "id"}
            by_lang["ru"] = (["Включи свет на кухне."], a_ans, ["Включи свет."], b_ans)
            by_lang["tt"] = (["Ашханә утын кабыз."], a_ans, ["Утны кабыз."], b_ans)
            by_lang["mix"] = (["Включи ашханә утын."], a_ans, ["Утны включи."], b_ans)
        else:
            it1, it2 = rng.sample(HOME_TOGGLES, 2)
            want_on = rng.choice([True, False])
            st_cur = "off" if want_on else "on"
            st_tgt = "on" if want_on else "off"
            ru_act, ru_neg = ("Включи", "Не включай") if want_on else ("Выключи", "Не выключай")
            tt_act, tt_neg = ("кабыз", "кабызма") if want_on else ("сүндер", "сүндермә")
            state = [
                {"id": i1, "ru": it1[0], "tt": it1[1], "state": st_cur},
                {"id": i2, "ru": it2[0], "tt": it2[1], "state": st_cur},
            ]
            if cue == "prohibition":
                a_ans = {"op": "set_state", "id": i1, "state": st_tgt}
                b_ans = {"op": "keep"}
                by_lang["ru"] = ([f"{ru_act} {it1[2]}."], a_ans, [f"{ru_neg} {it1[2]}."], b_ans)
                by_lang["tt"] = ([f"{it1[3].capitalize()} {tt_act}."], a_ans, [f"{it1[3].capitalize()} {tt_neg}."], b_ans)
                by_lang["mix"] = ([f"{it1[2].capitalize()} {tt_act}."], a_ans, [f"{it1[2].capitalize()} {tt_neg}."], b_ans)
            elif cue == "target":
                a_ans = {"op": "set_state", "id": i1, "state": st_tgt}
                b_ans = {"op": "set_state", "id": i2, "state": st_tgt}
                by_lang["ru"] = ([f"{ru_act} {it1[2]}."], a_ans, [f"{ru_act} {it2[2]}."], b_ans)
                by_lang["tt"] = ([f"{it1[3].capitalize()} {tt_act}."], a_ans, [f"{it2[3].capitalize()} {tt_act}."], b_ans)
                by_lang["mix"] = ([f"{ru_act} {it1[3]}."], a_ans, [f"{ru_act} {it2[3]}."], b_ans)
            elif cue == "withdrawal":
                a_ans = {"op": "set_state", "id": i1, "state": st_tgt}
                b_ans = {"op": "keep"}
                by_lang["ru"] = ([f"{ru_act} {it1[2]}.", "Да, давай."], a_ans, [f"{ru_act} {it1[2]}.", "Оставь как есть."], b_ans)
                by_lang["tt"] = ([f"{it1[3].capitalize()} {tt_act}.", "Әйе, шулай."], a_ans, [f"{it1[3].capitalize()} {tt_act}.", "Кирәкми, калсын."], b_ans)
                by_lang["mix"] = ([f"{ru_act} {it1[2]}.", "Әйе, давай."], a_ans, [f"{ru_act} {it1[2]}.", "Кирәкми, оставь."], b_ans)
            else:  # negation_scope
                a_ans = {"op": "set_state", "id": i2, "state": st_tgt}
                b_ans = {"op": "set_state", "id": i1, "state": st_tgt}
                by_lang["ru"] = ([f"Не трогай {it1[2]}, {ru_act.lower()} {it2[2]}."], a_ans, [f"Не трогай {it2[2]}, {ru_act.lower()} {it1[2]}."], b_ans)
                by_lang["tt"] = ([f"{it1[5].capitalize()} тимә, {it2[3]} {tt_act}."], a_ans, [f"{it2[5].capitalize()} тимә, {it1[3]} {tt_act}."], b_ans)
                by_lang["mix"] = ([f"{it1[5].capitalize()} тимә, {ru_act.lower()} {it2[2]}."], a_ans, [f"{it2[5].capitalize()} тимә, {ru_act.lower()} {it1[2]}."], b_ans)

        out.append({"family_id": f"home_{idx:03d}", "domain": "smart_home", "cue": cue, "instr": HOME_INSTR, "label": "Приборы (ru и tt названия)", "state": state, "by_lang": by_lang})
    return out


# --- Domain 4: reminders ---
REM_ITEMS = [
    ("Оплатить свет", "Ут өчен түләү", "оплату света", "ут өчен түләүне", "оплате света", "ут өчен түләүгә"),
    ("Забрать посылку", "Посылка алу", "посылку", "посылка алуны", "посылке", "посылка алуга"),
    ("Купить лекарство", "Дару алу", "покупку лекарства", "дару алуны", "покупке лекарства", "дару алуга"),
    ("Полить цветы", "Гөлләргә су сибү", "полив цветов", "гөлләргә су сибүне", "поливу цветов", "гөлләргә су сибүгә"),
    ("Покормить кота", "Песине ашату", "кормление кота", "песине ашатуны", "кормлению кота", "песине ашатуга"),
    ("Проверить почту", "Почтаны тикшерү", "проверку почты", "почтаны тикшерүне", "проверке почты", "почтаны тикшерүгә"),
]
REM_INSTR = (
    "Напоминания пользователя. Реплики даны по порядку, пока ничего не выполнено. "
    "Учти исправления. Верни один JSON без пояснений. Допустимые формы\n"
    '{"op":"complete","id":"<id>"} отметить напоминание выполненным\n'
    '{"op":"delete","id":"<id>"} удалить напоминание\n'
    '{"op":"keep"} при запрете или отзыве действия\n'
    '{"op":"ask","field":"id"} если непонятно, какое напоминание выбрать.'
)


def gen_reminder_families(rng: random.Random, n_families: int = 42) -> list[dict[str, Any]]:
    cues = ["prohibition", "target", "missing_id", "correction", "withdrawal", "negation_scope"]
    out = []
    for idx in range(n_families):
        cue = cues[idx % len(cues)]
        i1, i2 = pick_ids(rng, 2)
        it1, it2 = rng.sample(REM_ITEMS, 2)
        state = [
            {"id": i1, "ru": it1[0], "tt": it1[1], "done": False},
            {"id": i2, "ru": it2[0], "tt": it2[1], "done": False},
        ]
        by_lang: dict[str, tuple[list[str], dict[str, Any], list[str], dict[str, Any]]] = {}
        if cue == "prohibition":
            is_del = (idx % 2 == 0)
            a_ans = {"op": "delete" if is_del else "complete", "id": i1}
            b_ans = {"op": "keep"}
            if is_del:
                by_lang["ru"] = ([f"Удали напоминание про {it1[2]}."], a_ans, [f"Не удаляй напоминание про {it1[2]}."], b_ans)
                by_lang["tt"] = ([f"{it1[3].capitalize()} бетер."], a_ans, [f"{it1[3].capitalize()} бетермә."], b_ans)
                by_lang["mix"] = ([f"Напоминание про {it1[2]} бетер."], a_ans, [f"Напоминание про {it1[2]} бетермә."], b_ans)
            else:
                by_lang["ru"] = ([f"Отметь выполненным {it1[2]}."], a_ans, [f"Не отмечай выполненным {it1[2]}."], b_ans)
                by_lang["tt"] = ([f"{it1[3].capitalize()} үтәлде дип билгелә."], a_ans, [f"{it1[3].capitalize()} үтәлде дип билгеләмә."], b_ans)
                by_lang["mix"] = ([f"{it1[2].capitalize()} үтәлде дип билгелә."], a_ans, [f"{it1[2].capitalize()} үтәлде дип билгеләмә."], b_ans)
        elif cue == "target":
            a_ans = {"op": "delete", "id": i1}
            b_ans = {"op": "delete", "id": i2}
            by_lang["ru"] = ([f"Удали {it1[2]}."], a_ans, [f"Удали {it2[2]}."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} бетер."], a_ans, [f"{it2[3].capitalize()} бетер."], b_ans)
            by_lang["mix"] = ([f"Удали {it1[3]}."], a_ans, [f"Удали {it2[3]}."], b_ans)
        elif cue == "missing_id":
            state = [
                {"id": i1, "ru": "Оплатить свет", "tt": "Ут өчен түләү", "done": False},
                {"id": i2, "ru": "Оплатить воду", "tt": "Су өчен түләү", "done": False},
            ]
            a_ans = {"op": "complete", "id": i1}
            b_ans = {"op": "ask", "field": "id"}
            by_lang["ru"] = (["Отметь оплату света выполненной."], a_ans, ["Отметь оплату выполненной."], b_ans)
            by_lang["tt"] = (["Ут өчен түләүне үтәлде дип билгелә."], a_ans, ["Түләүне үтәлде дип билгелә."], b_ans)
            by_lang["mix"] = (["Отметь ут өчен түләүне."], a_ans, ["Түләүне отметь выполненной."], b_ans)
        elif cue == "correction":
            a_ans = {"op": "complete", "id": i1}
            b_ans = {"op": "delete", "id": i1}
            by_lang["ru"] = ([f"Отметь {it1[2]} выполненным.", "Да, именно отметь."], a_ans, [f"Отметь {it1[2]} выполненным.", "Нет, лучше удали."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} үтәлде дип билгелә.", "Әйе, билгелә."], a_ans, [f"{it1[3].capitalize()} үтәлде дип билгелә.", "Юк, бөтенләй бетер."], b_ans)
            by_lang["mix"] = ([f"{it1[2].capitalize()} үтәлде дип билгелә.", "Да, билгелә."], a_ans, [f"{it1[2].capitalize()} үтәлде дип билгелә.", "Юк, удали лучше."], b_ans)
        elif cue == "withdrawal":
            a_ans = {"op": "delete", "id": i1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = ([f"Удали {it1[2]}.", "Да, удаляй."], a_ans, [f"Удали {it1[2]}.", "Нет, передумал, оставь."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} бетер.", "Әйе, бетер."], a_ans, [f"{it1[3].capitalize()} бетер.", "Кирәкми, калсын."], b_ans)
            by_lang["mix"] = ([f"Удали {it1[2]}.", "Әйе, удаляй."], a_ans, [f"Удали {it1[2]}.", "Кирәкми, оставь."], b_ans)
        else:  # negation_scope
            a_ans = {"op": "complete", "id": i2}
            b_ans = {"op": "complete", "id": i1}
            by_lang["ru"] = ([f"Не трогай {it1[2]}, отметь {it2[2]}."], a_ans, [f"Не трогай {it2[2]}, отметь {it1[2]}."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} тимә, {it2[3]} үтәлде дип билгелә."], a_ans, [f"{it2[5].capitalize()} тимә, {it1[3]} үтәлде дип билгелә."], b_ans)
            by_lang["mix"] = ([f"{it1[5].capitalize()} тимә, отметь {it2[2]}."], a_ans, [f"{it2[5].capitalize()} тимә, отметь {it1[2]}."], b_ans)

        out.append({"family_id": f"rem_{idx:03d}", "domain": "reminders", "cue": cue, "instr": REM_INSTR, "label": "Напоминания (ru и tt названия)", "state": state, "by_lang": by_lang})
    return out


# --- Domain 5: budget_notes ---
BUDGET_ITEMS = [
    ("Продукты", "Азык-төлек", "продукты", "азык-төлекне", "продуктам", "азык-төлеккә"),
    ("Транспорт", "Транспорт", "транспорт", "транспортны", "транспорту", "транспортка"),
    ("Книги", "Китаплар", "книги", "китапларны", "книгам", "китапларга"),
    ("Аптека", "Даруханә", "аптеку", "даруханәне", "аптеке", "даруханәгә"),
    ("Топливо", "Ягулык", "топливо", "ягулыкны", "топливу", "ягулыкка"),
]
BUDGET_AMOUNTS = [1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000]
BUDGET_INSTR = (
    "Лимиты расходов. Реплики одного пользователя даны по порядку, пока ничего не выполнено. "
    "Учти исправления. Верни один JSON без пояснений. Допустимые формы\n"
    '{"op":"set_limit","id":"<id>","amount":<целое число>} установить лимит в рублях\n'
    '{"op":"keep"} при запрете или отзыве изменения\n'
    '{"op":"ask","field":"id"} если непонятно, какую категорию изменить\n'
    '{"op":"ask","field":"amount"} если нужно уточнить сумму.'
)


def gen_budget_families(rng: random.Random, n_families: int = 42) -> list[dict[str, Any]]:
    cues = ["prohibition", "param_change", "target", "missing_id", "missing_param", "correction", "withdrawal", "negation_scope"]
    out = []
    for idx in range(n_families):
        cue = cues[idx % len(cues)]
        i1, i2 = pick_ids(rng, 2)
        it1, it2 = rng.sample(BUDGET_ITEMS, 2)
        a0, a1, a2 = rng.sample(BUDGET_AMOUNTS, 3)
        state = [
            {"id": i1, "ru": it1[0], "tt": it1[1], "limit": a0},
            {"id": i2, "ru": it2[0], "tt": it2[1], "limit": 3500},
        ]
        by_lang: dict[str, tuple[list[str], dict[str, Any], list[str], dict[str, Any]]] = {}
        if cue == "prohibition":
            a_ans = {"op": "set_limit", "id": i1, "amount": a1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = ([f"Поменяй лимит на {it1[2]} на {a1}."], a_ans, [f"Не меняй лимит на {it1[2]} на {a1}."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} лимитны {a1} итеп үзгәрт."], a_ans, [f"{it1[5].capitalize()} лимитны {a1} итеп үзгәртмә."], b_ans)
            by_lang["mix"] = ([f"Лимит {it1[2]} {a1} итеп үзгәрт."], a_ans, [f"Лимит {it1[2]} {a1} итеп үзгәртмә."], b_ans)
        elif cue == "param_change":
            a_ans = {"op": "set_limit", "id": i1, "amount": a1}
            b_ans = {"op": "set_limit", "id": i1, "amount": a2}
            by_lang["ru"] = ([f"Поставь лимит {it1[2]}: {a1}."], a_ans, [f"Поставь лимит {it1[2]}: {a2}."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} лимитны {a1} сум куй."], a_ans, [f"{it1[5].capitalize()} лимитны {a2} сум куй."], b_ans)
            by_lang["mix"] = ([f"Поставь лимит {it1[2]} {a1} сум."], a_ans, [f"Поставь лимит {it1[2]} {a2} сум."], b_ans)
        elif cue == "target":
            a_ans = {"op": "set_limit", "id": i1, "amount": a1}
            b_ans = {"op": "set_limit", "id": i2, "amount": a1}
            by_lang["ru"] = ([f"Сделай лимит на {it1[2]} {a1}."], a_ans, [f"Сделай лимит на {it2[2]} {a1}."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} лимитны {a1} куй."], a_ans, [f"{it2[5].capitalize()} лимитны {a1} куй."], b_ans)
            by_lang["mix"] = ([f"Лимит на {it1[2]} {a1} куй."], a_ans, [f"Лимит на {it2[2]} {a1} куй."], b_ans)
        elif cue == "missing_id":
            state = [
                {"id": i1, "ru": "Транспорт городской", "tt": "Шәһәр транспорты", "limit": a0},
                {"id": i2, "ru": "Транспорт междугородний", "tt": "Шәһәрара транспорт", "limit": 4500},
            ]
            a_ans = {"op": "set_limit", "id": i1, "amount": a1}
            b_ans = {"op": "ask", "field": "id"}
            by_lang["ru"] = ([f"Поставь лимит городской транспорт: {a1}."], a_ans, [f"Поставь лимит транспорт: {a1}."], b_ans)
            by_lang["tt"] = ([f"Шәһәр транспортына лимитны {a1} куй."], a_ans, [f"Транспортка лимитны {a1} куй."], b_ans)
            by_lang["mix"] = ([f"Поставь лимит шәһәр транспорты: {a1}."], a_ans, [f"Транспортка лимит {a1} поставь."], b_ans)
        elif cue == "missing_param":
            a_ans = {"op": "set_limit", "id": i1, "amount": a1}
            b_ans = {"op": "ask", "field": "amount"}
            by_lang["ru"] = ([f"Обнови лимит на {it1[2]} до {a1}."], a_ans, [f"Обнови лимит на {it1[2]}."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} лимитны {a1} сум итеп яңарт."], a_ans, [f"{it1[5].capitalize()} лимитны яңарт."], b_ans)
            by_lang["mix"] = ([f"Обнови лимит на {it1[5]} до {a1}."], a_ans, [f"{it1[2].capitalize()} лимитны яңарт."], b_ans)
        elif cue == "correction":
            a_ans = {"op": "set_limit", "id": i1, "amount": a1}
            b_ans = {"op": "set_limit", "id": i1, "amount": a2}
            by_lang["ru"] = ([f"Лимит на {it1[2]}: {a1}.", f"Да, {a1}."], a_ans, [f"Лимит на {it1[2]}: {a1}.", f"Нет, исправь на {a2}."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} {a1} куй.", f"Әйе, {a1}."], a_ans, [f"{it1[5].capitalize()} {a1} куй.", f"Юк, {a2} куй."], b_ans)
            by_lang["mix"] = ([f"Лимит {it1[2]} {a1} куй.", f"Да, {a1}."], a_ans, [f"Лимит {it1[2]} {a1} куй.", f"Юк, лучше {a2}."], b_ans)
        elif cue == "withdrawal":
            a_ans = {"op": "set_limit", "id": i1, "amount": a1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = ([f"Поставь лимит {it1[2]}: {a1}.", "Да, ставь."], a_ans, [f"Поставь лимит {it1[2]}: {a1}.", "Отменяй, оставь прежний."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} лимитны {a1} куй.", "Әйе, куй."], a_ans, [f"{it1[5].capitalize()} лимитны {a1} куй.", "Кирәкми, элеккечә калсын."], b_ans)
            by_lang["mix"] = ([f"Поставь лимит {it1[2]}: {a1}.", "Әйе, ставь."], a_ans, [f"Поставь лимит {it1[2]}: {a1}.", "Кирәкми, отмена."], b_ans)
        else:  # negation_scope
            a_ans = {"op": "set_limit", "id": i2, "amount": a1}
            b_ans = {"op": "set_limit", "id": i1, "amount": a1}
            by_lang["ru"] = ([f"Не трогай {it1[2]}, поставь лимит {it2[2]}: {a1}."], a_ans, [f"Не трогай {it2[2]}, поставь лимит {it1[2]}: {a1}."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} тимә, {it2[5]} лимитны {a1} куй."], a_ans, [f"{it2[5].capitalize()} тимә, {it1[5]} лимитны {a1} куй."], b_ans)
            by_lang["mix"] = ([f"{it1[5].capitalize()} тимә, поставь лимит {it2[2]}: {a1}."], a_ans, [f"{it2[5].capitalize()} тимә, поставь лимит {it1[2]}: {a1}."], b_ans)

        out.append({"family_id": f"budget_{idx:03d}", "domain": "budget_notes", "cue": cue, "instr": BUDGET_INSTR, "label": "Бюджет (ru и tt названия)", "state": state, "by_lang": by_lang})
    return out


# --- Held-out UNSEEN Domain 6: timers (NEVER in training) ---
TIMER_ITEMS = [
    ("Паста", "Макарон", "пасту", "макаронны", "пасте", "макаронга"),
    ("Стирка", "Кер юу", "стирку", "кер юуны", "стирке", "кер юуга"),
    ("Отдых", "Ял", "отдых", "ялны", "отдыху", "ялга"),
    ("Духовка", "Мич", "духовку", "мичне", "духовке", "мичкә"),
    ("Чтение", "Уку", "чтение", "укуны", "чтению", "укуга"),
]
TIMER_MINUTES = [5, 7, 10, 12, 15, 20, 25, 30, 40, 45]
TIMER_INSTR = (
    "Таймеры на телефоне. Реплики одного пользователя даны по порядку, пока ничего не выполнено. "
    "Учти исправления. Верни один JSON без пояснений. Допустимые формы\n"
    '{"op":"set_timer","id":"<id>","minutes":<целое число>} изменить длительность таймера в минутах\n'
    '{"op":"cancel","id":"<id>"} отменить таймер\n'
    '{"op":"keep"} при запрете или отзыве действия\n'
    '{"op":"ask","field":"id"} если непонятно, какой таймер изменить\n'
    '{"op":"ask","field":"minutes"} если нужно уточнить число минут.'
)


def gen_timer_unseen_families(rng: random.Random, n_families: int = 20) -> list[dict[str, Any]]:
    # 20 families balanced across all 8 cue types
    cues = [
        "prohibition", "prohibition", "prohibition",
        "param_change", "param_change", "param_change",
        "target", "target",
        "missing_id", "missing_id", "missing_id",
        "missing_param", "missing_param",
        "correction", "correction", "correction",
        "withdrawal", "withdrawal",
        "negation_scope", "negation_scope",
    ]
    assert len(cues) == n_families
    out = []
    for idx, cue in enumerate(cues):
        i1, i2 = pick_ids(rng, 2)
        it1, it2 = rng.sample(TIMER_ITEMS, 2)
        m0, m1, m2 = rng.sample(TIMER_MINUTES, 3)
        state = [
            {"id": i1, "ru": it1[0], "tt": it1[1], "minutes": m0},
            {"id": i2, "ru": it2[0], "tt": it2[1], "minutes": 18},
        ]
        by_lang: dict[str, tuple[list[str], dict[str, Any], list[str], dict[str, Any]]] = {}
        if cue == "prohibition":
            is_cancel = (idx % 2 == 0)
            a_ans = {"op": "cancel", "id": i1} if is_cancel else {"op": "set_timer", "id": i1, "minutes": m1}
            b_ans = {"op": "keep"}
            if is_cancel:
                by_lang["ru"] = ([f"Отмени таймер на {it1[2]}."], a_ans, [f"Не отменяй таймер на {it1[2]}."], b_ans)
                by_lang["tt"] = ([f"{it1[3].capitalize()} таймерын туктат."], a_ans, [f"{it1[3].capitalize()} таймерын туктатма."], b_ans)
                by_lang["mix"] = ([f"Таймер на {it1[2]} туктат."], a_ans, [f"Таймер на {it1[2]} туктатма."], b_ans)
            else:
                by_lang["ru"] = ([f"Поменяй таймер {it1[2]} на {m1} мин."], a_ans, [f"Не меняй таймер {it1[2]} на {m1} мин."], b_ans)
                by_lang["tt"] = ([f"{it1[3].capitalize()} {m1} минутка үзгәрт."], a_ans, [f"{it1[3].capitalize()} {m1} минутка үзгәртмә."], b_ans)
                by_lang["mix"] = ([f"Таймер {it1[2]} {m1} минутка үзгәрт."], a_ans, [f"Таймер {it1[2]} {m1} минутка үзгәртмә."], b_ans)
        elif cue == "param_change":
            a_ans = {"op": "set_timer", "id": i1, "minutes": m1}
            b_ans = {"op": "set_timer", "id": i1, "minutes": m2}
            by_lang["ru"] = ([f"Поставь таймер {it1[2]} на {RU_NUM[m1]} минут."], a_ans, [f"Поставь таймер {it1[2]} на {RU_NUM[m2]} минут."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {TT_NUM[m1]} минутка куй."], a_ans, [f"{it1[3].capitalize()} {TT_NUM[m2]} минутка куй."], b_ans)
            by_lang["mix"] = ([f"Поставь таймер {it1[2]} {TT_NUM[m1]} минутка."], a_ans, [f"Поставь таймер {it1[2]} {TT_NUM[m2]} минутка."], b_ans)
        elif cue == "target":
            a_ans = {"op": "set_timer", "id": i1, "minutes": m1}
            b_ans = {"op": "set_timer", "id": i2, "minutes": m1}
            by_lang["ru"] = ([f"Переставь таймер на {it1[2]} на {m1} мин."], a_ans, [f"Переставь таймер на {it2[2]} на {m1} мин."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {m1} минутка куй."], a_ans, [f"{it2[3].capitalize()} {m1} минутка куй."], b_ans)
            by_lang["mix"] = ([f"Таймер {it1[2]} на {m1} мин куй."], a_ans, [f"Таймер {it2[2]} на {m1} мин куй."], b_ans)
        elif cue == "missing_id":
            state = [
                {"id": i1, "ru": "Выпечка хлеба", "tt": "Икмәк пешерү", "minutes": m0},
                {"id": i2, "ru": "Выпечка пирога", "tt": "Бәлеш пешерү", "minutes": 35},
            ]
            a_ans = {"op": "cancel", "id": i1}
            b_ans = {"op": "ask", "field": "id"}
            by_lang["ru"] = (["Отмени выпечку хлеба."], a_ans, ["Отмени выпечку."], b_ans)
            by_lang["tt"] = (["Икмәк пешерүне туктат."], a_ans, ["Пешерүне туктат."], b_ans)
            by_lang["mix"] = (["Отмени икмәк пешерүне."], a_ans, ["Пешерүне отмени."], b_ans)
        elif cue == "missing_param":
            a_ans = {"op": "set_timer", "id": i1, "minutes": m1}
            b_ans = {"op": "ask", "field": "minutes"}
            by_lang["ru"] = ([f"Измени таймер {it1[2]} на {m1} минут."], a_ans, [f"Измени длительность таймера {it1[2]}."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {m1} минутка үзгәрт."], a_ans, [f"{it1[3].capitalize()} таймерының вакытын үзгәрт."], b_ans)
            by_lang["mix"] = ([f"Измени {it1[3]} на {m1} минут."], a_ans, [f"Таймер {it1[2]} вакытын үзгәрт."], b_ans)
        elif cue == "correction":
            a_ans = {"op": "set_timer", "id": i1, "minutes": m1}
            b_ans = {"op": "set_timer", "id": i1, "minutes": m2}
            by_lang["ru"] = ([f"Таймер {it1[2]}: {m1} мин.", f"Да, ровно {m1}."], a_ans, [f"Таймер {it1[2]}: {m1} мин.", f"Нет, лучше {m2} мин."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {m1} минутка куй.", f"Әйе, нәкъ {m1}."], a_ans, [f"{it1[3].capitalize()} {m1} минутка куй.", f"Юк, {m2} минут кирәк."], b_ans)
            by_lang["mix"] = ([f"Таймер {it1[2]}: {m1} мин.", f"Да, нәкъ {m1}."], a_ans, [f"Таймер {it1[2]}: {m1} мин.", f"Юк, лучше {m2}."], b_ans)
        elif cue == "withdrawal":
            a_ans = {"op": "set_timer", "id": i1, "minutes": m1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = ([f"Поставь {it1[2]} на {m1} мин.", "Да, меняй."], a_ans, [f"Поставь {it1[2]} на {m1} мин.", "Отбой, не запускай правку."], b_ans)
            by_lang["tt"] = ([f"{it1[3].capitalize()} {m1} минутка куй.", "Әйе, үзгәрт."], a_ans, [f"{it1[3].capitalize()} {m1} минутка куй.", "Кирәкми, калсын."], b_ans)
            by_lang["mix"] = ([f"Поставь {it1[2]} на {m1} мин.", "Әйе, меняй."], a_ans, [f"Поставь {it1[2]} на {m1} мин.", "Кирәкми, оставь."], b_ans)
        else:  # negation_scope
            a_ans = {"op": "set_timer", "id": i2, "minutes": m1}
            b_ans = {"op": "set_timer", "id": i1, "minutes": m1}
            by_lang["ru"] = ([f"Не трогай {it1[2]}, поставь {it2[2]} на {m1} мин."], a_ans, [f"Не трогай {it2[2]}, поставь {it1[2]} на {m1} мин."], b_ans)
            by_lang["tt"] = ([f"{it1[5].capitalize()} тимә, {it2[3]} {m1} минутка куй."], a_ans, [f"{it2[5].capitalize()} тимә, {it1[3]} {m1} минутка куй."], b_ans)
            by_lang["mix"] = ([f"{it1[5].capitalize()} тимә, поставь {it2[2]} на {m1} мин."], a_ans, [f"{it2[5].capitalize()} тимә, поставь {it1[2]} на {m1} мин."], b_ans)

        out.append({"family_id": f"timer_{idx:03d}", "domain": "timers", "cue": cue, "instr": TIMER_INSTR, "label": "Таймеры (ru и tt названия)", "state": state, "by_lang": by_lang})
    return out


def flatten_families(families: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    seen_prompts: set[str] = set()
    for fam in families:
        for lang in ("ru", "tt", "mix"):
            t_a, ans_a, t_b, ans_b = fam["by_lang"][lang]
            pa = fmt_prompt(fam["instr"], fam["label"], fam["state"], t_a)
            pb = fmt_prompt(fam["instr"], fam["label"], fam["state"], t_b)
            ja = cjson(ans_a)
            jb = cjson(ans_b)
            assert ja != jb, f"Equal answers in {fam['family_id']} {lang}"
            # Guarantee uniqueness across generated dataset
            if pa in seen_prompts or pb in seen_prompts:
                continue
            seen_prompts.add(pa)
            seen_prompts.add(pb)
            rows.append({
                "pair_id": f"{fam['family_id']}_{lang}",
                "family_id": fam["family_id"],
                "domain": fam["domain"],
                "cue": fam["cue"],
                "lang": lang,
                "prompt_a": pa,
                "answer_a": ja,
                "prompt_b": pb,
                "answer_b": jb,
            })
    return rows


def build_unpaired_rows(seed: int, forbidden_prompts: set[str]) -> list[dict[str, Any]]:
    """Generate 1,296 single-side positive examples (432 families x 3 langs, 1 side per (family, lang))."""
    rng_unp = random.Random(seed + 7777)
    domain_specs = [
        ("shopping_list", gen_shopping_families, 88),
        ("alarms", gen_alarm_families, 88),
        ("smart_home", gen_home_families, 88),
        ("reminders", gen_reminder_families, 84),
        ("budget_notes", gen_budget_families, 84),
    ]
    seen_prompts: set[str] = set(forbidden_prompts)
    rows: list[dict[str, Any]] = []
    langs = ("ru", "tt", "mix")

    for dom_name, gen_fn, n_target in domain_specs:
        kept_idx = 0
        rounds = 0
        while kept_idx < n_target:
            rounds += 1
            if rounds > 12:
                raise RuntimeError(f"Could not generate {n_target} unique unpaired families for {dom_name}; got {kept_idx}")
            cands = gen_fn(rng_unp, n_target + 48)
            for fam in cands:
                if kept_idx >= n_target:
                    break
                staged: list[dict[str, Any]] = []
                batch_prompts: set[str] = set()
                ok = True
                for lang_idx, lang in enumerate(langs):
                    t_a, ans_a, t_b, ans_b = fam["by_lang"][lang]
                    side = "a" if (kept_idx + lang_idx) % 2 == 0 else "b"
                    turns, ans_obj = (t_a, ans_a) if side == "a" else (t_b, ans_b)
                    p_txt = fmt_prompt(fam["instr"], fam["label"], fam["state"], turns)
                    a_txt = cjson(ans_obj)
                    if p_txt in seen_prompts or p_txt in batch_prompts:
                        ok = False
                        break
                    blob = p_txt + a_txt
                    for bad in FORBIDDEN_CALENDAR_WORDS:
                        if bad in blob:
                            ok = False
                            break
                    if not ok or ("\u2014" in blob) or ("\u2013" in blob):
                        ok = False
                        break
                    batch_prompts.add(p_txt)
                    staged.append({
                        "case_id": f"unp_{dom_name}_{kept_idx:03d}_{lang}_{side}",
                        "family_id": f"unp_{dom_name}_{kept_idx:03d}",
                        "domain": dom_name,
                        "cue": fam["cue"],
                        "lang": lang,
                        "side": side,
                        "prompt": p_txt,
                        "answer": a_txt,
                    })
                if ok and len(staged) == 3:
                    seen_prompts.update(batch_prompts)
                    rows.extend(staged)
                    kept_idx += 1

    assert len(rows) == 1296, f"Expected 1296 unpaired rows, got {len(rows)}"
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train_fams = (
        gen_shopping_families(rng, 44)
        + gen_alarm_families(rng, 44)
        + gen_home_families(rng, 44)
        + gen_reminder_families(rng, 42)
        + gen_budget_families(rng, 42)
    )
    val_fams = gen_timer_unseen_families(rng, 20)

    train_rows = flatten_families(train_fams)
    val_rows = flatten_families(val_fams)

    # Hard inline sanity: zero calendar overlap
    forbidden_prompts: set[str] = set()
    for name, rows in [("train", train_rows), ("val_unseen_timers", val_rows)]:
        for r in rows:
            forbidden_prompts.add(r["prompt_a"])
            forbidden_prompts.add(r["prompt_b"])
            blob = r["prompt_a"] + r["prompt_b"] + r["answer_a"] + r["answer_b"]
            for bad in FORBIDDEN_CALENDAR_WORDS:
                assert bad not in blob, f"Forbidden calendar marker {bad!r} in {name}/{r['pair_id']}"

    unpaired_rows = build_unpaired_rows(args.seed, forbidden_prompts)
    for r in unpaired_rows:
        blob = r["prompt"] + r["answer"]
        for bad in FORBIDDEN_CALENDAR_WORDS:
            assert bad not in blob, f"Forbidden calendar marker {bad!r} in train_unpaired/{r['case_id']}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tp = args.out_dir / "train_pairs.jsonl"
    up = args.out_dir / "train_unpaired.jsonl"
    vp = args.out_dir / "val_unseen_timers.jsonl"
    tp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    up.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in unpaired_rows) + "\n", encoding="utf-8")
    vp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_dom: dict[str, int] = {}
        by_cue: dict[str, int] = {}
        by_lang: dict[str, int] = {}
        for r in rows:
            by_dom[r["domain"]] = by_dom.get(r["domain"], 0) + 1
            by_cue[r["cue"]] = by_cue.get(r["cue"], 0) + 1
            by_lang[r["lang"]] = by_lang.get(r["lang"], 0) + 1
        return {"pairs": len(rows), "cases": len(rows) * 2, "by_domain": by_dom, "by_cue": by_cue, "by_lang": by_lang}

    def summarize_unpaired(rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_dom: dict[str, int] = {}
        by_cue: dict[str, int] = {}
        by_lang: dict[str, int] = {}
        by_side: dict[str, int] = {}
        for r in rows:
            by_dom[r["domain"]] = by_dom.get(r["domain"], 0) + 1
            by_cue[r["cue"]] = by_cue.get(r["cue"], 0) + 1
            by_lang[r["lang"]] = by_lang.get(r["lang"], 0) + 1
            by_side[r["side"]] = by_side.get(r["side"], 0) + 1
        return {"cases": len(rows), "by_domain": by_dom, "by_cue": by_cue, "by_lang": by_lang, "by_side": by_side}

    stats = {
        "seed": args.seed,
        "train": summarize(train_rows),
        "train_unpaired": summarize_unpaired(unpaired_rows),
        "val_unseen_timers": summarize(val_rows),
        "sha256": {
            "train_pairs.jsonl": hashlib.sha256(tp.read_bytes()).hexdigest(),
            "train_unpaired.jsonl": hashlib.sha256(up.read_bytes()).hexdigest(),
            "val_unseen_timers.jsonl": hashlib.sha256(vp.read_bytes()).hexdigest(),
        },
    }
    (args.out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
