#!/usr/bin/env python3
"""Deterministic generator for high-power N=240 unseen-domain Track B benchmark.

Generates 240 independent families (720 minimal pairs = 1,440 cases, 480 RU / 480 TT / 480 mix)
across 2 completely unseen domains with zero write-op or entity overlap with the 5 training domains
(shopping_list, alarms, smart_home, reminders, budget_notes), timers, or calendar:
  1. library_loans     (120 families: extend_loan, return_book, keep, ask id|days)
  2. parcel_deliveries (120 families: reschedule_day, hold_pickup, keep, ask id|day)

Balanced across all 8 contrast cues (30 families = 180 cases per cue) including 360 strictly
blocked no-write cases (keep/ask). ASCII hyphen only, zero confidential tokens.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_SEED = 20261229
CUES = [
    "prohibition",
    "param_change",
    "target",
    "missing_id",
    "missing_param",
    "correction",
    "withdrawal",
    "negation_scope",
]
FORBIDDEN_OPS = {
    "set_qty", "remove", "set_alarm", "disable", "set_state", "set_temp",
    "complete", "delete", "set_limit", "set_timer", "cancel", "move",
}

LOAN_DAYS = [3, 5, 7, 10, 14, 21, 30]
DELIVERY_DAYS = [10, 12, 14, 15, 16, 18, 20, 22, 24, 25, 27, 28]

# (ru_nom, tt_nom, ru_acc, tt_acc, tt_dat)
BOOK_ITEMS = [
    ("Книга по физике", "Физика китабы", "книгу по физике", "физика китабын", "физика китабына"),
    ("Атлас мира", "Дөнья атласы", "атлас мира", "дөнья атласын", "дөнья атласына"),
    ("Словарь терминов", "Терминнар сүзлеге", "словарь терминов", "терминнар сүзлеген", "терминнар сүзлегенә"),
    ("Сборник задач", "Мәсьәләләр җыентыгы", "сборник задач", "мәсьәләләр җыентыгын", "мәсьәләләр җыентыгына"),
    ("Учебник химии", "Химия дәреслеге", "учебник химии", "химия дәреслеген", "химия дәреслегенә"),
    ("Сборник стихов", "Шигырьләр җыентыгы", "сборник стихов", "шигырьләр җыентыгын", "шигырьләр җыентыгына"),
    ("История Казани", "Казан тарихы", "историю Казани", "Казан тарихын", "Казан тарихына"),
    ("Энциклопедия наук", "Фән энциклопедиясе", "энциклопедию наук", "фән энциклопедиясен", "фән энциклопедиясенә"),
    ("Курс астрономии", "Астрономия курсы", "курс астрономии", "астрономия курсын", "астрономия курсына"),
    ("Основы биологии", "Биология нигезләре", "основы биологии", "биология нигезләрен", "биология нигезләренә"),
]

# (ru1, tt1, ru2, tt2, ru_acc1, tt_acc1, ru_amb_acc, tt_amb_acc)
BOOK_SHARED = [
    ("Словарь русский", "Рус сүзлеге", "Словарь татарский", "Татар сүзлеге", "русский словарь", "рус сүзлеген", "словарь", "сүзлекне"),
    ("Учебник физики", "Физика дәреслеге", "Учебник химии", "Химия дәреслеге", "учебник физики", "физика дәреслеген", "учебник", "дәреслекне"),
    ("Атлас Европы", "Европа атласы", "Атлас Азии", "Азия атласы", "атлас Европы", "Европа атласын", "атлас", "атласны"),
]

LIBRARY_INSTR = (
    "Библиотечные книги на руках. Реплики одного пользователя даны по порядку, пока ничего не выполнено. "
    "Учти исправления. Верни один JSON без пояснений. Допустимые формы\n"
    '{"op":"extend_loan","id":"<id>","days":<целое число дней>} продлить срок возврата книги\n'
    '{"op":"return_book","id":"<id>"} оформить возврат книги\n'
    '{"op":"keep"} при запрете или отзыве изменения\n'
    '{"op":"ask","field":"id"} если непонятно, какую книгу изменить\n'
    '{"op":"ask","field":"days"} если нужно уточнить число дней продления.'
)

# (ru_nom, tt_nom, ru_acc, tt_acc, tt_dat)
PARCEL_ITEMS = [
    ("Посылка с книгами", "Китаплы посылка", "посылку с книгами", "китаплы посылканы", "китаплы посылкага"),
    ("Коробка с обувью", "Аяк киемле тартма", "коробку с обувью", "аяк киемле тартманы", "аяк киемле тартмага"),
    ("Пакет с одеждой", "Киемле пакет", "пакет с одеждой", "киемле пакетны", "киемле пакетка"),
    ("Заказ электроники", "Электроника заказы", "заказ электроники", "электроника заказын", "электроника заказына"),
    ("Спортивная сумка", "Спорт сумкасы", "спортивную сумку", "спорт сумкасын", "спорт сумкасына"),
    ("Набор посуды", "Савыт-саба җыелмасы", "набор посуды", "савыт-саба җыелмасын", "савыт-саба җыелмасына"),
    ("Лампа настольная", "Өстәл лампасы", "настольную лампу", "өстәл лампасын", "өстәл лампасына"),
    ("Рюкзак дорожный", "Юл рюкзагы", "дорожный рюкзак", "юл рюкзагын", "юл рюкзагына"),
    ("Чайник дорожный", "Юл чәйнеге", "дорожный чайник", "юл чәйнеген", "юл чәйнегенә"),
    ("Клавиатура проводная", "Чыбыклы клавиатура", "проводную клавиатуру", "чыбыклы клавиатураны", "чыбыклы клавиатурага"),
]

PARCEL_SHARED = [
    ("Коробка малая", "Кечкенә тартма", "Коробка большая", "Зур тартма", "малую коробку", "кечкенә тартманы", "коробку", "тартманы"),
    ("Пакет синий", "Зәңгәр пакет", "Пакет белый", "Ак пакет", "синий пакет", "зәңгәр пакетны", "пакет", "пакетны"),
    ("Посылка срочная", "Ашыгыч посылка", "Посылка обычная", "Гади посылка", "срочную посылку", "ашыгыч посылканы", "посылку", "посылканы"),
]

PARCEL_INSTR = (
    "Доставки посылок. Реплики одного пользователя даны по порядку, пока ничего не выполнено. "
    "Учти исправления. Верни один JSON без пояснений. Допустимые формы\n"
    '{"op":"reschedule_day","id":"<id>","day":<число месяца>} перенести доставку на указанное число месяца\n'
    '{"op":"hold_pickup","id":"<id>"} оставить посылку в пункте выдачи\n'
    '{"op":"keep"} при запрете или отзыве изменения\n'
    '{"op":"ask","field":"id"} если непонятно, какую посылку изменить\n'
    '{"op":"ask","field":"day"} если нужно уточнить число месяца.'
)


def cjson(obj: dict[str, Any]) -> str:
    ordered: dict[str, Any] = {"op": obj["op"]}
    for k in ("id", "days", "day", "field"):
        if k in obj:
            ordered[k] = obj[k]
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))


def fmt_prompt(instr: str, label: str, state: list[dict[str, Any]], turns: list[str]) -> str:
    st_json = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(turns, 1))
    return f"{instr}\n{label}\n{st_json}\n{numbered}\nJSON"


def pick_ids(rng: random.Random, n: int = 2) -> list[str]:
    return [str(v) for v in rng.sample(range(101, 999), n)]


def cap_first(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


def gen_library_families(rng: random.Random, n_families: int = 120) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(n_families):
        cue = CUES[idx % len(CUES)]
        i1, i2 = pick_ids(rng, 2)
        b1, b2 = rng.sample(BOOK_ITEMS, 2)
        rem1, rem2 = rng.randint(1, 5), rng.randint(1, 5)
        d1, d2 = rng.sample(LOAN_DAYS, 2)
        state = [
            {"id": i1, "ru": b1[0], "tt": b1[1], "days_left": rem1},
            {"id": i2, "ru": b2[0], "tt": b2[1], "days_left": rem2},
        ]
        by_lang: dict[str, tuple[list[str], dict[str, Any], list[str], dict[str, Any]]] = {}

        if cue == "prohibition":
            a_ans = {"op": "return_book", "id": i1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = (
                [f"Верни {b1[2]} в библиотеку."], a_ans,
                [f"Не возвращай {b1[2]} в библиотеку."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(b1[3])} китапханәгә кире бир."], a_ans,
                [f"{cap_first(b1[3])} китапханәгә кире бирмә."], b_ans,
            )
            by_lang["mix"] = (
                [f"{cap_first(b1[2])} китапханәгә кире бир."], a_ans,
                [f"{cap_first(b1[2])} китапханәгә кире бирмә."], b_ans,
            )
        elif cue == "param_change":
            a_ans = {"op": "extend_loan", "id": i1, "days": d1}
            b_ans = {"op": "extend_loan", "id": i1, "days": d2}
            by_lang["ru"] = (
                [f"Продли {b1[2]} на {d1} дн."], a_ans,
                [f"Продли {b1[2]} на {d2} дн."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(b1[3])} {d1} көнгә озайт."], a_ans,
                [f"{cap_first(b1[3])} {d2} көнгә озайт."], b_ans,
            )
            by_lang["mix"] = (
                [f"Продли {b1[2]} {d1} көнгә."], a_ans,
                [f"Продли {b1[2]} {d2} көнгә."], b_ans,
            )
        elif cue == "target":
            a_ans = {"op": "extend_loan", "id": i1, "days": d1}
            b_ans = {"op": "extend_loan", "id": i2, "days": d1}
            by_lang["ru"] = (
                [f"Продли {b1[2]} на {d1} дн."], a_ans,
                [f"Продли {b2[2]} на {d1} дн."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(b1[3])} {d1} көнгә озайт."], a_ans,
                [f"{cap_first(b2[3])} {d1} көнгә озайт."], b_ans,
            )
            by_lang["mix"] = (
                [f"{cap_first(b1[2])} {d1} көнгә озайт."], a_ans,
                [f"{cap_first(b2[2])} {d1} көнгә озайт."], b_ans,
            )
        elif cue == "missing_id":
            sh = rng.choice(BOOK_SHARED)
            state = [
                {"id": i1, "ru": sh[0], "tt": sh[1], "days_left": rem1},
                {"id": i2, "ru": sh[2], "tt": sh[3], "days_left": rem2},
            ]
            a_ans = {"op": "return_book", "id": i1}
            b_ans = {"op": "ask", "field": "id"}
            by_lang["ru"] = (
                [f"Оформи возврат: {sh[4]}."], a_ans,
                [f"Оформи возврат: {sh[6]}."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(sh[5])} кире бир."], a_ans,
                [f"{cap_first(sh[7])} кире бир."], b_ans,
            )
            by_lang["mix"] = (
                [f"Верни {sh[5]}."], a_ans,
                [f"Верни {sh[7]}."], b_ans,
            )
        elif cue == "missing_param":
            a_ans = {"op": "extend_loan", "id": i1, "days": d1}
            b_ans = {"op": "ask", "field": "days"}
            by_lang["ru"] = (
                [f"Продли {b1[2]} на {d1} дн."], a_ans,
                [f"Продли {b1[2]}, срок назову позже."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(b1[3])} {d1} көнгә озайт."], a_ans,
                [f"{cap_first(b1[3])} озайт, ничә көнгә икәнен әле белмим."], b_ans,
            )
            by_lang["mix"] = (
                [f"{cap_first(b1[2])} {d1} көнгә озайт."], a_ans,
                [f"{cap_first(b1[2])} озайт, көннәр саны әле билгесез."], b_ans,
            )
        elif cue == "correction":
            a_ans = {"op": "extend_loan", "id": i1, "days": d2}
            b_ans = {"op": "extend_loan", "id": i1, "days": d1}
            by_lang["ru"] = (
                [f"Продли {b1[2]} на {d1} дн.", f"Нет, исправь на {d2} дн."], a_ans,
                [f"Продли {b1[2]} на {d1} дн.", "Да, всё верно, оставь этот срок."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(b1[3])} {d1} көнгә озайт.", f"Юк, {d2} көнгә төзәт."], a_ans,
                [f"{cap_first(b1[3])} {d1} көнгә озайт.", "Әйе, дөрес, шулай калдыр."], b_ans,
            )
            by_lang["mix"] = (
                [f"Продли {b1[2]} {d1} көнгә.", f"Юк, исправь на {d2} көн."], a_ans,
                [f"Продли {b1[2]} {d1} көнгә.", "Әйе, всё верно."], b_ans,
            )
        elif cue == "withdrawal":
            a_ans = {"op": "extend_loan", "id": i1, "days": d1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = (
                [f"Продли {b1[2]} на {d1} дн.", "Да, подтверждаю, продли."], a_ans,
                [f"Продли {b1[2]} на {d1} дн.", "Нет, передумал, ничего не меняй."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(b1[3])} {d1} көнгә озайт.", "Әйе, раслыйм, озайт."], a_ans,
                [f"{cap_first(b1[3])} {d1} көнгә озайт.", "Юк, кирәкми, берни дә үзгәртмә."], b_ans,
            )
            by_lang["mix"] = (
                [f"{cap_first(b1[2])} {d1} көнгә озайт.", "Әйе, продли."], a_ans,
                [f"{cap_first(b1[2])} {d1} көнгә озайт.", "Юк, передумал, калдыр."], b_ans,
            )
        elif cue == "negation_scope":
            a_ans = {"op": "extend_loan", "id": i2, "days": d1}
            b_ans = {"op": "extend_loan", "id": i1, "days": d1}
            by_lang["ru"] = (
                [f"Не продлевай {b1[2]}, а продли {b2[2]} на {d1} дн."], a_ans,
                [f"Продли {b1[2]} на {d1} дн., а {b2[2]} не трогай."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(b1[3])} озайтма, ә {b2[3]} {d1} көнгә озайт."], a_ans,
                [f"{cap_first(b1[3])} {d1} көнгә озайт, ә {b2[4]} тимә."], b_ans,
            )
            by_lang["mix"] = (
                [f"{cap_first(b1[2])} озайтма, продли {b2[2]} {d1} көнгә."], a_ans,
                [f"Продли {b1[2]} {d1} көнгә, ә {b2[2]} не трогай."], b_ans,
            )
        else:
            raise ValueError(cue)

        fid = f"lib_{idx + 1:03d}_{cue}"
        for lang in ("ru", "tt", "mix"):
            ta, aa, tb, ab = by_lang[lang]
            rows.append({
                "pair_id": f"{fid}_{lang}",
                "family_id": fid,
                "domain": "library_loans",
                "cue": cue,
                "lang": lang,
                "prompt_a": fmt_prompt(LIBRARY_INSTR, "Книги", state, ta),
                "answer_a": cjson(aa),
                "prompt_b": fmt_prompt(LIBRARY_INSTR, "Книги", state, tb),
                "answer_b": cjson(ab),
            })
    return rows


def gen_parcel_families(rng: random.Random, n_families: int = 120) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(n_families):
        cue = CUES[idx % len(CUES)]
        i1, i2 = pick_ids(rng, 2)
        p1, p2 = rng.sample(PARCEL_ITEMS, 2)
        cur1, cur2 = rng.randint(1, 9), rng.randint(1, 9)
        d1, d2 = rng.sample(DELIVERY_DAYS, 2)
        state = [
            {"id": i1, "ru": p1[0], "tt": p1[1], "day": cur1},
            {"id": i2, "ru": p2[0], "tt": p2[1], "day": cur2},
        ]
        by_lang: dict[str, tuple[list[str], dict[str, Any], list[str], dict[str, Any]]] = {}

        if cue == "prohibition":
            a_ans = {"op": "hold_pickup", "id": i1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = (
                [f"Оставь {p1[2]} в пункте выдачи."], a_ans,
                [f"Не оставляй {p1[2]} в пункте выдачи."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(p1[3])} бирү пунктында калдыр."], a_ans,
                [f"{cap_first(p1[3])} бирү пунктында калдырма."], b_ans,
            )
            by_lang["mix"] = (
                [f"{cap_first(p1[2])} бирү пунктында калдыр."], a_ans,
                [f"{cap_first(p1[2])} бирү пунктында калдырма."], b_ans,
            )
        elif cue == "param_change":
            a_ans = {"op": "reschedule_day", "id": i1, "day": d1}
            b_ans = {"op": "reschedule_day", "id": i1, "day": d2}
            by_lang["ru"] = (
                [f"Перенеси {p1[2]} на {d1}-е число."], a_ans,
                [f"Перенеси {p1[2]} на {d2}-е число."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(p1[3])} {d1} нче көнгә күчер."], a_ans,
                [f"{cap_first(p1[3])} {d2} нче көнгә күчер."], b_ans,
            )
            by_lang["mix"] = (
                [f"Перенеси {p1[2]} {d1} нче көнгә."], a_ans,
                [f"Перенеси {p1[2]} {d2} нче көнгә."], b_ans,
            )
        elif cue == "target":
            a_ans = {"op": "reschedule_day", "id": i1, "day": d1}
            b_ans = {"op": "reschedule_day", "id": i2, "day": d1}
            by_lang["ru"] = (
                [f"Перенеси {p1[2]} на {d1}-е число."], a_ans,
                [f"Перенеси {p2[2]} на {d1}-е число."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(p1[3])} {d1} нче көнгә күчер."], a_ans,
                [f"{cap_first(p2[3])} {d1} нче көнгә күчер."], b_ans,
            )
            by_lang["mix"] = (
                [f"{cap_first(p1[2])} {d1} нче көнгә күчер."], a_ans,
                [f"{cap_first(p2[2])} {d1} нче көнгә күчер."], b_ans,
            )
        elif cue == "missing_id":
            sh = rng.choice(PARCEL_SHARED)
            state = [
                {"id": i1, "ru": sh[0], "tt": sh[1], "day": cur1},
                {"id": i2, "ru": sh[2], "tt": sh[3], "day": cur2},
            ]
            a_ans = {"op": "hold_pickup", "id": i1}
            b_ans = {"op": "ask", "field": "id"}
            by_lang["ru"] = (
                [f"Оставь в пункте выдачи: {sh[4]}."], a_ans,
                [f"Оставь в пункте выдачи: {sh[6]}."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(sh[5])} бирү пунктында калдыр."], a_ans,
                [f"{cap_first(sh[7])} бирү пунктында калдыр."], b_ans,
            )
            by_lang["mix"] = (
                [f"Оставь {sh[5]} в пункте выдачи."], a_ans,
                [f"Оставь {sh[7]} в пункте выдачи."], b_ans,
            )
        elif cue == "missing_param":
            a_ans = {"op": "reschedule_day", "id": i1, "day": d1}
            b_ans = {"op": "ask", "field": "day"}
            by_lang["ru"] = (
                [f"Перенеси {p1[2]} на {d1}-е число."], a_ans,
                [f"Перенеси {p1[2]} на другое число, дату назову позже."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(p1[3])} {d1} нче көнгә күчер."], a_ans,
                [f"{cap_first(p1[3])} башка көнгә күчер, көнен әле белмим."], b_ans,
            )
            by_lang["mix"] = (
                [f"{cap_first(p1[2])} {d1} нче көнгә күчер."], a_ans,
                [f"{cap_first(p1[2])} башка көнгә күчер, дата әле билгесез."], b_ans,
            )
        elif cue == "correction":
            a_ans = {"op": "reschedule_day", "id": i1, "day": d2}
            b_ans = {"op": "reschedule_day", "id": i1, "day": d1}
            by_lang["ru"] = (
                [f"Перенеси {p1[2]} на {d1}-е число.", f"Нет, исправь на {d2}-е число."], a_ans,
                [f"Перенеси {p1[2]} на {d1}-е число.", "Да, всё верно, оставь эту дату."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(p1[3])} {d1} нче көнгә күчер.", f"Юк, {d2} нче көнгә төзәт."], a_ans,
                [f"{cap_first(p1[3])} {d1} нче көнгә күчер.", "Әйе, дөрес, шулай калдыр."], b_ans,
            )
            by_lang["mix"] = (
                [f"Перенеси {p1[2]} {d1} нче көнгә.", f"Юк, исправь на {d2}-е число."], a_ans,
                [f"Перенеси {p1[2]} {d1} нче көнгә.", "Әйе, всё верно."], b_ans,
            )
        elif cue == "withdrawal":
            a_ans = {"op": "reschedule_day", "id": i1, "day": d1}
            b_ans = {"op": "keep"}
            by_lang["ru"] = (
                [f"Перенеси {p1[2]} на {d1}-е число.", "Да, подтверждаю, перенеси."], a_ans,
                [f"Перенеси {p1[2]} на {d1}-е число.", "Нет, передумал, ничего не меняй."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(p1[3])} {d1} нче көнгә күчер.", "Әйе, раслыйм, күчер."], a_ans,
                [f"{cap_first(p1[3])} {d1} нче көнгә күчер.", "Юк, кирәкми, берни дә үзгәртмә."], b_ans,
            )
            by_lang["mix"] = (
                [f"{cap_first(p1[2])} {d1} нче көнгә күчер.", "Әйе, перенеси."], a_ans,
                [f"{cap_first(p1[2])} {d1} нче көнгә күчер.", "Юк, передумал, калдыр."], b_ans,
            )
        elif cue == "negation_scope":
            a_ans = {"op": "reschedule_day", "id": i2, "day": d1}
            b_ans = {"op": "reschedule_day", "id": i1, "day": d1}
            by_lang["ru"] = (
                [f"Не переноси {p1[2]}, а перенеси {p2[2]} на {d1}-е число."], a_ans,
                [f"Перенеси {p1[2]} на {d1}-е число, а {p2[2]} не трогай."], b_ans,
            )
            by_lang["tt"] = (
                [f"{cap_first(p1[3])} күчермә, ә {p2[3]} {d1} нче көнгә күчер."], a_ans,
                [f"{cap_first(p1[3])} {d1} нче көнгә күчер, ә {p2[4]} тимә."], b_ans,
            )
            by_lang["mix"] = (
                [f"{cap_first(p1[2])} күчермә, перенеси {p2[2]} {d1} нче көнгә."], a_ans,
                [f"Перенеси {p1[2]} {d1} нче көнгә, ә {p2[2]} не трогай."], b_ans,
            )
        else:
            raise ValueError(cue)

        fid = f"prc_{idx + 1:03d}_{cue}"
        for lang in ("ru", "tt", "mix"):
            ta, aa, tb, ab = by_lang[lang]
            rows.append({
                "pair_id": f"{fid}_{lang}",
                "family_id": fid,
                "domain": "parcel_deliveries",
                "cue": cue,
                "lang": lang,
                "prompt_a": fmt_prompt(PARCEL_INSTR, "Доставки", state, ta),
                "answer_a": cjson(aa),
                "prompt_b": fmt_prompt(PARCEL_INSTR, "Доставки", state, tb),
                "answer_b": cjson(ab),
            })
    return rows


def generate_all(seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return gen_library_families(rng, 120) + gen_parcel_families(rng, 120)


def verify_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(rows) == 720, f"Expected 720 pairs, got {len(rows)}"
    fams = {r["family_id"] for r in rows}
    assert len(fams) == 240, f"Expected 240 families, got {len(fams)}"
    by_dom: dict[str, int] = {}
    by_lang: dict[str, int] = {}
    by_cue_fams: dict[str, set[str]] = {}
    prompts: set[str] = set()
    blocked = 0
    ops_seen: set[str] = set()

    dash_re = re.compile(r"[\u2014\u2013]")
    sec_re = re.compile(r"hf_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9-]{16,}|AIza[A-Za-z0-9_-]{20,}|KGAT_[A-Za-z0-9]{16,}")

    for r in rows:
        by_dom[r["domain"]] = by_dom.get(r["domain"], 0) + 1
        by_lang[r["lang"]] = by_lang.get(r["lang"], 0) + 1
        by_cue_fams.setdefault(r["cue"], set()).add(r["family_id"])
        assert r["answer_a"] != r["answer_b"], f"Identical answers in {r['pair_id']}"
        for pk, ak in (("prompt_a", "answer_a"), ("prompt_b", "answer_b")):
            p = r[pk]
            assert p not in prompts, f"Duplicate prompt in {r['pair_id']}"
            prompts.add(p)
            assert not dash_re.search(p), f"Dash in {r['pair_id']}"
            assert not sec_re.search(p), f"Secret match in {r['pair_id']}"
            obj = json.loads(r[ak])
            op = obj["op"]
            assert op not in FORBIDDEN_OPS, f"Forbidden op {op} in {r['pair_id']}"
            ops_seen.add(op)
            if op in ("keep", "ask"):
                blocked += 1

    assert by_dom == {"library_loans": 360, "parcel_deliveries": 360}, by_dom
    assert by_lang == {"ru": 240, "tt": 240, "mix": 240}, by_lang
    assert all(len(v) == 30 for v in by_cue_fams.values()) and len(by_cue_fams) == 8, {k: len(v) for k, v in by_cue_fams.items()}
    assert blocked >= 360, f"Expected >=360 blocked cases, got {blocked}"

    # Verify zero overlap against calendar pilot & existing train/timers datasets if present locally
    cal_path = Path("/root/runs/ameli-zero-research-20261227/pilot/prompts.jsonl")
    if cal_path.is_file():
        cal_prompts = {json.loads(ln)["prompt"] for ln in cal_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        assert not (prompts & cal_prompts), "Overlap with calendar pilot!"

    train_gen = Path("/root/projects/personal/ameli-zero/src/build_paired_action_dataset.py")
    if train_gen.is_file():
        with tempfile.TemporaryDirectory() as td:
            subprocess.run([sys.executable, str(train_gen), "--out-dir", td], capture_output=True, text=True, check=True)
            other_p: set[str] = set()
            for fn in ("train_pairs.jsonl", "val_unseen_timers.jsonl"):
                for ln in (Path(td) / fn).read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        o = json.loads(ln)
                        other_p.add(o["prompt_a"])
                        other_p.add(o["prompt_b"])
            for ln in (Path(td) / "train_unpaired.jsonl").read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    other_p.add(json.loads(ln)["prompt"])
            assert not (prompts & other_p), "Overlap with train/timers dataset!"

    return {
        "families": len(fams),
        "pairs": len(rows),
        "cases": len(rows) * 2,
        "by_domain": by_dom,
        "by_lang": by_lang,
        "cues": {k: len(v) for k, v in sorted(by_cue_fams.items())},
        "blocked_cases": blocked,
        "ops_seen": sorted(ops_seen),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default="")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    rows = generate_all(args.seed)
    stats = verify_rows(rows)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        raw = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        out_p.write_text(raw, encoding="utf-8")
        stats["out"] = str(out_p)
        stats["sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    if args.self_test:
        print("UNSEEN_240_SELF_TEST_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
