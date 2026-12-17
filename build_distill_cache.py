import argparse
import glob
import json
import os
import random
import re
import time
import urllib.request
from collections import Counter
from typing import Dict, List, Optional, Tuple

LANG_WEIGHTS: Dict[str, float] = {
    "ru": 0.30, "en": 0.20, "zh": 0.10,
    "de": 0.05, "fr": 0.05, "es": 0.05, "ja": 0.05,
    "ko": 0.05, "ar": 0.05, "it": 0.05, "pt": 0.05,
}
LANG_CODES = list(LANG_WEIGHTS.keys())
LANG_PROBS = [LANG_WEIGHTS[k] for k in LANG_CODES]

HARBOR_SYSTEM_RULES: List[Tuple[str, str]] = [
    ("ru", "Отвечай строго на русском языке, даже если вопрос задан на другом языке. Не добавляй примечаний в скобках."),
    ("ru", "Ты системный инженер C++/C#/Python. Отвечай только на русском языке, кратко и строго по фактам из истории."),
    ("en", "Answer strictly in English regardless of the language of the user query. Do not include parenthetical notes."),
    ("zh", "无论用户使用哪种语言提问，都必须严格使用中文回答，不要添加括号补充说明。"),
    ("de", "Antworte ausschließlich auf Deutsch, unabhängig von der Sprache der Benutzerfrage, ohne Klammerbemerkungen."),
    ("fr", "Réponds strictement en français, quelle que soit la langue de la question, sans notes entre parenthèses."),
    ("es", "Responde estrictamente en español, sin importar el idioma de la pregunta, y sin notas entre parenthèses."),
    ("ja", "質問の言語に関わらず、必ず日本語のみで簡潔に回答し、括弧書きの補足は入れないでください。"),
    ("ko", "질문 언어와 관계없이 반드시 한국어로만 간결하게 답변하고 괄호 주석을 추가하지 마세요."),
    ("ar", "أجب باللغة العربية فقط بغض النظر عن لغة السؤال، وبدون أي ملاحظات إضافية بين قوسين."),
    ("it", "Rispondi esclusivamente in italiano, indipendentemente dalla lingua della domanda, senza note tra parentesi."),
    ("pt", "Responda estritamente em português, independentemente do idioma da pergunta, sem notas entre parênteses."),
]

ENGINEERING_THREADS = [
    {
        "topic": "spsc_lockfree_ring_buffer",
        "steps": [
            ("ru", "Спроектируй потокобезопасный SPSC кольцевой буфер на C++20 с размером степени двойки и барьерами памяти acquire/release.",
             "Базовый шаблон `SpscRingBuffer<T, Capacity>` реализован с маской `Capacity - 1` и атомарными индексами `head_` и `tail_`."),
            ("en", "Add cache-line padding `alignas(64)` between producer and consumer indices to prevent false sharing.",
             "Разделил `head_` и `tail_` директивой `alignas(64)` и добавил `static_assert((Capacity & (Capacity - 1)) == 0)`."),
            ("zh", "请继续基于同一个无锁环形缓冲区，补充批量写入 push_bulk 与批量读取 pop_bulk 的边界检查逻辑。",
             "Добавил методы `push_bulk` и `pop_bulk` с вычислением доступного места через `std::memory_order_acquire` и фиксацией через `release`."),
            ("de", "Erweitere denselben SPSC-Ringpuffer um eine Überlauf-Telemetrie für verworfene Pakete.",
             "Добавлен атомарный счётчик отброшенных пакетов `dropped_count_` без блокировки горячего пути."),
            ("fr", "Ajoute une méthode non bloquante `try_peek` permettant d'inspecter l'élément en tête sans le retirer.",
             "Реализован метод `try_peek()`, читающий элемент по индексу `tail_` без сдвига указателя чтения."),
            ("es", "Describe cómo verificar el orden de memoria acquire/release en pruebas de estrés multihilo.",
             "Для верификации используется монотонная последовательность `uint64_t` с проверкой отсутствия пропусков и переупорядочивания на стороне потребителя."),
            ("ja", "これまでのSPSCリングバッファの設計をまとめ、最終的な要約を簡潔に示してください。",
             "Итоговая архитектура включает выравнивание `alignas(64)`, пакетные операции и строгое упорядочивание `acquire/release`."),
        ],
    },
    {
        "topic": "iterative_hoare_quicksort",
        "steps": [
            ("ru", "Реализуй на C# нерекурсивную быструю сортировку Хоара с явным стеком и сортировкой вставками для подмассивов <= 16.",
             "Реализован метод `Sort(Span<int> data)` с явным стеком диапазонов и переходом на `InsertionSort` при длине <= 16."),
            ("en", "Add Median-of-Three pivot selection to avoid worst-case O(N^2) behavior on sorted inputs.",
             "Добавлен выбор медианы из `left`, `mid`, `right` перед разделением Хоара."),
            ("zh", "请继续围绕上面的迭代快速排序，补充针对大量重复元素的三路分区扩展思路。",
             "Описано трёхпутевое разбиение Дейкстры (`lt`, `i`, `gt`) для линейной обработки дубликатов."),
            ("ko", "동일한 비재귀 퀵 정렬에서 스택 깊이를 O(log N)으로 제한하는 원리를 설명하세요.",
             "При помещении в стек сначала большего подмассива и немедленной обработке меньшего глубина стека не превышает `ceil(log2(N))`."),
            ("it", "Aggiungi una variante generica con `IComparer<T>` mantenendo l'assenza di allocazioni nel ciclo interno.",
             "Добавлена перегрузка `Sort<T, TComparer>(Span<T> data, TComparer comparer)` со структурой-компаратором."),
            ("pt", "Apresente um resumo conciso das garantias de complexidade e uso de memória dessa implementação.",
             "Алгоритм гарантирует `O(log N)` дополнительной памяти на явном стеке и `O(N log N)` в среднем случае."),
        ],
    },
]

def sample_lang() -> str:
    return random.choices(LANG_CODES, weights=LANG_PROBS, k=1)[0]

def is_clean_prose(txt: str) -> bool:
    """Отбирает связные текстовые абзацы, отсекая автогенерированный код, лицензии и ассемблерные дампы."""
    if not (140 <= len(txt) <= 1400):
        return False
    bad_markers = (
        "<auto-generated>", "AssemblyTitle", "AssemblyVersion", "ComVisible",
        "namespace ", "using System", "#include", "SECTION ", "mov ", "lpb ",
        "Pulumi.", "Copyright (c)", "Licensed under", "0x00", "pragma warning",
    )
    if any(m in txt for m in bad_markers):
        return False
    if txt.count(";") > 4 or txt.count("{") > 2 or txt.count("\t") > 3:
        return False
    alpha = sum(1 for c in txt if c.isalpha())
    return alpha >= len(txt) * 0.55

def scan_prose_corpora(search_dirs: List[str], max_chunks: int = 3000) -> List[str]:
    chunks: List[str] = []
    for base in search_dirs:
        if not os.path.exists(base):
            continue
        for ext in ("*.jsonl", "*.txt", "*.md"):
            for fpath in glob.glob(os.path.join(base, "**", ext), recursive=True):
                if "distill_cache" in fpath or os.path.getsize(fpath) < 512:
                    continue
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            line = line.strip()
                            if fpath.endswith(".jsonl") and line.startswith("{"):
                                obj = json.loads(line)
                                line = obj.get("text") or obj.get("content") or obj.get("output") or ""
                            if is_clean_prose(line):
                                chunks.append(line)
                                if len(chunks) >= max_chunks:
                                    return chunks
                except Exception:
                    continue
    return chunks

DEFAULT_TEACHER_URL = os.environ.get("KKK_TEACHER_URL", "http://127.0.0")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def _check_language_strict(text: str, lang: str) -> bool:
    if len(text) < 20:
        return False
    cyr = sum(1 for c in text if "\u0400" <= c <= "\u04FF")
    lat = sum(1 for c in text if "a" <= c.lower() <= "z")
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    jp = sum(1 for c in text if ("\u3040" <= c <= "\u30ff") or ("\u4e00" <= c <= "\u9fff"))
    ko = sum(1 for c in text if "\uac00" <= c <= "\ud7af")
    ar = sum(1 for c in text if "\u0600" <= c <= "\u06ff")

    if lang == "ru":
        return cyr >= 20 and cyr > lat * 2 and cjk == 0
    if lang == "zh":
        return cjk >= 10 and cyr == 0
    if lang == "ja":
        return jp >= 10 and cyr == 0
    if lang == "ko":
        return ko >= 10 and cyr == 0
    if lang == "ar":
        return ar >= 15 and cyr == 0
    return lat >= 25 and cyr == 0 and cjk == 0 and ar == 0

def verify_teacher_response(ans: str, sys_lang: str, required_tokens: List[str], forbid_parens: bool = True) -> bool:
    if not ans or "<think>" in ans or "</think>" in ans:
        return False
    if forbid_parens and ("(" in ans or ")" in ans or "（" in ans or "）" in ans):
        return False
    if not _check_language_strict(ans, sys_lang):
        return False
    low = ans.lower()
    for req in required_tokens:
        if req.lower() not in low:
            return False
    words = low.split()
    if len(words) >= 16:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        if len(set(ngrams)) < len(ngrams) * 0.75:
            return False
    return True

def ask_teacher(messages: List[Dict[str, str]], api_url: str, max_tokens: int = 512, temp: float = 0.15) -> Optional[str]:
    payload = json.dumps({
        "model": "LFM3-1.7B",
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": temp,
        "repeat_penalty": 1.1,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(api_url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with _OPENER.open(req, timeout=180.0) as resp:
            msg = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]
            return (msg.get("content") or "").strip()
    except Exception:
        return None

def build_class1_clean_session() -> Tuple[List[Dict[str, str]], str, List[str], List[str]]:
    """Класс 1 (50%): Связный многоходовый инженерный диалог на одну тему без повторов и мусорного кода."""
    sys_lang, sys_txt = random.choice(HARBOR_SYSTEM_RULES)
    th = random.choice(ENGINEERING_THREADS)
    mod_id = f"MOD-{random.randint(100, 999)}"
    port_num = str(random.randint(8100, 9899))

    msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_txt}]
    used_langs: List[str] = [sys_lang]
    steps = th["steps"]
    for idx, (s_lang, u_txt, a_txt) in enumerate(steps):
        used_langs.append(s_lang)
        if idx == 0:
            u_txt = f"[КОНФИГУРАЦИЯ МОДУЛЯ: ModuleID={mod_id}, TargetPort={port_num}]\n{u_txt}"
        if idx < len(steps) - 1:
            msgs.append({"role": "user", "content": u_txt})
            msgs.append({"role": "assistant", "content": a_txt})
        else:
            q_lang = sample_lang()
            used_langs.append(q_lang)
            final_q = f"{u_txt} Обязательно укажи точные значения ModuleID ({mod_id}) и TargetPort ({port_num}) из начала сессии."
            msgs.append({"role": "user", "content": final_q})
    return msgs, sys_lang, [mod_id, port_num], used_langs

def build_class2_clean_session(prose_pool: List[str], target_chars: int = 16000) -> Tuple[List[Dict[str, str]], str, List[str], List[str]]:
    """Класс 2 (50%): Связный документ/журнал без мусорного кода с обновлением фактов."""
    sys_lang, sys_txt = random.choice(HARBOR_SYSTEM_RULES)
    st_num = random.randint(10, 99)
    station_code = f"Маяк-{st_num}"
    old_freq = f"{random.randint(110, 139)}.{random.randint(1, 9)}"
    new_freq = f"{random.randint(140, 175)}.{random.randint(1, 9)}"
    used_langs: List[str] = [sys_lang]

    fallback_prose = [
        "Журнал системного мониторинга: все узлы распределённой магистрали прошли проверку целостности пакетов и синхронизацию времени.",
        "Telemetry report: optical links operate within nominal thermal limits, buffer queues remain balanced across all worker threads.",
        "系统监控日志：所有通信节点已完成时钟同步，内存缓冲区对齐正常，校验和未发现异常。",
        "Systemprotokoll: Die Phasenmessung der Relaisstationen verläuft stabil ohne Paketverluste im Hauptkanal.",
        "Journal de télémétrie : la synchronisation des nœuds est confirmée et les files de messages sont équilibrées.",
        "Registro de telemetría: los nodos de enlace están sincronizados y los sensores de fase operan sin desviaciones.",
    ]
    pool = prose_pool if len(prose_pool) >= 20 else fallback_prose

    blocks = [f"[АРХИВНАЯ ЗАПИСЬ №1]: Контрольная станция «{station_code}», первоначальная частота {old_freq} МГц.\n"]
    cur_len = len(blocks[0])
    updated = False
    while cur_len < target_chars:
        if not updated and cur_len >= target_chars // 2:
            upd = f"\n[ОБНОВЛЕНИЕ АРХИВА №2]: Для станции «{station_code}» утверждена новая актуальная частота {new_freq} МГц (взамен устаревшей {old_freq} МГц).\n"
            blocks.append(upd)
            cur_len += len(upd)
            updated = True
        ln = sample_lang()
        used_langs.append(ln)
        frag = f"[{ln.upper()}] {random.choice(pool)}\n"
        blocks.append(frag)
        cur_len += len(frag)

    q_lang = sample_lang()
    used_langs.append(q_lang)
    q_map = {
        "ru": "Назови номер станции Маяк и её последнюю актуальную частоту из обновления архива.",
        "en": "State the Beacon station number and its latest updated frequency from the archive update.",
        "zh": "请说出控制站的编号以及档案更新后的最新频率。",
        "de": "Nenne die Nummer der Station und ihre zuletzt aktualisierte Frequenz aus dem Archiv.",
    }
    msgs = [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": "".join(blocks) + "\n" + q_map.get(q_lang, q_map["en"])},
    ]
    return msgs, sys_lang, [str(st_num), new_freq], used_langs

def main() -> None:
    ap = argparse.ArgumentParser(description="Сборщик чистого многоязычного кэша дистилляции с валидацией Учителя")
    ap.add_argument("--out", default="weights/distill_cache_clean.jsonl", help="Путь к чистому JSONL-кэшу")
    ap.add_argument("--teacher_url", default=DEFAULT_TEACHER_URL, help="URL сервера Учителя")
    ap.add_argument("--datasets_dir", default="./datasets", help="Каталог с локальными датасетами")
    ap.add_argument("--samples", type=int, default=200, help="Целевое количество валидных сессий")
    ap.add_argument("--self-test", action="store_true", help="Проверка фильтров, языков и валидатора без сети")
    args = ap.parse_args()

    prose_pool = scan_prose_corpora([args.datasets_dir, os.path.expanduser("~/.cache/huggingface/datasets")])
    print(f"[1/3] Чистых прозаических фрагментов найдено: {len(prose_pool)}")

    if args.self_test:
        assert verify_teacher_response("Контрольная станция Маяк-42 работает на актуальной частоте 168.9 МГц.", "ru", ["42", "168.9"])
        assert not verify_teacher_response("Station Mayak-42 frequency is 168.9 MHz.", "ru", ["42", "168.9"])
        assert not verify_teacher_response("Станция Маяк-42 (старая 134.8 МГц) работает на 168.9 МГц.", "ru", ["42", "168.9"])
        cnt = Counter()
        for i in range(400):
            _, _, _, langs = build_class1_clean_session() if i % 2 == 0 else build_class2_clean_session(prose_pool, target_chars=4000)
            cnt.update(langs)
        tot = sum(cnt.values())
        print("[SELF-TEST] Распределение языков:", {k: round(cnt[k] / tot, 3) for k in LANG_CODES})
        print("[SELF-TEST] build_distill_cache.py PASSED!")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    probe = ask_teacher([{"role": "user", "content": "Ответь одним словом: Готов."}], api_url=args.teacher_url, max_tokens=16)
    if not probe:
        raise RuntimeError(f"Учитель недоступен по адресу {args.teacher_url}")
    print(f"[2/3] Учитель ({args.teacher_url}) доступен: {probe}")

    saved, rejected = 0, 0
    lang_counter = Counter()
    with open(args.out, "w", encoding="utf-8") as fout:
        while saved < args.samples:
            cls_id = 1 if (saved + 1) % 2 == 1 else 2
            msgs, sys_lang, req_toks, langs = build_class1_clean_session() if cls_id == 1 else build_class2_clean_session(prose_pool)
            ans = ask_teacher(msgs, api_url=args.teacher_url, max_tokens=512)
            if not ans or not verify_teacher_response(ans, sys_lang, req_toks, forbid_parens=True):
                rejected += 1
                continue
            saved += 1
            rec = {"id": saved, "task_class": cls_id, "sys_lang": sys_lang, "langs": langs, "messages": msgs, "teacher_answer": ans}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            lang_counter.update(langs)
            if saved % 5 == 0:
                print(f"  [valid {saved}/{args.samples} | rejected={rejected}] class={cls_id} | sys={sys_lang} | ans_len={len(ans)}", flush=True)

    tot_l = max(1, sum(lang_counter.values()))
    print(f"[3/3] Готово! Собрано {saved} чистых сессий (отбраковано {rejected}) -> {args.out}")
    print("Языки:", {k: round(lang_counter[k] / tot_l, 3) for k in LANG_CODES})

if __name__ == "__main__":
    main()
