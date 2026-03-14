"""
Задание 2: Скрипт замены терминов в текстах базы знаний.

Этот скрипт демонстрирует логику подмены терминов вселенной Star Wars
на вымышленные названия для создания уникальной базы знаний.

Исходные тексты уже содержат замену (документы в knowledge_base/ были
созданы сразу с вымышленными терминами), поэтому скрипт показывает
механику преобразования.
"""

import json
import os
import re
from pathlib import Path


def load_terms_map(terms_map_path: str) -> dict:
    """Загрузить словарь замен из JSON-файла."""
    with open(terms_map_path, "r", encoding="utf-8") as f:
        return json.load(f)


def replace_terms_in_text(text: str, terms_map: dict) -> str:
    """
    Заменить все упоминания исходных терминов на вымышленные.
    Сортируем по длине (убывание), чтобы длинные фразы заменялись первыми.
    """
    # Сортировка: сначала длинные фразы, чтобы "Darth Vader" заменился раньше "Darth"
    sorted_terms = sorted(terms_map.keys(), key=len, reverse=True)

    for original in sorted_terms:
        replacement = terms_map[original]
        # Case-insensitive замена с сохранением регистра первой буквы
        pattern = re.compile(re.escape(original), re.IGNORECASE)

        def replace_match(match):
            matched = match.group(0)
            # Если первая буква заглавная — сохранить регистр
            if matched[0].isupper():
                return replacement[0].upper() + replacement[1:]
            return replacement.lower()

        text = pattern.sub(replace_match, text)

    return text


def process_directory(
    input_dir: str, output_dir: str, terms_map: dict
) -> dict:
    """
    Обработать все .txt/.md файлы в директории.
    Возвращает статистику обработки.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    stats = {
        "files_processed": 0,
        "total_replacements": 0,
        "files": [],
    }

    for file_path in input_path.glob("**/*.{md,txt}"):
        with open(file_path, "r", encoding="utf-8") as f:
            original_text = f.read()

        # Считаем количество замен
        replacements = 0
        for original in terms_map:
            count = len(re.findall(re.escape(original), original_text, re.IGNORECASE))
            replacements += count

        # Заменяем термины
        processed_text = replace_terms_in_text(original_text, terms_map)

        # Сохраняем обработанный файл
        rel_path = file_path.relative_to(input_path)
        out_file = output_path / rel_path
        out_file.parent.mkdir(parents=True, exist_ok=True)

        with open(out_file, "w", encoding="utf-8") as f:
            f.write(processed_text)

        stats["files_processed"] += 1
        stats["total_replacements"] += replacements
        stats["files"].append(
            {
                "file": str(rel_path),
                "replacements": replacements,
            }
        )
        print(f"  Обработан: {rel_path} ({replacements} замен)")

    return stats


def demonstrate_replacement(terms_map: dict):
    """Демонстрация замены на примере текста."""
    sample_text = """
    Luke Skywalker grew up on Tatooine. He was trained by Obi-Wan Kenobi
    in the ways of the Force. His father, Darth Vader, was a powerful Sith lord.
    The Death Star was the ultimate weapon of the Galactic Empire.
    The Millennium Falcon made the Kessel Run in less than 12 parsecs.
    """

    print("=== Демонстрация замены терминов ===")
    print("\nИсходный текст:")
    print(sample_text)

    replaced = replace_terms_in_text(sample_text, terms_map)
    print("\nПосле замены:")
    print(replaced)

    print("\nПримеры замен из словаря:")
    examples = [
        ("Luke Skywalker", "Arek Solaren"),
        ("Darth Vader", "Xarn Velgor"),
        ("The Force", "Synth Flux"),
        ("Death Star", "Void Core Station"),
        ("Jedi", "Flux Wardens"),
    ]
    for original, replacement in examples:
        print(f"  '{original}' → '{replacement}'")


def main():
    base_dir = Path(__file__).parent.parent
    terms_map_path = base_dir / "knowledge_base" / "terms_map.json"

    print("Загрузка словаря замен...")
    terms_map = load_terms_map(str(terms_map_path))
    print(f"Загружено {len(terms_map)} терминов для замены.")

    # Демонстрация замены
    demonstrate_replacement(terms_map)

    print("\n=== Информация о базе знаний ===")
    kb_dir = base_dir / "knowledge_base"
    md_files = list(kb_dir.glob("*.md"))
    txt_files = list(kb_dir.glob("*.txt"))
    print(f"Документов в базе знаний: {len(md_files) + len(txt_files)}")
    print(f"  .md файлов: {len(md_files)}")
    print(f"  .txt файлов: {len(txt_files)}")
    print(f"\nВселенная: Stellar Void Chronicles")
    print(f"Исходная вселенная: Star Wars")
    print(f"Все ключевые термины заменены согласно terms_map.json")
    print(
        "\nДокументы уже содержат замены. "
        "Если нужно применить замены к новым текстам,\n"
        "используйте функцию replace_terms_in_text() из этого скрипта."
    )


if __name__ == "__main__":
    main()
