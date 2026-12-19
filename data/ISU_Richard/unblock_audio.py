 #!/usr/bin/env python3
"""                                                                           
Скрипт для разблокировки аудио файлов (удаление метки безопасности Windows).  
                                                                              
Использование:                                                                
    python unblock_audio.py audio.mp3                                         
    python unblock_audio.py /path/to/audio.mp3                                
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path


def unblock_file_windows(file_path: str) -> bool:
    """Удаляет метку безопасности Windows (Zone.Identifier)"""
    zone_identifier = f"{file_path}:Zone.Identifier"

    try:
        # Метод 1: Удаление через del (работает на Windows)
        if os.name == 'nt':
            result = subprocess.run(
                ['cmd', '/c', 'del', zone_identifier],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                print(f"✓ Метка безопасности удалена")
                return True

                # Метод 2: Через PowerShell Unblock-File
            ps_cmd = f'Unblock-File -Path "{file_path}"'
            result = subprocess.run(
                ['powershell', '-Command', ps_cmd],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                print(f"✓ Файл разблокирован через PowerShell")
                return True

                # Метод 3: Создание пустого Zone.Identifier (обход блокировки)
            result = subprocess.run(
                ['cmd', '/c', f'echo.>"{zone_identifier}"'],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                print(f"✓ Метка безопасности перезаписана")
                return True

        return False
    except Exception as e:
        print(f"⚠️   Ошибка при разблокировке: {e}")
        return False


def unblock_file_unix(file_path: str) -> bool:
    """Проверка прав доступа на Unix-системах"""
    try:
        # Устанавливаем права 644 (чтение/запись для владельца)
        os.chmod(file_path, 0o644)
        print(f"✓ Права доступа установлены: 644")
        return True
    except Exception as e:
        print(f"⚠️   Ошибка при изменении прав: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Разблокировка аудио файлов (удаление меток безопасностиWindows)"
    )
    parser.add_argument("input", help="Путь к аудио файлу")
    args = parser.parse_args()

    input_path = os.path.abspath(args.input)

    if not os.path.exists(input_path):
        print(f"❌ Файл не найден: {input_path}")
        return 1

    print("=" * 70)
    print("🔓 РАЗБЛОКИРОВКА ФАЙЛА")
    print("=" * 70)
    print(f"Файл: {input_path}")
    print(f"Размер: {os.path.getsize(input_path) / (1024*1024):.2f} МБ")

    # Определяем ОС и применяем соответствующий метод
    if os.name == 'nt':  # Windows
        print("\nПлатформа: Windows")
        success = unblock_file_windows(input_path)
    else:  # Linux/macOS
        print("\nПлатформа: Unix/Linux/macOS")
        success = unblock_file_unix(input_path)

    if success:
        print(f"\n✅ Файл разблокирован: {input_path}")
        print("\nТеперь можно использовать:")
        print(f"  python main_ffmpeg.py \"{input_path}\"")
        return 0
    else:
        print(f"\n⚠️   Не удалось разблокировать автоматически")
        print("\nРучная разблокировка:")
        print("  1. ПКМ на файл → Свойства")
        print("  2. Внизу: Разблокировать ☑ → ОК")
        return 1


if __name__ == "__main__":
    sys.exit(main())
