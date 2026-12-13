"""Офлайн-выпуск ключей NeuroWings. Запускать только на компьютере издателя."""
import argparse
import base64
from datetime import date
from getpass import getpass
import json
import os
from pathlib import Path
from uuid import uuid4

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def _encode(data):
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _outside_repo(path):
    path = path.expanduser().resolve()
    if path.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Выберите папку вне проекта NeuroWings.")
    return path


def _write_new(path, data):
    # O_EXCL сохраняет старый файл, даже если одновременно идёт другой выпуск.
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
        out.write(data)


def _create_private_key(path):
    password = getpass("Придумайте пароль к файлу издателя (от 12 символов): ")
    if len(password) < 12 or password != getpass("Повторите пароль: "):
        raise ValueError("Пароль слишком короткий или два ввода не совпали.")
    key = Ed25519PrivateKey.generate()
    data = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(password.encode("utf-8")),
    )
    _write_new(path, data)


def _read_private_key(path):
    data = path.read_bytes()
    password = getpass("Пароль к файлу издателя: ").encode("utf-8")
    try:
        key = serialization.load_pem_private_key(data, password)
    except (ValueError, TypeError) as exc:
        raise ValueError("Проверьте пароль и файл издателя.") from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("Нужен ключ Ed25519.")
    return key


def _issue(signer, tier, owner, expires):
    issued = date.today()
    if not owner.strip() or len(owner) > 200:
        raise ValueError("Укажите имя или номер клиента длиной от 1 до 200 символов.")
    if expires and expires < issued:
        raise ValueError("Срок действия уже закончился.")
    payload = dict(v=2, tier=tier, id="NWK-" + uuid4().hex, owner=owner.strip(),
                   issued=issued.isoformat(), expires=expires.isoformat() if expires else None)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    message = "NWLIC2." + _encode(raw.encode("utf-8"))
    return message + "." + _encode(signer.sign(message.encode("ascii")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True, type=Path, help="Файл издателя вне проекта")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Создать новый файл издателя с паролем")
    commands.add_parser("public", help="Вывести открытый ключ для сборки")
    issue = commands.add_parser("issue", help="Сохранить ключ клиента в новый файл")
    issue.add_argument("--tier", required=True, choices=("pro", "lab"))
    issue.add_argument("--owner", required=True, help="Номер клиента")
    issue.add_argument("--out", required=True, type=Path, help="Новый файл вне проекта")
    term = issue.add_mutually_exclusive_group(required=True)
    term.add_argument("--expires", type=date.fromisoformat, help="Последний день в формате ГГГГ-ММ-ДД")
    term.add_argument("--perpetual", action="store_true", help="Без срока окончания")
    args = parser.parse_args(argv)
    try:
        path = _outside_repo(args.private)
        if args.command == "init":
            _create_private_key(path)
            return
        key = _read_private_key(path)
        if args.command == "public":
            print("NWPK2." + _encode(key.public_key().public_bytes_raw()))
            return
        license_key = _issue(key, args.tier, args.owner, args.expires)
        _write_new(_outside_repo(args.out), license_key.encode("ascii"))
    except FileExistsError:
        parser.error("Файл уже существует. Содержимое сохранено. Укажите другое имя.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
