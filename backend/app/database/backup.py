"""
Sauvegarde et restauration de la solution (CPS : politique de
sauvegarde et de restauration).

Une archive contient la base (réclamations, conversations, parcours,
avis), la base de connaissances Markdown, les formulaires PDF, l'index
ChromaDB et les modèles du classifieur.

    python -m backend.app.database.backup create
    python -m backend.app.database.backup list
    python -m backend.app.database.backup restore <archive> --yes

La base est copiée par l'API de sauvegarde de SQLite : la copie est
cohérente même pendant que le serveur tourne. La restauration, elle,
se fait serveur arrêté, et sauvegarde d'abord l'état courant.

Les archives contiennent des données personnelles : elles restent sur
l'infrastructure de la NARSA.
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from datetime import datetime
from pathlib import Path

from backend.app.core.config import PROJECT_ROOT, settings


DATABASE_ENTRY = "narsa.db"
FOLDERS = {
    "documents": PROJECT_ROOT / "backend" / "data" / "documents",
    "forms": PROJECT_ROOT / "backend" / "data" / "forms",
    "chroma_db": PROJECT_ROOT / "backend" / "data" / "chroma_db",
    "models": PROJECT_ROOT / "backend" / "models",
}


def sqlite_path(database_url: str) -> Path:
    prefix = "sqlite:///"

    if not database_url.startswith(prefix):
        raise SystemExit(
            "Sauvegarde prévue pour SQLite. Pour PostgreSQL, "
            "utilisez pg_dump et pg_restore."
        )

    return Path(database_url[len(prefix):])


def list_backups(backup_dir: Path) -> list[Path]:
    """Archives de la plus ancienne à la plus récente."""
    return sorted(backup_dir.glob("narsa-*.zip"))


def create_backup(
    database: Path,
    folders: dict[str, Path],
    backup_dir: Path,
    keep: int,
    label: str = "",
) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    archive = backup_dir / (
        f"narsa-{stamp}" + (f"-{label}" if label else "") + ".zip"
    )

    with tempfile.TemporaryDirectory() as temporary:
        snapshot = Path(temporary) / DATABASE_ENTRY

        if database.exists():
            with closing(sqlite3.connect(database)) as source, closing(
                sqlite3.connect(snapshot)
            ) as target:
                source.backup(target)

        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            if snapshot.exists():
                bundle.write(snapshot, DATABASE_ENTRY)

            for name, folder in folders.items():
                if not folder.is_dir():
                    continue

                for path in sorted(folder.rglob("*")):
                    if path.is_file():
                        bundle.write(
                            path,
                            f"{name}/{path.relative_to(folder).as_posix()}",
                        )

    # Rotation : seules les `keep` archives les plus récentes restent
    # (keep=0 : aucune suppression).
    if keep:
        for old in list_backups(backup_dir)[:-keep]:
            old.unlink()

    return archive


def restore_backup(
    archive: Path,
    database: Path,
    folders: dict[str, Path],
    backup_dir: Path,
) -> Path:
    """Remet la solution dans l'état de l'archive ; retourne le filet."""
    with zipfile.ZipFile(archive) as bundle:
        if DATABASE_ENTRY not in bundle.namelist():
            raise SystemExit(f"Archive invalide : {DATABASE_ENTRY} absente.")

        # Filet de sécurité : l'état actuel est gardé avant d'être
        # écrasé, sans rotation (elle pourrait ôter l'archive lue).
        safety = create_backup(
            database, folders, backup_dir, keep=0, label="avant-restauration"
        )

        with tempfile.TemporaryDirectory() as temporary:
            # extractall neutralise les chemins absolus et les « .. ».
            bundle.extractall(temporary)
            database.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(temporary) / DATABASE_ENTRY, database)

            for name, folder in folders.items():
                extracted = Path(temporary) / name

                if extracted.is_dir():
                    shutil.rmtree(folder, ignore_errors=True)
                    shutil.copytree(extracted, folder)

    return safety


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Sauvegarde et restauration de la plateforme NARSA."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("create", help="Crée une archive.")
    commands.add_parser("list", help="Liste les archives.")
    restore = commands.add_parser("restore", help="Restaure une archive.")
    restore.add_argument("archive", type=Path)
    restore.add_argument(
        "--yes",
        action="store_true",
        help="Confirme la restauration (serveur arrêté).",
    )
    args = parser.parse_args(argv)

    database = sqlite_path(settings.database_url)

    if args.command == "create":
        archive = create_backup(
            database, FOLDERS, settings.backup_dir, settings.backup_keep
        )
        print(f"Sauvegarde créée : {archive} ({archive.stat().st_size // 1024} Ko)")
        return

    if args.command == "list":
        archives = list_backups(settings.backup_dir)

        for archive in archives:
            print(f"{archive.name}  {archive.stat().st_size // 1024} Ko")

        if not archives:
            print(f"Aucune sauvegarde dans {settings.backup_dir}.")
        return

    if not args.yes:
        raise SystemExit(
            "La restauration remplace la base, les documents, les "
            "formulaires, l'index et les modèles. Arrêtez le serveur, "
            "puis relancez la commande avec --yes."
        )

    safety = restore_backup(
        args.archive,
        database,
        FOLDERS,
        settings.backup_dir,
    )
    print(f"Restauration terminée depuis {args.archive}.")
    print(f"L'état précédent est conservé dans {safety}.")
    print("Vous pouvez redémarrer le serveur.")


if __name__ == "__main__":
    main()
