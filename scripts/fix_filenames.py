"""
Decodes URL-encoded file and folder names in DokuWiki pages directory.
Run from the dokuwiki project root.
"""

import os
import sys
import io
from urllib.parse import unquote

# Force UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

TARGET_DIR = os.path.join("wiki-data", "data", "pages")


def has_percent_encoding(name):
    return "%" in name


def decode_name(name):
    return unquote(name, encoding="utf-8")


def fix_directory(root_dir):
    renamed = []
    errors = []

    # topdown=False — handle nested entries first, then their parents
    for dirpath, dirnames, filenames in os.walk(root_dir, topdown=False):
        # Files first
        for filename in filenames:
            if not has_percent_encoding(filename):
                continue
            old_path = os.path.join(dirpath, filename)
            new_name = decode_name(filename)
            new_path = os.path.join(dirpath, new_name)

            if old_path == new_path:
                continue

            if os.path.exists(new_path):
                errors.append(f"CONFLICT: {new_path} already exists, skipping {old_path}")
                continue

            try:
                os.rename(old_path, new_path)
                renamed.append(f"  {filename}\n    -> {new_name}")
            except OSError as e:
                errors.append(f"ERROR: {old_path}: {e}")

        # Then rename the directory itself if its name is encoded
        dir_name = os.path.basename(dirpath)
        parent = os.path.dirname(dirpath)
        if has_percent_encoding(dir_name):
            new_dir_name = decode_name(dir_name)
            new_dirpath = os.path.join(parent, new_dir_name)

            if os.path.exists(new_dirpath):
                errors.append(f"CONFLICT: {new_dirpath} already exists, skipping {dirpath}")
                continue

            try:
                os.rename(dirpath, new_dirpath)
                renamed.append(f"  [DIR] {dir_name}\n    -> {new_dir_name}")
            except OSError as e:
                errors.append(f"ERROR: {dirpath}: {e}")

    return renamed, errors


def main():
    if not os.path.isdir(TARGET_DIR):
        print(f"Directory not found: {TARGET_DIR}")
        print("Run this script from the dokuwiki project root.")
        sys.exit(1)

    print(f"Scanning: {os.path.abspath(TARGET_DIR)}")
    print()

    renamed, errors = fix_directory(TARGET_DIR)

    if renamed:
        print(f"Renamed ({len(renamed)}):")
        for r in renamed:
            print(r)
    else:
        print("No files to rename.")

    if errors:
        print(f"\nErrors ({len(errors)}):")
        for e in errors:
            print(" ", e)

    print(f"\nDone: {len(renamed)} renamed, {len(errors)} errors.")


if __name__ == "__main__":
    main()
