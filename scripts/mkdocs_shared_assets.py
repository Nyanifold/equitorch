"""MkDocs hook to share docs/assets and scripts across /zh and /en builds."""

from __future__ import annotations

import pathlib

from mkdocs.structure.files import File


_ROOT_LANDING_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Equitorch Documentation</title>
  <meta http-equiv="refresh" content="0; url=./en/">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; display: grid; place-items: center; min-height: 100vh; margin: 0; background: #fafafa; color: #222; }
    .card { text-align: center; padding: 2.5rem 3rem; background: #fff; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,.08); }
    .btns { display: flex; gap: 1rem; justify-content: center; margin-top: 1.5rem; }
    a { padding: 0.65rem 1.5rem; border-radius: 8px; text-decoration: none; font-weight: 600; border: 1px solid #3f51b5; color: #3f51b5; }
    a.primary { background: #3f51b5; color: #fff; }
  </style>
  <script>
    window.location.replace("./en/");
  </script>
</head>
<body>
  <div class="card">
    <h1>Equitorch Documentation</h1>
    <p>Redirecting to English documentation... / 正在跳转至英文文档…</p>
    <div class="btns">
      <a class="primary" href="./en/">English (/en/)</a>
      <a href="./zh/">中文 (/zh/)</a>
    </div>
  </div>
</body>
</html>
"""


def on_files(files, config):
    """Inject shared docs/assets, mathjax_config.js, and lang_switch.js."""
    docs_dir = pathlib.Path(config["docs_dir"])
    shared_root = docs_dir.parent
    existing = {f.src_path for f in files}

    for rel_name in ["mathjax_config.js", "lang_switch.js"]:
        candidate = shared_root / rel_name
        if candidate.is_file() and rel_name not in existing:
            files.append(
                File(rel_name, str(shared_root), config["site_dir"], config["use_directory_urls"])
            )

    assets_dir = shared_root / "assets"
    if assets_dir.is_dir():
        for asset in sorted(assets_dir.rglob("*")):
            if asset.is_file():
                rel = asset.relative_to(shared_root).as_posix()
                if rel not in existing:
                    files.append(
                        File(rel, str(shared_root), config["site_dir"], config["use_directory_urls"])
                    )
    return files


def on_post_build(config):
    """Write bilingual root redirect page when building into site/zh or site/en."""
    site_dir = pathlib.Path(config["site_dir"])
    if site_dir.name in {"zh", "en"}:
        landing = site_dir.parent / "index.html"
        landing.write_text(_ROOT_LANDING_HTML, encoding="utf-8")
