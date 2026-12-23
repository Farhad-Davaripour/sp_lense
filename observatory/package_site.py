"""Create a deterministic, dependency-free Azure App Service site package."""

import hashlib
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
SHARED = BASE.parent / "web"
DEST = BASE.parent / ".local" / "arctic-relay.zip"
APP = ("server.mjs", "board.mjs", "research.mjs", "package.json")
FILES = (
    "index.html",
    "results.html",
    "results.css",
    "results.js",
    "reports.js",
    "report-model.js",
    "study-data.js",
    "screen.css",
    "mark.svg",
    "watch.js",
    "playback-state.js",
    "catalog.js",
    "scene.js",
    "landmarks.js",
    "world.js",
    "road-layout.js",
    "roads.js",
    "island.js",
    "coast.js",
    "crew.js",
    "humanoids.js",
    "building-kit.js",
    "buildings.js",
    "company-buildings.js",
    "data-centers.js",
    "facility-buildings.js",
    "software-view.js",
    "assets/atlas-q3.webp",
    "assets/strata.webp",
    "assets/strata.jpg",
    "assets/fox-t1.webp",
    "assets/snowcat-d1.webp",
    "assets/terrain/rock-color.webp",
    "assets/terrain/rock-normal.webp",
    "assets/terrain/snow-color.webp",
    "assets/terrain/snow-normal.webp",
    "assets/terrain/SOURCE.md",
    "vendor/fonts/space-grotesk.woff2",
    "vendor/fonts/ibm-plex-mono.woff2",
    "vendor/fonts/SPACE-GROTESK-LICENSE",
    "vendor/fonts/IBM-PLEX-MONO-LICENSE",
    "vendor/three/LICENSE",
    "vendor/three/three.core.min.js",
    "vendor/three/three.module.min.js",
    "vendor/three/OrbitControls.js",
)


def main():
    DEST.parent.mkdir(exist_ok=True)
    paths = {n: BASE / n for n in APP}
    paths["LICENSE"] = BASE.parent / "LICENSE"
    for item in FILES:
        new = BASE / "web" / item
        paths["web/" + item] = new if new.exists() else SHARED / item
    with zipfile.ZipFile(DEST, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for name, path in sorted(paths.items()):
            if path.is_symlink() or not path.is_file():
                raise ValueError("Missing or linked asset: " + name)
            data = path.read_bytes()
            if path.suffix not in (".woff2", ".webp", ".jpg"):
                data = data.replace(b"\r\n", b"\n")
            f = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            f.external_attr = 0o100644 << 16
            package.writestr(
                f, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6
            )
    print(
        f"Packaged {len(paths)} files in {DEST}. SHA-256 {hashlib.sha256(DEST.read_bytes()).hexdigest()}"
    )


if __name__ == "__main__":
    main()
