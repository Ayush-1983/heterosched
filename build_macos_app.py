"""
Native macOS `.app` Bundle Compiler (`build_macos_app.py`).

Builds `HeteroSched.app` using macOS's native `swiftc` compiler (Cocoa + WebKit),
generates a Retina `.icns` icon via PIL + `iconutil`, and writes `Info.plist`.

Run:
    python3 build_macos_app.py
    open HeteroSched.app
"""

import os
import plistlib
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SWIFT_SRC = os.path.join(BASE_DIR, "macos_app", "HeteroSchedApp.swift")
APP_BUNDLE = os.path.join(BASE_DIR, "HeteroSched.app")


def generate_icon_icns(dest_icns_path: str) -> None:
    """Renders a clean dark-silicon technical app icon and compiles to .icns."""
    size = 1024
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # macOS squircle background (#0d0e12 with subtle #272730 border)
    pad = 84
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=190,
        fill=(13, 14, 18, 255),
        outline=(46, 46, 58, 255),
        width=8,
    )

    # Inner silicon die frame
    die_pad = 250
    draw.rounded_rectangle(
        [die_pad, die_pad, size - die_pad, size - die_pad],
        radius=56,
        fill=(20, 22, 29, 255),
        outline=(16, 185, 129, 255),
        width=14,
    )

    # Dual heterogeneous cores inside die (CPU Blue + GPU Emerald)
    draw.rounded_rectangle([310, 310, 492, 714], radius=24, fill=(59, 130, 246, 220))
    draw.rounded_rectangle([532, 310, 714, 714], radius=24, fill=(16, 185, 129, 235))

    # Pin traces around silicon die
    pin_positions = [340, 455, 569, 684]
    for p in pin_positions:
        # Top & Bottom pins
        draw.line([(p, 175), (p, 245)], fill=(161, 161, 170, 255), width=16)
        draw.line([(p, 779), (p, 849)], fill=(161, 161, 170, 255), width=16)
        # Left & Right pins
        draw.line([(175, p), (245, p)], fill=(161, 161, 170, 255), width=16)
        draw.line([(779, p), (849, p)], fill=(161, 161, 170, 255), width=16)

    iconutil = shutil.which("iconutil")
    if not iconutil:
        return

    with tempfile.TemporaryDirectory() as tmp:
        iconset = os.path.join(tmp, "AppIcon.iconset")
        os.makedirs(iconset, exist_ok=True)
        for pt in [16, 32, 128, 256, 512]:
            im1 = img.resize((pt, pt), Image.Resampling.LANCZOS)
            im1.save(os.path.join(iconset, f"icon_{pt}x{pt}.png"))
            im2 = img.resize((pt * 2, pt * 2), Image.Resampling.LANCZOS)
            im2.save(os.path.join(iconset, f"icon_{pt}x{pt}@2x.png"))

        subprocess.run([iconutil, "-c", "icns", iconset, "-o", dest_icns_path], check=True)


def build_bundle() -> str:
    if sys.platform != "darwin":
        raise RuntimeError("build_macos_app.py targets macOS (use desktop_app.py on Linux).")

    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise RuntimeError("swiftc not found; install Xcode Command Line Tools.")

    contents_dir = os.path.join(APP_BUNDLE, "Contents")
    macos_dir = os.path.join(contents_dir, "MacOS")
    res_dir = os.path.join(contents_dir, "Resources")
    os.makedirs(macos_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    icns_path = os.path.join(res_dir, "AppIcon.icns")
    generate_icon_icns(icns_path)

    plist_data = {
        "CFBundleName": "HeteroSched",
        "CFBundleDisplayName": "HeteroSched",
        "CFBundleIdentifier": "edu.vit.ff180.heterosched",
        "CFBundleVersion": "2.4.0",
        "CFBundleShortVersionString": "2.4",
        "CFBundlePackageType": "APPL",
        "CFBundleExecutable": "HeteroSched",
        "CFBundleIconFile": "AppIcon",
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "NSAppTransportSecurity": {"NSAllowsArbitraryLoads": True},
    }
    with open(os.path.join(contents_dir, "Info.plist"), "wb") as f:
        plistlib.dump(plist_data, f)

    bin_path = os.path.join(macos_dir, "HeteroSched")
    cmd = [
        swiftc,
        "-O",
        "-swift-version",
        "5",
        SWIFT_SRC,
        "-framework",
        "Cocoa",
        "-framework",
        "WebKit",
        "-o",
        bin_path,
    ]
    subprocess.run(cmd, check=True)
    os.chmod(bin_path, 0o755)

    # Ad-hoc sign so macOS Gatekeeper / Apple Silicon runs the local bundle cleanly
    codesign = shutil.which("codesign")
    if codesign:
        subprocess.run([codesign, "--force", "--deep", "--sign", "-", APP_BUNDLE], check=False)

    print(f"[build_macos_app] Built native macOS app bundle -> {APP_BUNDLE}")
    return APP_BUNDLE


if __name__ == "__main__":
    build_bundle()
