"""Draw the app's icon files to match webapp/icon.svg: python packaging/make_icons.py

Writes, next to this file:
    icon.png    1024 px, the whole square (the Windows tray icon, and the source of icon.ico)
    icon.ico    Windows program and installer icon, 16 to 256 px
    icon.icns   macOS app icon, the square inside the margin macOS icons keep

The drawing is a blue rounded square with nine dots, one of them faint (a peg board
with a peg out), as in webapp/icon.svg on its 32-unit grid. Needs Pillow.
"""

from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
BLUE, WHITE = (0x1D, 0x5F, 0xA6), (255, 255, 255)
# webapp/icon.svg, in units of its 32-unit square.
CORNER, DOT, CENTERS, FAINT = 6.0, 2.6, (9.0, 16.0, 23.0), 0.35
# Drawn this many times larger and scaled down, for smooth edges.
OVERSAMPLE = 4
# A macOS app icon leaves about a tenth of its canvas free on each side (100 of 1024 px).
MAC_MARGIN = 100 / 1024


def square(size: int) -> Image.Image:
    """The icon filling a square of ``size`` pixels."""
    big = size * OVERSAMPLE
    unit = big / 32.0
    image = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, big - 1, big - 1), radius=CORNER * unit, fill=BLUE)
    faint = tuple(round(w * FAINT + b * (1 - FAINT)) for w, b in zip(WHITE, BLUE))
    for row in CENTERS:
        for column in CENTERS:
            color = faint if (row, column) == (CENTERS[-1], CENTERS[-1]) else WHITE
            draw.ellipse(((column - DOT) * unit, (row - DOT) * unit, (column + DOT) * unit, (row + DOT) * unit), fill=color)
    return image.resize((size, size), Image.LANCZOS)


def with_margin(size: int, margin: float) -> Image.Image:
    inner = round(size * (1 - 2 * margin))
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(square(inner), ((size - inner) // 2, (size - inner) // 2))
    return canvas


def main() -> None:
    full = square(1024)
    full.save(HERE / "icon.png")
    full.save(HERE / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    with_margin(1024, MAC_MARGIN).save(HERE / "icon.icns")
    for name in ("icon.png", "icon.ico", "icon.icns"):
        print(f"{name}: {(HERE / name).stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
