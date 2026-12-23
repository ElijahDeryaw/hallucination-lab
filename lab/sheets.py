"""Contact sheets: many pictures at once, numbered."""
import concurrent.futures as cf
import io

from PIL import Image, ImageDraw, ImageFont

from lab import archives as sources


def checker(size, c=16):
    im = Image.new("RGBA", size, "#8a8a8a")
    d = ImageDraw.Draw(im)
    for y in range(0, size[1], c):
        for x in range(0, size[0], c):
            if (x // c + y // c) % 2:
                d.rectangle((x, y, x + c - 1, y + c - 1), fill="#b5b5b5")
    return im


def sheet(entries, out, cell=300, cols=5):
    """entries: [(label, PIL image or None)] -> numbered contact sheet."""
    rows = max(1, (len(entries) + cols - 1) // cols)
    page = Image.new("RGB", (cols * cell, rows * (cell + 34)), "#1b1b1b")
    d = ImageDraw.Draw(page)
    f = ImageFont.load_default(15)
    for i, (label, im) in enumerate(entries):
        x, y = (i % cols) * cell, (i // cols) * (cell + 34)
        if im is not None:
            t = im.convert("RGBA")
            t.thumbnail((cell - 8, cell - 8))
            bg = checker(t.size)
            bg.alpha_composite(t)
            page.paste(bg.convert("RGB"), (x + (cell - t.width) // 2, y + (cell - t.height) // 2))
        d.text((x + 6, y + cell + 6), label[:40], font=f, fill="#eeeeee")
    page.save(out, quality=88)
    return out


def fetch_images(urls):
    def one(u):
        try:
            return Image.open(io.BytesIO(sources.get(u, timeout=45, tries=2)))
        except Exception:
            return None
    with cf.ThreadPoolExecutor(6) as ex:
        return list(ex.map(one, urls))
