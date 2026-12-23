"""Turn a scan or photo into a transparent cut-out."""
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from scipy import ndimage

_sessions = {}


def _paper(im, tol):
    """Remove paper: pixels near the border colour that are connected to the border."""
    a = np.asarray(im.convert("RGB").filter(ImageFilter.GaussianBlur(0.8)), np.float32)
    edge = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)])
    paper = np.median(edge, axis=0)
    near = np.sqrt(((a - paper) ** 2).sum(-1)) < tol
    lab, _ = ndimage.label(near)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    fg = ~np.isin(lab, border[border > 0])
    fg = ndimage.binary_opening(fg, iterations=1)
    lab, k = ndimage.label(fg)
    if k:  # drop specks
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        fg = sizes[lab] > sizes.max() * 0.02
    return Image.fromarray((fg * 255).astype(np.uint8))


def _ai(im, model):
    from rembg import new_session, remove
    if model not in _sessions:
        _sessions[model] = new_session(model)
    return remove(im.convert("RGB"), session=_sessions[model], only_mask=True)


def _ink(im):
    """Keep dark linework, make paper transparent (engravings, woodcuts, pen drawings)."""
    g = ImageOps.autocontrast(im.convert("L"), cutoff=2)
    return g.point(lambda v: int(max(0, min(255, (205 - v) * 2.2))))


def cut(im, method="paper", crop=None, tol=38, model="isnet-general-use", polygon=None, feather=0.8, max_side=1600):
    """crop = (left, top, right, bottom) as 0..1 fractions; polygon = [(x, y), ...] fractions of the crop."""
    im = ImageOps.exif_transpose(im)
    had_alpha = "A" in im.getbands()
    im = im.convert("RGBA")
    if crop:
        w, h = im.size
        im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    w, h = im.size
    if method == "paper":
        mask = _paper(im, tol)
    elif method == "ai":
        mask = _ai(im, model)
    elif method == "ink":
        mask = _ink(im)
    elif method == "oval":
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).ellipse((2, 2, w - 3, h - 3), fill=255)
    elif method == "none":
        mask = Image.new("L", (w, h), 255)
    else:
        raise ValueError(method)
    if feather and method not in ("none", "ink"):
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    if polygon:
        poly = Image.new("L", (w, h), 0)
        ImageDraw.Draw(poly).polygon([(x * w, y * h) for x, y in polygon], fill=255)
        mask = ImageChops.multiply(mask, poly)
    if had_alpha:
        mask = ImageChops.multiply(mask, im.getchannel("A"))
    im.putalpha(mask)
    box = mask.point(lambda v: 255 if v > 20 else 0).getbbox()
    if box is None:
        raise RuntimeError("cut-out is empty; try another method or tolerance")
    return im if polygon else im.crop(box)   # polygon slices keep the frame so parts stay registered
