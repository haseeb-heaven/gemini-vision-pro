#!/usr/bin/env python3
# ReUnix project code; not part of original AT&T Unix.
# Fallback 24x24 PNG renderer for the Menta metacity button icons when
# rsvg-convert is unavailable while staging the appearance assets.
import struct
import sys
import zlib


def shade(base, factor):
    return tuple(max(0, min(255, int(c * factor))) for c in base)


def blend(dst, src, alpha):
    return tuple(int(dst[i] * (1.0 - alpha) + src[i] * alpha) for i in range(3))


def point_in_circle(x, y, cx, cy, r):
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def segment_distance(px, py, x0, y0, x1, y1):
    dx = x1 - x0
    dy = y1 - y0
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else ((px - x0) * dx + (py - y0) * dy) / length2
    t = max(0.0, min(1.0, t))
    cx = x0 + t * dx
    cy = y0 + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def icon(name):
    base = name.split('_')[0]
    focused = not name.startswith(('close_unfocused', 'minimize_unfocused',
                                   'maximize_unfocused', 'unmaximize_unfocused'))
    if '_prelight' in name:
        ring, fill, glyph = (112, 150, 200), (214, 228, 244), (40, 44, 52)
    elif '_pressed' in name:
        ring, fill, glyph = (120, 120, 120), (186, 186, 186), (36, 36, 36)
    elif focused:
        ring, fill, glyph = (150, 150, 150), (214, 214, 214), (44, 44, 44)
    else:
        ring, fill, glyph = (178, 178, 178), (226, 226, 226), (120, 120, 120)
    return base, ring, fill, glyph


def strokes(base):
    if base == 'close':
        return [(7.5, 7.5, 16.5, 16.5), (16.5, 7.5, 7.5, 16.5)]
    if base == 'minimize':
        return [(6.5, 10.5, 12.0, 16.0), (12.0, 16.0, 17.5, 10.5)]
    return [(6.5, 16.0, 12.0, 10.5), (12.0, 10.5, 17.5, 16.0)]


def render(name, size=24):
    base, ring, fill, glyph = icon(name)
    lines = strokes(base)
    ss = 4
    rows = bytearray()
    for y in range(size):
        rows.append(0)
        for x in range(size):
            r = g = b = a = 0.0
            for sy in range(ss):
                for sx in range(ss):
                    px = x + (sx + 0.5) / ss
                    py = y + (sy + 0.5) / ss
                    if not point_in_circle(px, py, 12.0, 12.0, 11.0):
                        continue
                    if point_in_circle(px, py, 12.0, 12.0, 9.2):
                        color = fill
                    else:
                        color = ring
                    dist = min(segment_distance(px, py, *l) for l in lines)
                    fg = dist <= 1.1
                    if fg:
                        color = glyph
                    r += color[0]
                    g += color[1]
                    b += color[2]
                    a += 255.0
            n = float(ss * ss)
            alpha = a / n
            if alpha > 0:
                r *= 255.0 / a
                g *= 255.0 / a
                b *= 255.0 / a
            rows += bytes((int(r + 0.5), int(g + 0.5), int(b + 0.5), int(alpha + 0.5)))
    return rows


def write_png(path, rows, size=24):
    def chunk(tag, body):
        return (struct.pack('>I', len(body)) + tag + body +
                struct.pack('>I', zlib.crc32(tag + body) & 0xffffffff))
    png = b'\x89PNG\r\n\x1a\n'
    png += chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 6, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(bytes(rows), 9))
    png += chunk(b'IEND', b'')
    with open(path, 'wb') as f:
        f.write(png)


if __name__ == '__main__':
    write_png(sys.argv[2], render(sys.argv[1]))
