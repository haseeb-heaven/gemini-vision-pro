/* ReUnix project code; not part of original Research Unix V7.
 * Paints a raw 800x600 RGB wallpaper onto the X root window. Plain C11 + Xlib.
 */
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    int hold = 0;
    Display *dpy;
    int scr, w = 800, h = 600, y;
    Window root;
    unsigned char *rgb;
    unsigned int *pix;
    size_t i, n;
    FILE *f;
    XImage img;
    GC gc;
    int depth;

    f = fopen("/usr/share/backgrounds/reunix/wall.rgb", "rb");
    if (!f) {
        perror("reunix-wallpaper: wall.rgb");
        return 1;
    }
    n = (size_t)w * (size_t)h;
    rgb = malloc(n * 3);
    if (!rgb || fread(rgb, 1, n * 3, f) != n * 3) {
        fprintf(stderr, "reunix-wallpaper: short read of wall.rgb\n");
        fclose(f);
        free(rgb);
        return 1;
    }
    fclose(f);

    dpy = XOpenDisplay(NULL);
    if (!dpy) {
        fprintf(stderr, "reunix-wallpaper: cannot open display\n");
        free(rgb);
        return 1;
    }
    scr = DefaultScreen(dpy);
    root = RootWindow(dpy, scr);
    depth = DefaultDepth(dpy, scr);
    {
        int sw = DisplayWidth(dpy, scr);
        int sh = DisplayHeight(dpy, scr);
        if (sw > 0 && sh > 0) {
            w = sw;
            h = sh;
        }
    }

    pix = malloc((size_t)w * (size_t)h * sizeof(unsigned int));
    if (!pix) {
        fprintf(stderr, "reunix-wallpaper: out of memory\n");
        XCloseDisplay(dpy);
        free(rgb);
        return 1;
    }
    for (y = 0; y < h; y++) {
        int sy = (int)((long)y * 600 / h);
        for (i = 0; i < (size_t)w; i++) {
            int sx = (int)((long)i * 800 / w);
            size_t si = ((size_t)sy * 800U + (size_t)sx) * 3U;
            pix[(size_t)y * (size_t)w + i] = ((unsigned int)rgb[si] << 16) |
                                             ((unsigned int)rgb[si + 1] << 8) |
                                             (unsigned int)rgb[si + 2];
        }
    }

    memset(&img, 0, sizeof(img));
    img.width = w;
    img.height = h;
    img.format = ZPixmap;
    img.data = (char *)pix;
    img.byte_order = LSBFirst;
    img.bitmap_unit = 32;
    img.bitmap_bit_order = LSBFirst;
    img.bitmap_pad = 32;
    img.depth = depth;
    img.bytes_per_line = w * 4;
    img.bits_per_pixel = 32;
    img.red_mask = 0xff0000;
    img.green_mask = 0xff00;
    img.blue_mask = 0xff;
    if (!XInitImage(&img)) {
        fprintf(stderr, "reunix-wallpaper: XInitImage failed\n");
        XCloseDisplay(dpy);
        free(pix);
        free(rgb);
        return 1;
    }
    gc = XCreateGC(dpy, root, 0, NULL);
    {
        int chunk = 200000 / (w * 4);
        if (chunk < 1)
            chunk = 1;
        for (y = 0; y < h; y += chunk) {
            int rows = h - y;
            if (rows > chunk)
                rows = chunk;
            XPutImage(dpy, root, gc, &img, 0, y, 0, y,
                      (unsigned int)w, (unsigned int)rows);
        }
    }
    XFlush(dpy);
    XSync(dpy, False);
    if (argc > 2 && strcmp(argv[1], "--hold") == 0)
        hold = atoi(argv[2]);
    while (hold-- > 0)
        sleep(1);
    XCloseDisplay(dpy);
    free(rgb);
    return 0;
}
