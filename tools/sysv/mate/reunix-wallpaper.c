/* ReUnix project code; not part of original Research Unix V7.
 * Paints a raw 800x600 RGB wallpaper onto the X root window. Plain C11 + Xlib.
 */
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    Display *dpy;
    int scr, w = 800, h = 600;
    Window root;
    unsigned char *rgb;
    unsigned int *pix;
    size_t i, n;
    FILE *f;
    XImage img;
    GC gc;

    f = fopen("/usr/share/backgrounds/reunix/wall.rgb", "rb");
    if (!f)
        return 1;
    n = (size_t)w * (size_t)h;
    rgb = malloc(n * 3);
    if (!rgb || fread(rgb, 1, n * 3, f) != n * 3) {
        fclose(f);
        free(rgb);
        return 1;
    }
    fclose(f);

    dpy = XOpenDisplay(NULL);
    if (!dpy)
        return 1;
    scr = DefaultScreen(dpy);
    root = RootWindow(dpy, scr);

    pix = malloc(n * sizeof(unsigned int));
    if (!pix) {
        XCloseDisplay(dpy);
        free(rgb);
        return 1;
    }
    for (i = 0; i < n; i++)
        pix[i] = ((unsigned int)rgb[i * 3] << 16) |
                 ((unsigned int)rgb[i * 3 + 1] << 8) |
                 (unsigned int)rgb[i * 3 + 2];

    memset(&img, 0, sizeof(img));
    img.width = w;
    img.height = h;
    img.format = ZPixmap;
    img.data = (char *)pix;
    img.byte_order = LSBFirst;
    img.bitmap_unit = 32;
    img.bitmap_bit_order = LSBFirst;
    img.bitmap_pad = 32;
    img.depth = DefaultDepth(dpy, scr);
    img.bytes_per_line = w * 4;
    img.bits_per_pixel = 32;
    img.red_mask = 0xff0000;
    img.green_mask = 0xff00;
    img.blue_mask = 0xff;
    gc = XCreateGC(dpy, root, 0, NULL);
    XPutImage(dpy, root, gc, &img, 0, 0, 0, 0,
              (unsigned int)w, (unsigned int)h);
    XFlush(dpy);
    XSync(dpy, False);
    XCloseDisplay(dpy);
    free(rgb);
    return 0;
}
