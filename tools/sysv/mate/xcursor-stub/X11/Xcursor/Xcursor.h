/* ReUnix project code; not part of original AT&T Unix.
 * Minimal Xlib header for the cursor-theme preview hook in
 * mate-control-center (the ReUnix X server has no Xcursor extension).
 */
#ifndef REUNIX_XCURSOR_STUB_H
#define REUNIX_XCURSOR_STUB_H

#include <X11/Xlib.h>

typedef struct _XcursorImage {
    unsigned int version;
    unsigned int size;
    unsigned int width;
    unsigned int height;
    unsigned int xhot;
    unsigned int yhot;
    unsigned int delay;
    unsigned int *pixels;
} XcursorImage;

XcursorImage *XcursorLibraryLoadImage(const char *file, const char *theme,
                                      int size);
void XcursorImageDestroy(XcursorImage *image);
void XcursorSetTheme(Display *dpy, const char *theme);
void XcursorSetDefaultSize(Display *dpy, int size);

#endif
