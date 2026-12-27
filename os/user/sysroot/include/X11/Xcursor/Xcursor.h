/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_XCURSOR_XCURSOR_H
#define _TRUEUNIX_X11_XCURSOR_XCURSOR_H
#include <X11/Xlib.h>
typedef XID XcursorImage;
typedef XID XcursorImages;
XcursorImage *XcursorImageCreate(int width, int height);
void XcursorImageDestroy(XcursorImage *image);
Cursor XcursorImageLoadCursor(Display *display, XcursorImage *image);
typedef struct {
    unsigned int version;
    unsigned int size;
    XcursorImage *images;
    int nimage;
    char *name;
} XcursorImages;
XcursorImages *XcursorLibraryLoadImages(const char *file, const char *theme, int size);
void XcursorImagesDestroy(XcursorImages *images);
Cursor XcursorLibraryLoadCursor(Display *display, const char *name);
Cursor XcursorShapeLoadCursor(Display *display, unsigned int shape);
void XcursorSetTheme(Display *display, const char *theme);
char *XcursorGetTheme(Display *display);
int XcursorGetDefaultSize(Display *display);
void XcursorSetDefaultSize(Display *display, int size);
#endif
