/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_XCURSOR_XCURSOR_H
#define _TRUEUNIX_X11_XCURSOR_XCURSOR_H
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
typedef struct _XcursorImages {
    int nimage;
    XcursorImage **images;
    char *name;
} XcursorImages;
XcursorImage *XcursorImageCreate(int width, int height);
void XcursorImageDestroy(XcursorImage *image);
Cursor XcursorImageLoadCursor(Display *display, const XcursorImage *image);
XcursorImages *XcursorLibraryLoadImages(const char *file, const char *theme, int size);
void XcursorImagesDestroy(XcursorImages *images);
Cursor XcursorLibraryLoadCursor(Display *display, const char *name);
XcursorImages *XcursorShapeLoadImages(unsigned int shape, const char *theme, int size);
Cursor XcursorShapeLoadCursor(Display *display, unsigned int shape);
void XcursorSetTheme(Display *display, const char *theme);
char *XcursorGetTheme(Display *display);
int XcursorGetDefaultSize(Display *display);
void XcursorSetDefaultSize(Display *display, int size);
Bool XcursorSupportsARGB(Display *display);
#endif
