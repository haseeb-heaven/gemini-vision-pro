/* ReUnix project code; not part of original AT&T Unix.
 * Cursor theme preview stub: ReUnix has no Xcursor library or cursor
 * themes, so theme thumbnails simply stay empty.
 */
#include <X11/Xcursor/Xcursor.h>

XcursorImage *XcursorLibraryLoadImage(const char *file, const char *theme,
                                      int size)
{
    (void)file;
    (void)theme;
    (void)size;
    return 0;
}

void XcursorImageDestroy(XcursorImage *image)
{
    (void)image;
}

int XcursorSetTheme(Display *dpy, const char *theme)
{
    (void)dpy;
    (void)theme;
    return 0;
}

int XcursorSetDefaultSize(Display *dpy, int size)
{
    (void)dpy;
    (void)size;
    return 0;
}
