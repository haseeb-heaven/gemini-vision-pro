/*
 * ReUnix project code; not part of original Research Unix V7.
 *
 * No-op librsvg implementation for the MATE 1.10 desktop over AT&T SVR4.2.
 * mate-panel's clock applet loads an SVG face; the stub reports a failure to
 * load so the applet draws its built-in fallback face instead.
 */
#include "rsvg.h"

RsvgHandle *rsvg_handle_new_from_file(const char *filename, RsvgError **error)
{
    (void)filename;
    (void)error;
    return NULL;
}

void rsvg_handle_get_dimensions(RsvgHandle *handle, RsvgDimensionData *dims)
{
    (void)handle;
    if (dims != NULL) {
        dims->width = 0;
        dims->height = 0;
        dims->em = 1.0;
        dims->ex = 1.0;
    }
}

int rsvg_handle_render_cairo(RsvgHandle *handle, void *cr)
{
    (void)handle;
    (void)cr;
    return 0;
}

int rsvg_handle_close(RsvgHandle *handle, RsvgError **error)
{
    (void)handle;
    (void)error;
    return 0;
}
