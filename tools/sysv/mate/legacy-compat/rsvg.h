/*
 * ReUnix project code; not part of original Research Unix V7.
 * Declarations for the no-op librsvg compatibility library.
 */
#ifndef REUNIX_RSVG_H
#define REUNIX_RSVG_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct _RsvgHandle RsvgHandle;
typedef int RsvgError;

typedef struct {
    int width;
    int height;
    double em;
    double ex;
} RsvgDimensionData;

RsvgHandle *rsvg_handle_new_from_file(const char *filename, RsvgError **error);
void rsvg_handle_get_dimensions(RsvgHandle *handle, RsvgDimensionData *dims);
int rsvg_handle_render_cairo(RsvgHandle *handle, void *cr);
int rsvg_handle_close(RsvgHandle *handle, RsvgError **error);

#ifdef __cplusplus
}
#endif

#endif /* REUNIX_RSVG_H */
