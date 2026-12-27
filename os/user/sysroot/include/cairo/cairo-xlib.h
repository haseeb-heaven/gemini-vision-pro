/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_CAIRO_XLIB_H
#define _TRUEUNIX_CAIRO_XLIB_H

#include <cairo.h>
#include <X11/Xlib.h>

cairo_surface_t *cairo_xlib_surface_create(Display *dpy, Drawable drawable,
                                           void *visual, int width, int height);
Drawable cairo_xlib_surface_get_drawable(cairo_surface_t *surface);

int cairo_xlib_surface_get_width(cairo_surface_t *surface);
int cairo_xlib_surface_get_height(cairo_surface_t *surface);
int cairo_xlib_surface_get_depth(cairo_surface_t *surface);
Display *cairo_xlib_surface_get_display(cairo_surface_t *surface);
Screen *cairo_xlib_surface_get_screen(cairo_surface_t *surface);
Visual *cairo_xlib_surface_get_visual(cairo_surface_t *surface);

#endif
