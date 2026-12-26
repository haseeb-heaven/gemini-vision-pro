/* ReUnix project code; not part of original Research Unix V7.
 * RENDER extension client API (solid fills, pictures and composite subset). */
#ifndef _TRUEUNIX_X11_EXTENSIONS_XRENDER_H
#define _TRUEUNIX_X11_EXTENSIONS_XRENDER_H

#include <X11/Xlib.h>

#include <X11/extensions/renderproto.h>

Bool XRenderQueryExtension(Display *display, int *event_base, int *error_base);
Status XRenderQueryVersion(Display *display, int *major, int *minor);
int XRenderFindVisualFormat(Display *display, void *visual, XRenderPictFormat **fmt);
XRenderPictFormat *XRenderFindStandardFormat(Display *display, int format);
Picture XRenderCreatePicture(Display *display, Drawable drawable, XRenderPictFormat *format,
                             unsigned long valuemask, XRenderPictureAttributes *attributes);
void XRenderFreePicture(Display *display, Picture picture);
Picture XRenderCreateSolidFill(Display *display, const XRenderColor *color);
void XRenderFillRectangle(Display *display, int op, Picture dst, const XRenderColor *color,
                          int x, int y, unsigned int width, unsigned int height);
void XRenderComposite(Display *display, int op, Picture src, Picture mask, Picture dst,
                      int src_x, int src_y, int mask_x, int mask_y,
                      int dst_x, int dst_y, unsigned int width, unsigned int height);

#endif
