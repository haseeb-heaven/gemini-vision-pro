/* ReUnix project code; not part of original Research Unix V7.
 * RENDER extension client API (solid fills, pictures and composite subset). */
#ifndef _TRUEUNIX_X11_EXTENSIONS_XRENDER_H
#define _TRUEUNIX_X11_EXTENSIONS_XRENDER_H

#include <X11/Xlib.h>

#include <X11/extensions/renderproto.h>

typedef struct {
    XFixed x;
    XFixed y;
} XPointFixed;

typedef struct {
    XPointFixed p1;
    XPointFixed p2;
} XLineFixed;

typedef struct {
    XPointFixed p1;
    XPointFixed p2;
    XPointFixed p3;
} XTriangle;

typedef struct {
    XFixed top;
    XFixed bottom;
    XLineFixed left;
    XLineFixed right;
} XTrapezoid;


XRenderPictFormat *XRenderFindVisualFormat(Display *display, Visual *visual);
XRenderPictFormat *XRenderFindFormat(Display *display, unsigned long mask,
                                     XRenderPictFormat *template,
                                     int count);
int XRenderQuerySubpixelOrder(Display *display, int screen);
Bool XRenderSetSubpixelOrder(Display *display, int screen, int subpixel);
XRenderFilters *XRenderQueryFilters(Display *display, Drawable drawable);
void XRenderSetPictureTransform(Display *display, Picture picture, void *transform);
void XRenderSetPictureFilter(Display *display, Picture picture, const char *filter,
                             void *params, int nparams);
void XRenderSetPictureClipRectangles(Display *display, Picture picture, int x_origin,
                                     int y_origin, void *rects, int nrects);
void XRenderChangePicture(Display *display, Picture picture, unsigned long mask,
                          XRenderPictureAttributes *attributes);
Picture XRenderCreateLinearGradient(Display *display, void *gradient,
                                    void *stops, int nstops, int repeat);
Picture XRenderCreateRadialGradient(Display *display, void *gradient,
                                    void *stops, int nstops, int repeat);
Picture XRenderCreateConicalGradient(Display *display, void *gradient,
                                     void *stops, int nstops, int repeat);
Cursor XRenderCreateCursor(Display *display, Picture source, unsigned int x,
                           unsigned int y);
GlyphSet XRenderCreateGlyphSet(Display *display, XRenderPictFormat *format);
void XRenderFreeGlyphSet(Display *display, GlyphSet glyphset);
void XRenderFreeGlyphs(Display *display, GlyphSet glyphset, void *gids, int nglyphs);
void XRenderAddGlyphs(Display *display, GlyphSet glyphset, void *gids,
                      void *glyphs, int nglyphs, const char *images, int nbyte_images);
void XRenderCompositeTrapezoids(Display *display, int op, Picture src, Picture dst,
                                 XRenderPictFormat *mask_format, int src_x, int src_y,
                                 void *traps, int ntrap);
void XRenderCompositeTriangles(Display *display, int op, Picture src, Picture dst,
                               XRenderPictFormat *mask_format, int src_x, int src_y,
                               void *triangles, int ntriangle);
void XRenderCompositeTriStrip(Display *display, int op, Picture src, Picture dst,
                              XRenderPictFormat *mask_format, int src_x, int src_y,
                              void *points, int npoint);
void XRenderCompositeTriFan(Display *display, int op, Picture src, Picture dst,
                            XRenderPictFormat *mask_format, int src_x, int src_y,
                            void *points, int npoint);
void XRenderCompositeDoublePoly(Display *display, int op, Picture src, Picture dst,
                                XRenderPictFormat *mask_format, int src_x, int src_y,
                                int x, int y, void *points, int npoints, int winding);
void XRenderCompositeText32(Display *display, int op, Picture src, Picture dst,
                            _Xconst XRenderPictFormat *mask_format, int src_x, int src_y,
                            int x, int y, _Xconst XGlyphElt32 *glyphs, int nglyphs);
void XRenderCompositeText16(Display *display, int op, Picture src, Picture dst,
                            _Xconst XRenderPictFormat *mask_format, int src_x, int src_y,
                            int x, int y, _Xconst XGlyphElt16 *glyphs, int nglyphs);
void XRenderCompositeText8(Display *display, int op, Picture src, Picture dst,
                           _Xconst XRenderPictFormat *mask_format, int src_x, int src_y,
                           int x, int y, _Xconst XGlyphElt8 *glyphs, int nglyphs);

Bool XRenderQueryExtension(Display *display, int *event_base, int *error_base);
Status XRenderQueryVersion(Display *display, int *major, int *minor);
XRenderPictFormat *XRenderFindStandardFormat(Display *display, int format);
Picture XRenderCreatePicture(Display *display, Drawable drawable, XRenderPictFormat *format,
                             unsigned long valuemask, XRenderPictureAttributes *attributes);
void XRenderFreePicture(Display *display, Picture picture);
Picture XRenderCreateSolidFill(Display *display, const XRenderColor *color);
void XRenderFillRectangles(Display *display, int op, Picture dst, const XRenderColor *color,
                           void *rectangles, int n_rects);
void XRenderFillRectangle(Display *display, int op, Picture dst, const XRenderColor *color,
                          int x, int y, unsigned int width, unsigned int height);
void XRenderComposite(Display *display, int op, Picture src, Picture mask, Picture dst,
                      int src_x, int src_y, int mask_x, int mask_y,
                      int dst_x, int dst_y, unsigned int width, unsigned int height);

#endif
