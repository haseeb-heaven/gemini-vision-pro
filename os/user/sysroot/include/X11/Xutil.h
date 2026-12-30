/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_XUTIL_H
#define _TRUEUNIX_X11_XUTIL_H

#include <X11/Xlib.h>

#define XValue 0x0001
#define YValue 0x0002
#define WidthValue 0x0004
#define HeightValue 0x0008
#define XNegative 0x0010
#define YNegative 0x0020

Region XCreateRegion(void);
int XDestroyRegion(Region r);
int XEmptyRegion(Region r);
int XEqualRegion(Region r1, Region r2);
int XPointInRegion(Region r, int x, int y);
int XClipBox(Region r, XRectangle *rect);
int XIntersectRegion(Region r1, Region r2, Region res);
int XUnionRegion(Region r1, Region r2, Region res);
int XSubtractRegion(Region r1, Region r2, Region res);
int XUnionRectWithRegion(XRectangle *rect, Region src, Region dest);
int XOffsetRegion(Region r, int dx, int dy);
int XXorRegion(Region r1, Region r2, Region res);
int XParseGeometry(const char *spec, int *x, int *y, unsigned int *width, unsigned int *height);

#endif
