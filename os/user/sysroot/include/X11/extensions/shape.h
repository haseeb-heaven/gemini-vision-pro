/* ReUnix project code; not part of original Research Unix V7.
 * SHAPE extension client API (subset of the X11 SHAPE protocol). */
#ifndef _TRUEUNIX_X11_EXTENSIONS_SHAPE_H
#define _TRUEUNIX_X11_EXTENSIONS_SHAPE_H

#include <X11/Xlib.h>

#define ShapeBounding 0
#define ShapeClip     1
#define ShapeInput    2

#define ShapeSet       0
#define ShapeUnion     1
#define ShapeIntersect 2
#define ShapeSubtract  3
#define ShapeInvert    4

#define ShapeNotify 0
#define ShapeNotifyMask (1L << 0)

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window window;
    int kind;
    int x, y;
    unsigned int width, height;
    Time time;
    Bool shaped;
} XShapeEvent;

void XShapeSelectInput(Display *display, Window window, unsigned long mask);
Bool XShapeQueryExtension(Display *display, int *event_base, int *error_base);
Status XShapeQueryVersion(Display *display, int *major_version, int *minor_version);
void XShapeCombineRectangles(Display *display, Window dest, int dest_kind,
                             int x_off, int y_off, XRectangle *rects, int n_rects,
                             int op, int ordering);
void XShapeCombineRegion(Display *display, Window dest, int dest_kind,
                         int x_off, int y_off, Region region, int op);
void XShapeCombineMask(Display *display, Window dest, int dest_kind,
                       int x_off, int y_off, Pixmap src, int op);
void XShapeCombineShape(Display *display, Window dest, int dest_kind,
                        int x_off, int y_off, Window src, int src_kind, int op);
void XShapeOffsetShape(Display *display, Window dest, int dest_kind, int x_off, int y_off);
Status XShapeQueryExtents(Display *display, Window window,
                          Bool *bounding_shaped, Bool *clip_shaped,
                          int *bounding_x, int *bounding_y,
                          unsigned int *bounding_width, unsigned int *bounding_height,
                          int *clip_x, int *clip_y,
                          unsigned int *clip_width, unsigned int *clip_height);
XRectangle *XShapeGetRectangles(Display *display, Window window, int kind,
                                int *count, int *ordering);

#endif
