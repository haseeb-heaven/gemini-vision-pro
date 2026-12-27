/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_EXTENSIONS_XFIXES_H
#define _TRUEUNIX_X11_EXTENSIONS_XFIXES_H
#include <X11/Xlib.h>
typedef XID XserverRegion;
typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window window;
    int subtype;
    Window owner;
    Time timestamp;
} XFixesSelectionNotifyEvent;
typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window window;
    int subtype;
    Cursor cursor;
    Time timestamp;
    unsigned int cursor_serial;
    Atom name;
} XFixesCursorNotifyEvent;
Bool XFixesQueryExtension(Display *display, int *event_base, int *error_base);
void XFixesQueryVersion(Display *display, int *major, int *minor);
XserverRegion XFixesCreateRegion(Display *display, XRectangle *rectangles, int nrectangles);
XserverRegion XFixesCreateRegionFromBitmap(Display *display, Pixmap bitmap);
XserverRegion XFixesCreateRegionFromWindow(Display *display, Window window, int kind);
XserverRegion XFixesCreateRegionFromGC(Display *display, GC gc);
XserverRegion XFixesCreateRegionFromPicture(Display *display, XID picture);
void XFixesDestroyRegion(Display *display, XserverRegion region);
void XFixesSetRegion(Display *display, XserverRegion region, XRectangle *rectangles, int nrectangles);
void XFixesCopyRegion(Display *display, XserverRegion src, XserverRegion dst);
void XFixesTranslateRegion(Display *display, XserverRegion region, int dx, int dy);
void XFixesRegionExtents(Display *display, XserverRegion dst, XserverRegion src);
void XFixesUnionRegion(Display *display, XserverRegion dst, XserverRegion src1, XserverRegion src2);
void XFixesIntersectRegion(Display *display, XserverRegion dst, XserverRegion src1, XserverRegion src2);
void XFixesSubtractRegion(Display *display, XserverRegion dst, XserverRegion src1, XserverRegion src2);
void XFixesInvertRegion(Display *display, XserverRegion dst, XRectangle *rect, XserverRegion src);
void XFixesSetWindowShapeRegion(Display *display, Window window, int shape_kind, int x_off, int y_off, XserverRegion region);
void XFixesSetGCClipRegion(Display *display, GC gc, int clip_x_origin, int clip_y_origin, XserverRegion region);
void XFixesSetPictureClipRegion(Display *display, XID picture, int clip_x_origin, int clip_y_origin, XserverRegion region);
void XFixesHideCursor(Display *display, Window window);
void XFixesShowCursor(Display *display, Window window);
void XFixesSelectSelectionInput(Display *display, Window window, Atom selection, unsigned long event_mask);
void XFixesSelectCursorInput(Display *display, Window window, unsigned long event_mask);
unsigned long XFixesGetCursorImage(Display *display, Cursor *cursor);
#endif
